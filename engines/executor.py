from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from threading import local

import psutil

from engines.argon2_engine import (
    Argon2Engine,
    EngineError
)

from engines.models import (
    Argon2Config,
    HashInput,
    HashResult,
    BatchRequest,
    BatchMetrics,
    BatchResult
)


# Resource Validation Exception
class InsufficientComputeResourcesError(EngineError):
    pass


# Batch Execution Exception
class BatchExecutionError(EngineError):
    pass


# Parallel Computation Executor
class BatchExecutor:

    def __init__(self) -> None:

        self._thread_local = local()

    # Validate Worker Count
    @staticmethod
    def _validate_workers(
        workers: int
    ) -> None:

        if type(workers) is not int:

            raise ValueError(
                "Workers must be an integer"
            )

        if workers < 1:

            raise ValueError(
                "Workers must be greater than zero"
            )

    # Validate Available Hardware Resources
    @staticmethod
    def _validate_resources(
        config: Argon2Config,
        workers: int
    ) -> None:

        logical_cores = (
            psutil.cpu_count(logical=True)
            or 1
        )

        required_threads = (
            workers * config.parallelism
        )

        if required_threads > logical_cores:

            raise InsufficientComputeResourcesError(
                f"Required CPU threads: "
                f"{required_threads}, "
                f"available: {logical_cores}"
            )

        required_memory = (
            workers * config.memory_cost_bytes
        )

        available_memory = (
            psutil.virtual_memory().available
        )

        memory_budget = available_memory // 2

        if required_memory > memory_budget:

            raise InsufficientComputeResourcesError(
                f"Required memory: "
                f"{required_memory} bytes, "
                f"allowed: {memory_budget} bytes"
            )

    # Initialize Engine for Each Worker
    def _initialize_worker(
        self,
        config: Argon2Config
    ) -> None:

        self._thread_local.engine = (
            Argon2Engine(config)
        )

    # Execute Single Record
    def _execute_record(
        self,
        record: HashInput
    ) -> HashResult:

        engine: Argon2Engine = (
            self._thread_local.engine
        )

        return engine.hash_record(record)

    # Execute Complete Batch
    def execute(
        self,
        request: BatchRequest,
        workers: int
    ) -> BatchResult:

        self._validate_workers(workers)

        # Snapshot and Revalidate Input
        request = BatchRequest.model_validate(
            request.model_dump()
        )

        actual_workers = min(
            workers,
            request.total_records
        )

        self._validate_resources(
            request.config,
            actual_workers
        )

        start_time = perf_counter()

        try:

            with ThreadPoolExecutor(
                max_workers=actual_workers,
                thread_name_prefix="argon2-worker",
                initializer=self._initialize_worker,
                initargs=(request.config,)
            ) as executor:

                results = list(
                    executor.map(
                        self._execute_record,
                        request.records,
                        buffersize=actual_workers * 2
                    )
                )

        except Exception as error:

            raise BatchExecutionError(
                "Batch computation failed"
            ) from error

        duration = perf_counter() - start_time

        total_hash_duration = sum(
            result.duration_seconds
            for result in results
        )

        metrics = BatchMetrics(
            workers=actual_workers,
            total_records=len(results),
            duration_seconds=duration,
            total_hash_duration_seconds=(
                total_hash_duration
            )
        )

        return BatchResult(
            config=request.config,
            results=results,
            metrics=metrics
        )