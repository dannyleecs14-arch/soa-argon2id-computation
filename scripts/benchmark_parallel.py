import json
import platform

from datetime import datetime, UTC
from pathlib import Path
from statistics import mean
from threading import Event, Thread

import psutil

from engines.argon2_engine import Argon2Engine
from engines.executor import BatchExecutor
from engines.models import Argon2Config, BatchRequest

from scripts.generate_dataset import generate_dataset


# Benchmark Configuration
WORKER_COUNTS = (1, 2, 4, 8, 16, 28)

RECORD_COUNT = 112
MEMORY_MIB = 256
TIME_COST = 3
PARALLELISM = 1

SEED = 42
PASSWORD_LENGTH = 32
SAMPLE_INTERVAL = 0.1

MIB = 1024 ** 2
GIB = 1024 ** 3


# Output Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "benchmark_parallel.json"
)


# Real Resource Monitor
class ResourceMonitor:

    def __init__(self) -> None:

        self._process = psutil.Process()

        self._logical_cores = (
            psutil.cpu_count(logical=True)
            or 1
        )

        self._stop_event = Event()
        self._ready_event = Event()

        self._thread: Thread | None = None

        self._cpu_samples: list[float] = []
        self._rss_samples: list[int] = []
        self._available_samples: list[int] = []

    # Collect Real Resource Data
    def _sample(self) -> None:

        cpu_percent = (
            self._process.cpu_percent(
                interval=None
            )
            / self._logical_cores
        )

        rss = self._process.memory_info().rss

        available = (
            psutil.virtual_memory().available
        )

        self._cpu_samples.append(cpu_percent)
        self._rss_samples.append(rss)
        self._available_samples.append(available)

    # Monitoring Thread
    def _monitor(self) -> None:

        self._process.cpu_percent(
            interval=None
        )

        self._ready_event.set()

        while not self._stop_event.wait(
            SAMPLE_INTERVAL
        ):

            self._sample()

    # Start Monitoring
    def start(self) -> None:

        if self._thread is not None:

            raise RuntimeError(
                "Monitor already started"
            )

        self._rss_samples.append(
            self._process.memory_info().rss
        )

        self._available_samples.append(
            psutil.virtual_memory().available
        )

        self._thread = Thread(
            target=self._monitor,
            name="resource-monitor",
            daemon=True
        )

        self._thread.start()
        self._ready_event.wait()

    # Stop Monitoring
    def stop(self) -> None:

        self._stop_event.set()

        if self._thread is not None:

            self._thread.join()

    # Resource Statistics
    def get_statistics(self) -> dict:

        return {
            "sample_interval_seconds": (
                SAMPLE_INTERVAL
            ),
            "sample_count": len(
                self._cpu_samples
            ),
            "average_cpu_percent": (
                mean(self._cpu_samples)
                if self._cpu_samples
                else None
            ),
            "peak_cpu_percent": (
                max(self._cpu_samples)
                if self._cpu_samples
                else None
            ),
            "baseline_rss_bytes": (
                self._rss_samples[0]
            ),
            "peak_rss_bytes": max(
                self._rss_samples
            ),
            "peak_rss_increase_bytes": (
                max(self._rss_samples)
                - self._rss_samples[0]
            ),
            "minimum_available_memory_bytes": min(
                self._available_samples
            )
        }


# Hardware Information
def get_hardware_info() -> dict:

    memory = psutil.virtual_memory()

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "physical_cores": psutil.cpu_count(
            logical=False
        ),
        "logical_cores": psutil.cpu_count(
            logical=True
        ),
        "memory_total_bytes": memory.total,
        "memory_available_bytes": memory.available
    }


# Single Parallel Benchmark
def benchmark_workers(
    request: BatchRequest,
    workers: int
) -> dict:

    print()
    print("-" * 100)

    print(f"Workers     : {workers}")
    print(f"Records     : {request.total_records}")

    required_memory = (
        workers
        * request.config.memory_cost_bytes
    )

    print(
        f"Memory cost : "
        f"{required_memory / MIB:.0f} MiB"
    )

    print("-" * 100)

    executor = BatchExecutor()

    # Real Parallel Warm-up
    warmup_request = BatchRequest(
        config=request.config,
        records=request.records[:workers]
    )

    warmup_result = executor.execute(
        request=warmup_request,
        workers=workers
    )

    print(
        f"Warm-up     : "
        f"{warmup_result.metrics.duration_seconds:.3f} s"
    )

    del warmup_result

    # Start Real Benchmark
    print(
        "Running benchmark...",
        flush=True
    )

    monitor = ResourceMonitor()
    monitor.start()

    try:

        result = executor.execute(
            request=request,
            workers=workers
        )

    finally:

        monitor.stop()

    resource_statistics = (
        monitor.get_statistics()
    )

    metrics = result.metrics

    # Validate Result Order
    expected_ids = [
        record.record_id
        for record in request.records
    ]

    actual_ids = [
        record.record_id
        for record in result.results
    ]

    order_verified = (
        expected_ids == actual_ids
    )

    if not order_verified:

        raise RuntimeError(
            "Result order validation failed"
        )

    # Verify Selected Hash Results
    engine = Argon2Engine(
        request.config
    )

    verification_indexes = sorted({
        0,
        request.total_records // 2,
        request.total_records - 1
    })

    for index in verification_indexes:

        verified = engine.verify(
            request.records[index].password,
            result.results[index].encoded_hash
        )

        if not verified:

            raise RuntimeError(
                "Hash verification failed "
                f"at index {index}"
            )

    statistics = {
        "workers": metrics.workers,
        "total_records": metrics.total_records,
        "duration_seconds": (
            metrics.duration_seconds
        ),
        "throughput": (
            metrics.total_records
            / metrics.duration_seconds
        ),
        "total_hash_duration_seconds": (
            metrics.total_hash_duration_seconds
        ),
        "average_hash_duration_seconds": (
            metrics.total_hash_duration_seconds
            / metrics.total_records
        ),
        "estimated_working_memory_bytes": (
            required_memory
        ),
        "resources": resource_statistics,
        "order_verified": order_verified,
        "verified_hashes": len(
            verification_indexes
        )
    }

    average_cpu = resource_statistics[
        "average_cpu_percent"
    ]

    peak_cpu = resource_statistics[
        "peak_cpu_percent"
    ]

    print(
        f"Duration    : "
        f"{metrics.duration_seconds:.3f} s"
    )

    print(
        f"Throughput  : "
        f"{statistics['throughput']:.3f} records/s"
    )

    if average_cpu is not None:

        print(
            f"Average CPU : "
            f"{average_cpu:.2f}%"
        )

    if peak_cpu is not None:

        print(
            f"Peak CPU    : "
            f"{peak_cpu:.2f}%"
        )

    print(
        f"Peak RSS    : "
        f"{resource_statistics['peak_rss_bytes'] / MIB:.2f} MiB"
    )

    print(
        f"RSS Increase: "
        f"{resource_statistics['peak_rss_increase_bytes'] / MIB:.2f} MiB"
    )

    print(
        f"Minimum RAM : "
        f"{resource_statistics['minimum_available_memory_bytes'] / GIB:.2f} GiB"
    )

    print("Order check : PASSED")

    print(
        f"Verification: PASSED "
        f"({len(verification_indexes)} hashes)"
    )

    return statistics


# Calculate Parallel Performance
def calculate_scaling(
    results: list[dict]
) -> None:

    baseline = results[0][
        "duration_seconds"
    ]

    for result in results:

        speedup = (
            baseline
            / result["duration_seconds"]
        )

        efficiency = (
            speedup
            / result["workers"]
            * 100
        )

        result["speedup"] = speedup

        result["efficiency_percent"] = (
            efficiency
        )


# Print Benchmark Summary
def print_summary(
    results: list[dict]
) -> None:

    print()
    print("=" * 100)
    print("PARALLEL BENCHMARK SUMMARY")
    print("=" * 100)

    print(
        f"{'Workers':>8}"
        f"{'Time(s)':>12}"
        f"{'Hash/s':>12}"
        f"{'Speedup':>12}"
        f"{'Eff(%)':>12}"
        f"{'CPU(%)':>12}"
        f"{'RSS(MiB)':>14}"
    )

    print("-" * 100)

    for result in results:

        resources = result["resources"]

        average_cpu = resources[
            "average_cpu_percent"
        ]

        cpu_text = (
            f"{average_cpu:.2f}"
            if average_cpu is not None
            else "N/A"
        )

        print(
            f"{result['workers']:>8}"
            f"{result['duration_seconds']:>12.3f}"
            f"{result['throughput']:>12.3f}"
            f"{result['speedup']:>12.3f}"
            f"{result['efficiency_percent']:>12.2f}"
            f"{cpu_text:>12}"
            f"{resources['peak_rss_bytes'] / MIB:>14.2f}"
        )

    print("=" * 100)

    best = max(
        results,
        key=lambda item: item["throughput"]
    )

    print()
    print("BEST MEASURED THROUGHPUT")
    print(f"Workers    : {best['workers']}")

    print(
        f"Throughput : "
        f"{best['throughput']:.3f} records/s"
    )

    print(
        f"Speedup    : "
        f"{best['speedup']:.3f}x"
    )


# Main Parallel Benchmark
def main() -> None:

    started_at = datetime.now(UTC)

    hardware = get_hardware_info()

    config = Argon2Config(
        time_cost=TIME_COST,
        memory_cost=MEMORY_MIB * 1024,
        parallelism=PARALLELISM,
        hash_len=32,
        salt_len=16
    )

    request = generate_dataset(
        count=RECORD_COUNT,
        config=config,
        password_length=PASSWORD_LENGTH,
        seed=SEED
    )

    logical_cores = (
        hardware["logical_cores"]
        or 1
    )

    worker_counts = [
        workers
        for workers in WORKER_COUNTS
        if workers * PARALLELISM <= logical_cores
    ]

    print("=" * 100)
    print("ARGON2ID PARALLEL COMPUTATION BENCHMARK")
    print("=" * 100)

    print(f"Python         : {platform.python_version()}")
    print(f"Physical cores : {hardware['physical_cores']}")
    print(f"Logical cores  : {logical_cores}")
    print(f"Worker counts  : {worker_counts}")
    print(f"Records/group  : {RECORD_COUNT}")
    print(f"Memory/hash    : {MEMORY_MIB} MiB")
    print(f"Time cost      : {TIME_COST}")
    print(f"Parallelism    : {PARALLELISM}")

    results = []

    for workers in worker_counts:

        statistics = benchmark_workers(
            request=request,
            workers=workers
        )

        results.append(statistics)

    calculate_scaling(results)

    print_summary(results)

    output = {
        "algorithm": "argon2id",
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "hardware": hardware,
        "config": config.model_dump(),
        "record_count": RECORD_COUNT,
        "seed": SEED,
        "results": results
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(f"Results saved to: {OUTPUT_FILE}")
    print("PARALLEL BENCHMARK COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()