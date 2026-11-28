import asyncio
import logging

from collections.abc import Coroutine
from typing import Any
from uuid import UUID
from weakref import WeakValueDictionary

import httpx

from common.resource_manager_client import ResourceManagerClient

from engines.executor import BatchExecutor

from engines.models import BatchRequest

from services.resource_manager.models import AllocationRequest

from services.vector_proc.models import (
    JobCreateRequest,
    JobInitializeRequest,
    JobInfo,
    JobStatus,
    JobResult
)

from services.vector_proc.repository import JobRepository

from services.vector_proc.state_machine import JobStateMachine

from services.vector_proc.exceptions import (
    InvalidJobStateError,
    JobResourceError,
    RepositoryIntegrityError
)


logger = logging.getLogger(__name__)


# Job Lifecycle Coordinator
class JobCoordinator:

    def __init__(
        self,
        repository: JobRepository,
        resource_client: ResourceManagerClient,
        executor: BatchExecutor | None = None
    ) -> None:

        self._repository = repository
        self._resource_client = resource_client

        self._executor = (
            executor
            if executor is not None
            else BatchExecutor()
        )

        self._locks = WeakValueDictionary()

        self._tasks: set[asyncio.Task] = set()

        self._closing = False

    # Get Per-Job Lock
    def _get_lock(
        self,
        job_id: UUID
    ) -> asyncio.Lock:

        lock = self._locks.get(job_id)

        if lock is None:

            lock = asyncio.Lock()

            self._locks[job_id] = lock

        return lock

    # Retrieve Exceptions from Detached Tasks
    def _task_finished(
        self,
        task: asyncio.Task
    ) -> None:

        self._tasks.discard(task)

        if task.cancelled():
            return

        error = task.exception()

        if error is not None:

            logger.debug(
                "Coordinator task failed: %s",
                type(error).__name__
            )

    # Protect Operations from Caller Cancellation
    async def _protected(
        self,
        operation: Coroutine[Any, Any, Any]
    ):

        if self._closing:

            operation.close()

            raise RuntimeError(
                "Job coordinator is closing"
            )

        task = asyncio.create_task(operation)

        self._tasks.add(task)

        task.add_done_callback(
            self._task_finished
        )

        return await asyncio.shield(task)

    # Wait for Active Operations
    async def wait_for_idle(self) -> None:

        while self._tasks:

            tasks = tuple(self._tasks)

            await asyncio.gather(
                *[
                    asyncio.shield(task)
                    for task in tasks
                ],
                return_exceptions=True
            )

    # Graceful Shutdown
    async def shutdown(self) -> None:

        self._closing = True

        await self.wait_for_idle()

    # Validate Expected State
    @staticmethod
    def _require_state(
        job: JobInfo,
        expected: JobStatus
    ) -> None:

        if job.status != expected:

            raise InvalidJobStateError(
                f"Job must be in {expected.value} state; "
                f"current state is {job.status.value}"
            )

    # Create Job
    async def create_job(
        self,
        request: JobCreateRequest
    ) -> JobInfo:

        request = JobCreateRequest.model_validate(
            request.model_dump()
        )

        job = JobInfo.from_request(request)

        return await self._protected(
            asyncio.to_thread(
                self._repository.create_job,
                job
            )
        )

    # Get Job
    async def get_job(
        self,
        job_id: UUID
    ) -> JobInfo:

        return await asyncio.to_thread(
            self._repository.get_job,
            job_id
        )

    # List Jobs
    async def list_jobs(
        self,
        status: JobStatus | None = None
    ) -> list[JobInfo]:

        return await asyncio.to_thread(
            self._repository.list_jobs,
            status
        )

    # Get Result
    async def get_result(
        self,
        job_id: UUID
    ) -> JobResult:

        return await asyncio.to_thread(
            self._repository.get_result,
            job_id
        )

    # Get Job and Revision
    async def _get_job_revision(
        self,
        job_id: UUID
    ) -> tuple[JobInfo, int]:

        return await asyncio.to_thread(
            self._repository.get_job_with_revision,
            job_id
        )

    # Save Job State
    async def _save_job(
        self,
        job: JobInfo,
        revision: int
    ) -> int:

        return await asyncio.to_thread(
            self._repository.update_job,
            job,
            revision
        )

    # Release Remote Allocation
    async def _release_remote(
        self,
        allocation_id: UUID
    ) -> None:

        try:

            await self._resource_client.release(
                allocation_id
            )

        except httpx.HTTPStatusError as error:

            # Already Released
            if error.response.status_code == 404:
                return

            raise

    # Allocate Resources
    async def allocate_resources(
        self,
        job_id: UUID
    ) -> JobInfo:

        return await self._protected(
            self._allocate_resources(job_id)
        )

    async def _allocate_resources(
        self,
        job_id: UUID
    ) -> JobInfo:

        async with self._get_lock(job_id):

            job, revision = (
                await self._get_job_revision(job_id)
            )

            self._require_state(
                job,
                JobStatus.CREATED
            )

            request = AllocationRequest(
                job_id=job.job_id,
                workers=job.workers,
                cpu_threads=(
                    job.workers
                    * job.config.parallelism
                ),
                memory_bytes=(
                    job.workers
                    * job.config.memory_cost_bytes
                )
            )

            # Atomic Capacity Check Is Owned by Resource Manager
            allocation = await self._resource_client.allocate(
                request
            )

            if allocation.job_id != job.job_id:

                raise JobResourceError(
                    "Allocation belongs to a different job"
                )

            try:

                if (
                    allocation.workers != request.workers
                    or allocation.cpu_threads != request.cpu_threads
                    or allocation.memory_bytes != request.memory_bytes
                ):

                    raise JobResourceError(
                        "Allocation does not match resource request"
                    )

                target = JobStateMachine.transition(
                    job,
                    JobStatus.ALLOCATED,
                    allocation_id=allocation.allocation_id
                )

                await self._save_job(
                    target,
                    revision
                )

            except Exception:

                # Compensating Action
                try:

                    current = await self.get_job(job_id)

                    if (
                        current.allocation_id
                        == allocation.allocation_id
                        and current.resources_allocated
                    ):

                        # Database Write Already Committed
                        raise JobResourceError(
                            "Allocation is already tracked"
                        )

                    await self._release_remote(
                        allocation.allocation_id
                    )

                except Exception as compensation_error:

                    logger.error(
                        "Allocation compensation requires review: "
                        "job=%s allocation=%s error=%s",
                        job_id,
                        allocation.allocation_id,
                        type(compensation_error).__name__
                    )

                raise

            return target

    # Initialize Job
    async def initialize_job(
        self,
        job_id: UUID,
        request: JobInitializeRequest | BatchRequest
    ) -> JobInfo:

        batch = (
            request.batch
            if isinstance(
                request,
                JobInitializeRequest
            )
            else request
        )

        batch = BatchRequest.model_validate(
            batch.model_dump()
        )

        return await self._protected(
            self._initialize_job(
                job_id,
                batch
            )
        )

    async def _initialize_job(
        self,
        job_id: UUID,
        batch: BatchRequest
    ) -> JobInfo:

        async with self._get_lock(job_id):

            job, revision = (
                await self._get_job_revision(job_id)
            )

            self._require_state(
                job,
                JobStatus.ALLOCATED
            )

            await asyncio.to_thread(
                self._repository.initialize_job,
                job_id,
                batch,
                revision
            )

            return await self.get_job(job_id)

    # Verify Remote Allocation Before Execution
    async def _verify_allocation(
        self,
        job: JobInfo
    ) -> None:

        if (
            not job.resources_allocated
            or job.allocation_id is None
        ):

            raise JobResourceError(
                "Job does not have allocated resources"
            )

        allocation = (
            await self._resource_client.get_allocation(
                job.allocation_id
            )
        )

        if (
            allocation.allocation_id != job.allocation_id
            or allocation.job_id != job.job_id
            or allocation.workers != job.workers
            or allocation.cpu_threads
                != job.workers * job.config.parallelism
            or allocation.memory_bytes
                != job.workers * job.config.memory_cost_bytes
        ):

            raise JobResourceError(
                "Remote allocation does not match job"
            )

    # Execute Job
    async def execute_job(
        self,
        job_id: UUID
    ) -> JobInfo:

        return await self._protected(
            self._execute_job(job_id)
        )

    async def _execute_job(
        self,
        job_id: UUID
    ) -> JobInfo:

        async with self._get_lock(job_id):

            job, revision = (
                await self._get_job_revision(job_id)
            )

            self._require_state(
                job,
                JobStatus.INITIALIZED
            )

            await self._verify_allocation(job)

            batch = await asyncio.to_thread(
                self._repository.get_input,
                job_id
            )

            running = JobStateMachine.transition(
                job,
                JobStatus.RUNNING
            )

            revision = await self._save_job(
                running,
                revision
            )

            try:

                # Real Argon2id Computation
                result = await asyncio.to_thread(
                    self._executor.execute,
                    batch,
                    running.workers
                )

                completed = JobStateMachine.transition(
                    running,
                    JobStatus.COMPLETED
                )

                job_result = JobResult(
                    job_id=job_id,
                    result=result,
                    completed_at=completed.finished_at
                )

                await asyncio.to_thread(
                    self._repository.complete_job,
                    completed,
                    job_result,
                    revision
                )

            except Exception:

                # Do Not Expose Plaintext Input in Errors
                current, current_revision = (
                    await self._get_job_revision(job_id)
                )

                if current.status == JobStatus.RUNNING:

                    failed = JobStateMachine.transition(
                        current,
                        JobStatus.FAILED,
                        error_message=(
                            "Computation or result persistence failed"
                        )
                    )

                    await self._save_job(
                        failed,
                        current_revision
                    )

                    try:

                        await self._release_locked(job_id)

                    except Exception:

                        logger.error(
                            "Failed job requires resource cleanup: %s",
                            job_id
                        )

                raise

            # Computation and Database Commit Have Finished
            return await self._release_locked(job_id)

    # Release Resources
    async def release_resources(
        self,
        job_id: UUID
    ) -> JobInfo:

        return await self._protected(
            self._release_resources(job_id)
        )

    async def _release_resources(
        self,
        job_id: UUID
    ) -> JobInfo:

        async with self._get_lock(job_id):

            return await self._release_locked(job_id)

    # Caller Must Hold Per-Job Lock
    async def _release_locked(
        self,
        job_id: UUID
    ) -> JobInfo:

        job, revision = (
            await self._get_job_revision(job_id)
        )

        if not JobStateMachine.is_terminal(job.status):

            raise InvalidJobStateError(
                "Only terminal jobs may release resources"
            )

        if not job.resources_allocated:

            return job

        if job.allocation_id is None:

            raise RepositoryIntegrityError(
                "Allocated job has no allocation ID"
            )

        await self._release_remote(
            job.allocation_id
        )

        released = JobStateMachine.release_resources(
            job
        )

        await self._save_job(
            released,
            revision
        )

        return released

    # Mark Job as Failed and Release Resources
    async def fail_job(
        self,
        job_id: UUID,
        error_message: str
    ) -> JobInfo:

        return await self._protected(
            self._fail_job(
                job_id,
                error_message
            )
        )

    async def _fail_job(
        self,
        job_id: UUID,
        error_message: str
    ) -> JobInfo:

        async with self._get_lock(job_id):

            job, revision = (
                await self._get_job_revision(job_id)
            )

            if job.status == JobStatus.RUNNING:

                raise InvalidJobStateError(
                    "Running computation cannot be failed externally"
                )

            if JobStateMachine.is_terminal(job.status):

                raise InvalidJobStateError(
                    "Job is already terminal"
                )

            failed = JobStateMachine.transition(
                job,
                JobStatus.FAILED,
                error_message=error_message
            )

            await self._save_job(
                failed,
                revision
            )

            return await self._release_locked(job_id)
