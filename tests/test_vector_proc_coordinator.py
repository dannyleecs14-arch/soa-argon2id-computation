import asyncio
import threading

from uuid import uuid4

import httpx
import pytest

from engines.models import (
    Argon2Config,
    HashInput,
    BatchRequest
)

from engines.executor import BatchExecutor

from engines.argon2_engine import Argon2Engine

from services.resource_manager.manager import (
    ResourceManager,
    InsufficientResourcesError,
    AllocationNotFoundError
)

from services.vector_proc.models import (
    JobCreateRequest,
    JobInitializeRequest,
    JobStatus
)

from services.vector_proc.repository import JobRepository

from services.vector_proc.coordinator import JobCoordinator

from services.vector_proc.exceptions import (
    InvalidJobStateError,
    JobNotFoundError,
    JobResultNotFoundError,
    JobResourceError,
    RepositoryIntegrityError,
    RepositoryError
)


MIB = 1024**2


# Resource Manager Adapter
# Uses Real Allocation Logic Without Network
class LocalResourceClient:

    def __init__(self):

        self.manager = ResourceManager(
            total_workers=2,
            total_cpu_threads=8,
            total_memory_bytes=2048 * MIB
        )

        self.allocate_calls = 0
        self.release_calls = 0

        self.fail_release = False

    async def allocate(self, request):

        self.allocate_calls += 1

        try:

            return self.manager.allocate(request)

        except InsufficientResourcesError:

            req = httpx.Request(
                "POST",
                "http://resource-manager.test/allocations"
            )

            response = httpx.Response(
                503,
                request=req
            )

            response.raise_for_status()

    async def get_allocation(self, allocation_id):

        try:

            return self.manager.get_allocation(
                allocation_id
            )

        except AllocationNotFoundError:

            req = httpx.Request(
                "GET",
                f"http://resource-manager.test/"
                f"allocations/{allocation_id}"
            )

            response = httpx.Response(
                404,
                request=req
            )

            response.raise_for_status()

    async def release(self, allocation_id):

        self.release_calls += 1

        if self.fail_release:

            raise httpx.ConnectError(
                "Injected release failure"
            )

        try:

            self.manager.release(
                allocation_id
            )

        except AllocationNotFoundError:

            req = httpx.Request(
                "DELETE",
                f"http://resource-manager.test/"
                f"allocations/{allocation_id}"
            )

            response = httpx.Response(
                404,
                request=req
            )

            response.raise_for_status()


# Isolated Coordinator Components
@pytest.fixture
def components(tmp_path):

    repository = JobRepository(
        tmp_path / "coordinator.db"
    )

    client = LocalResourceClient()

    coordinator = JobCoordinator(
        repository,
        client
    )

    return coordinator, repository, client


@pytest.fixture
def batch():

    return BatchRequest(
        config=Argon2Config(
            memory_cost=8 * 1024,
            time_cost=1,
            parallelism=1
        ),
        records=[
            HashInput(
                record_id=f"record-{i}",
                password=f"synthetic-password-{i}"
            )
            for i in range(4)
        ]
    )


async def create(
    coordinator,
    batch,
    workers=1
):

    return await coordinator.create_job(
        JobCreateRequest(
            workers=workers,
            total_records=batch.total_records,
            config=batch.config
        )
    )


async def prepare(
    coordinator,
    batch,
    workers=1
):

    job = await create(
        coordinator,
        batch,
        workers
    )

    await coordinator.allocate_resources(
        job.job_id
    )

    return await coordinator.initialize_job(
        job.job_id,
        JobInitializeRequest(batch=batch)
    )


# VPC-001
def test_create_job(components, batch):

    coordinator, repository, client = components

    async def execute():

        job = await create(
            coordinator,
            batch
        )

        assert job.status == JobStatus.CREATED
        assert job.allocation_id is None

        assert repository.get_job(
            job.job_id
        ) == job

        assert client.allocate_calls == 0

    asyncio.run(execute())


# VPC-002
def test_allocate_resources(components, batch):

    coordinator, repository, client = components

    async def execute():

        job = await create(
            coordinator,
            batch,
            workers=2
        )

        allocated = (
            await coordinator.allocate_resources(
                job.job_id
            )
        )

        assert allocated.status == JobStatus.ALLOCATED
        assert allocated.resources_allocated

        record = client.manager.get_allocation(
            allocated.allocation_id
        )

        assert record.job_id == job.job_id
        assert record.workers == 2
        assert record.cpu_threads == 2
        assert record.memory_bytes == 16 * MIB

    asyncio.run(execute())


# VPC-003
def test_resource_exhaustion(components, batch):

    coordinator, repository, client = components

    async def execute():

        first = await create(
            coordinator,
            batch,
            workers=2
        )

        second = await create(
            coordinator,
            batch
        )

        await coordinator.allocate_resources(
            first.job_id
        )

        with pytest.raises(
            httpx.HTTPStatusError
        ) as error:

            await coordinator.allocate_resources(
                second.job_id
            )

        assert error.value.response.status_code == 503

        assert repository.get_job(
            second.job_id
        ).status == JobStatus.CREATED

        assert len(
            client.manager.list_allocations()
        ) == 1

    asyncio.run(execute())


# VPC-004
def test_initialize_job(components, batch):

    coordinator, repository, client = components

    async def execute():

        initialized = await prepare(
            coordinator,
            batch
        )

        assert initialized.status == JobStatus.INITIALIZED

        assert repository.get_input(
            initialized.job_id
        ) == batch

    asyncio.run(execute())


# VPC-005
def test_complete_real_computation(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        job = await prepare(
            coordinator,
            batch,
            workers=2
        )

        completed = await coordinator.execute_job(
            job.job_id
        )

        assert completed.status == JobStatus.COMPLETED
        assert not completed.resources_allocated

        assert completed.allocation_id == job.allocation_id

        result = await coordinator.get_result(
            job.job_id
        )

        assert result.result.metrics.workers == 2

        assert result.result.metrics.total_records == (
            batch.total_records
        )

        assert result.result.metrics.throughput > 0

        engine = Argon2Engine(batch.config)

        for record, output in zip(
            batch.records,
            result.result.results,
            strict=True
        ):

            assert output.record_id == record.record_id

            assert engine.verify(
                record.password,
                output.encoded_hash
            )

        assert not repository.has_input(job.job_id)

        assert client.manager.list_allocations() == []

    asyncio.run(execute())


# VPC-006
def test_reallocate_after_completion(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        first = await prepare(
            coordinator,
            batch,
            workers=2
        )

        second = await create(
            coordinator,
            batch,
            workers=2
        )

        with pytest.raises(httpx.HTTPStatusError):

            await coordinator.allocate_resources(
                second.job_id
            )

        await coordinator.execute_job(
            first.job_id
        )

        allocated = (
            await coordinator.allocate_resources(
                second.job_id
            )
        )

        assert allocated.status == JobStatus.ALLOCATED

        assert client.manager.get_status().allocated_workers == 2

    asyncio.run(execute())


# VPC-007
def test_duplicate_allocation(components, batch):

    coordinator, repository, client = components

    async def execute():

        job = await create(
            coordinator,
            batch
        )

        await coordinator.allocate_resources(
            job.job_id
        )

        with pytest.raises(InvalidJobStateError):

            await coordinator.allocate_resources(
                job.job_id
            )

        assert client.allocate_calls == 1

    asyncio.run(execute())


# VPC-008
@pytest.mark.parametrize(
    "operation",
    ["initialize", "execute", "release"]
)
def test_invalid_state(
    components,
    batch,
    operation
):

    coordinator, repository, client = components

    async def execute():

        job = await create(
            coordinator,
            batch
        )

        with pytest.raises(InvalidJobStateError):

            if operation == "initialize":

                await coordinator.initialize_job(
                    job.job_id,
                    batch
                )

            elif operation == "execute":

                await coordinator.execute_job(
                    job.job_id
                )

            else:

                await coordinator.release_resources(
                    job.job_id
                )

        assert client.manager.list_allocations() == []

    asyncio.run(execute())


# VPC-009
def test_missing_job(components):

    coordinator, repository, client = components

    async def execute():

        with pytest.raises(JobNotFoundError):

            await coordinator.get_job(uuid4())

    asyncio.run(execute())


# VPC-010
def test_missing_result(components, batch):

    coordinator, repository, client = components

    async def execute():

        job = await create(
            coordinator,
            batch
        )

        with pytest.raises(JobResultNotFoundError):

            await coordinator.get_result(
                job.job_id
            )

    asyncio.run(execute())


# VPC-011
def test_list_jobs(components, batch):

    coordinator, repository, client = components

    async def execute():

        first = await create(
            coordinator,
            batch
        )

        second = await create(
            coordinator,
            batch
        )

        await coordinator.allocate_resources(
            first.job_id
        )

        jobs = await coordinator.list_jobs()

        assert len(jobs) == 2

        created = await coordinator.list_jobs(
            JobStatus.CREATED
        )

        assert created == [second]

    asyncio.run(execute())


# VPC-012
def test_configuration_mismatch(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        job = await create(
            coordinator,
            batch
        )

        await coordinator.allocate_resources(
            job.job_id
        )

        invalid = batch.model_copy(deep=True)

        invalid.config.time_cost = 2

        with pytest.raises(RepositoryIntegrityError):

            await coordinator.initialize_job(
                job.job_id,
                invalid
            )

        assert repository.get_job(
            job.job_id
        ).status == JobStatus.ALLOCATED

        assert not repository.has_input(job.job_id)

    asyncio.run(execute())


# VPC-013
def test_allocation_compensation(
    components,
    batch,
    monkeypatch
):

    coordinator, repository, client = components

    async def execute():

        job = await create(
            coordinator,
            batch
        )

        def reject_update(*args, **kwargs):

            raise RepositoryError(
                "Injected database failure"
            )

        monkeypatch.setattr(
            repository,
            "update_job",
            reject_update
        )

        with pytest.raises(RepositoryError):

            await coordinator.allocate_resources(
                job.job_id
            )

        assert client.manager.list_allocations() == []

        assert client.release_calls == 1

        assert repository.get_job(
            job.job_id
        ).status == JobStatus.CREATED

    asyncio.run(execute())


# VPC-014
def test_computation_failure_cleanup(
    components,
    batch,
    monkeypatch
):

    coordinator, repository, client = components

    def reject_computation(*args, **kwargs):

        raise RuntimeError(
            "Injected computation failure"
        )

    monkeypatch.setattr(
        coordinator._executor,
        "execute",
        reject_computation
    )

    async def execute():

        job = await prepare(
            coordinator,
            batch
        )

        with pytest.raises(RuntimeError):

            await coordinator.execute_job(
                job.job_id
            )

        failed = repository.get_job(job.job_id)

        assert failed.status == JobStatus.FAILED

        assert not failed.resources_allocated

        assert failed.error_message is not None

        assert not repository.has_input(job.job_id)

        assert client.manager.list_allocations() == []

    asyncio.run(execute())


# VPC-015
def test_release_failure_and_retry(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        job = await prepare(
            coordinator,
            batch
        )

        client.fail_release = True

        with pytest.raises(httpx.ConnectError):

            await coordinator.execute_job(
                job.job_id
            )

        completed = repository.get_job(job.job_id)

        assert completed.status == JobStatus.COMPLETED

        assert completed.resources_allocated

        assert repository.get_result(
            job.job_id
        ).job_id == job.job_id

        client.fail_release = False

        released = await coordinator.release_resources(
            job.job_id
        )

        assert not released.resources_allocated

        assert client.manager.list_allocations() == []

    asyncio.run(execute())


# VPC-016
def test_release_is_idempotent(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        job = await prepare(
            coordinator,
            batch
        )

        first = await coordinator.execute_job(
            job.job_id
        )

        count = client.release_calls

        second = await coordinator.release_resources(
            job.job_id
        )

        assert first == second

        assert client.release_calls == count

    asyncio.run(execute())


# VPC-017
def test_already_released_remote_allocation(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        job = await prepare(
            coordinator,
            batch
        )

        client.fail_release = True

        with pytest.raises(httpx.ConnectError):

            await coordinator.execute_job(
                job.job_id
            )

        client.fail_release = False

        client.manager.release(
            job.allocation_id
        )

        released = await coordinator.release_resources(
            job.job_id
        )

        assert not released.resources_allocated

    asyncio.run(execute())


# VPC-018
@pytest.mark.parametrize(
    "state",
    [
        JobStatus.CREATED,
        JobStatus.ALLOCATED,
        JobStatus.INITIALIZED
    ]
)
def test_explicit_failure(
    components,
    batch,
    state
):

    coordinator, repository, client = components

    async def execute():

        job = await create(
            coordinator,
            batch
        )

        if state in {
            JobStatus.ALLOCATED,
            JobStatus.INITIALIZED
        }:

            await coordinator.allocate_resources(
                job.job_id
            )

        if state == JobStatus.INITIALIZED:

            await coordinator.initialize_job(
                job.job_id,
                batch
            )

        failed = await coordinator.fail_job(
            job.job_id,
            "Synthetic failure"
        )

        assert failed.status == JobStatus.FAILED

        assert not failed.resources_allocated

        assert not repository.has_input(job.job_id)

        assert client.manager.list_allocations() == []

    asyncio.run(execute())


# VPC-019
def test_concurrent_duplicate_allocation(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        job = await create(
            coordinator,
            batch
        )

        results = await asyncio.gather(
            *[
                coordinator.allocate_resources(
                    job.job_id
                )
                for _ in range(8)
            ],
            return_exceptions=True
        )

        errors = [
            result
            for result in results
            if isinstance(
                result,
                InvalidJobStateError
            )
        ]

        assert len(errors) == 7

        assert client.allocate_calls == 1

        assert len(
            client.manager.list_allocations()
        ) == 1

    asyncio.run(execute())


# VPC-020
def test_concurrent_resource_competition(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        jobs = [
            await create(
                coordinator,
                batch
            )
            for _ in range(8)
        ]

        results = await asyncio.gather(
            *[
                coordinator.allocate_resources(
                    job.job_id
                )
                for job in jobs
            ],
            return_exceptions=True
        )

        errors = [
            result
            for result in results
            if isinstance(
                result,
                httpx.HTTPStatusError
            )
        ]

        assert len(errors) == 6

        assert all(
            error.response.status_code == 503
            for error in errors
        )

        assert client.manager.get_status().allocated_workers == 2

    asyncio.run(execute())


# VPC-021
def test_concurrent_duplicate_execution(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        job = await prepare(
            coordinator,
            batch
        )

        results = await asyncio.gather(
            coordinator.execute_job(job.job_id),
            coordinator.execute_job(job.job_id),
            return_exceptions=True
        )

        assert sum(
            isinstance(result, InvalidJobStateError)
            for result in results
        ) == 1

        assert repository.get_job(
            job.job_id
        ).status == JobStatus.COMPLETED

        assert client.release_calls == 1

    asyncio.run(execute())


# VPC-022
def test_caller_cancellation_preserves_computation(
    components,
    batch,
    monkeypatch
):

    coordinator, repository, client = components

    entered = threading.Event()
    proceed = threading.Event()

    original_execute = coordinator._executor.execute

    def controlled_execution(request, workers):

        entered.set()

        if not proceed.wait(timeout=10):

            raise RuntimeError(
                "Test synchronization timeout"
            )

        return original_execute(
            request,
            workers
        )

    monkeypatch.setattr(
        coordinator._executor,
        "execute",
        controlled_execution
    )

    async def execute():

        job = await prepare(
            coordinator,
            batch
        )

        task = asyncio.create_task(
            coordinator.execute_job(job.job_id)
        )

        try:

            assert await asyncio.to_thread(
                entered.wait,
                10
            )

            task.cancel()

            with pytest.raises(asyncio.CancelledError):

                await task

            assert repository.get_job(
                job.job_id
            ).status == JobStatus.RUNNING

            assert client.manager.get_status().allocated_workers == 1

        finally:

            proceed.set()

            await coordinator.wait_for_idle()

        assert repository.get_job(
            job.job_id
        ).status == JobStatus.COMPLETED

        assert client.manager.list_allocations() == []

    asyncio.run(execute())


# VPC-023
def test_missing_remote_allocation(
    components,
    batch
):

    coordinator, repository, client = components

    async def execute():

        job = await prepare(
            coordinator,
            batch
        )

        client.manager.release(
            job.allocation_id
        )

        with pytest.raises(httpx.HTTPStatusError):

            await coordinator.execute_job(
                job.job_id
            )

        assert repository.get_job(
            job.job_id
        ).status == JobStatus.INITIALIZED

    asyncio.run(execute())


# VPC-024
def test_shutdown(components, batch):

    coordinator, repository, client = components

    async def execute():

        await coordinator.shutdown()

        with pytest.raises(RuntimeError):

            await create(
                coordinator,
                batch
            )

    asyncio.run(execute())


# VPC-025
def test_database_completion_failure(
    components,
    batch,
    monkeypatch
):

    coordinator, repository, client = components

    def reject_completion(*args, **kwargs):

        raise RepositoryError(
            "Injected completion failure"
        )

    monkeypatch.setattr(
        repository,
        "complete_job",
        reject_completion
    )

    async def execute():

        job = await prepare(
            coordinator,
            batch
        )

        with pytest.raises(RepositoryError):

            await coordinator.execute_job(
                job.job_id
            )

        failed = repository.get_job(job.job_id)

        assert failed.status == JobStatus.FAILED

        assert not failed.resources_allocated

        assert not repository.has_input(job.job_id)

        assert client.manager.list_allocations() == []

    asyncio.run(execute())
