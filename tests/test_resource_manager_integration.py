import asyncio

from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest

from common.resource_manager_client import ResourceManagerClient
from common.models import HealthResponse

from services.resource_manager.main import app
from services.resource_manager.manager import ResourceManager

from services.resource_manager.models import (
    AllocationRequest,
    AllocationRecord,
    ResourceStatus,
    AvailabilityResponse,
    SystemStatus
)


# Test Configuration
TEST_URL = "http://resource-manager.integration.test"

MIB = 1024**2

TOTAL_WORKERS = 2
TOTAL_CPU_THREADS = 8
TOTAL_MEMORY_BYTES = 2048 * MIB

CONCURRENT_REQUESTS = 16
CONCURRENT_TIMEOUT = 15


# Isolated Resource Manager
@pytest.fixture
def manager():

    return ResourceManager(
        total_workers=TOTAL_WORKERS,
        total_cpu_threads=TOTAL_CPU_THREADS,
        total_memory_bytes=TOTAL_MEMORY_BYTES
    )


# Integrated Resource Manager Client
@pytest.fixture
def integration_client(monkeypatch, manager):

    original_client = httpx.AsyncClient

    @asynccontextmanager
    async def create():

        transport = httpx.ASGITransport(
            app=app,
            raise_app_exceptions=True
        )

        def factory(*args, **kwargs):

            kwargs["transport"] = transport

            return original_client(*args, **kwargs)

        with monkeypatch.context() as patch:

            patch.setattr(
                app.state,
                "manager",
                manager,
                raising=False
            )

            with monkeypatch.context() as client_patch:

                client_patch.setattr(
                    httpx,
                    "AsyncClient",
                    factory
                )

                client = ResourceManagerClient(
                    resource_manager_url=TEST_URL
                )

            try:

                yield client

            finally:

                await client.close()

    return create


# Common Allocation Request
def make_request(
    workers=1,
    cpu_threads=1,
    memory_bytes=64 * MIB,
    job_id=None
):

    return AllocationRequest(
        job_id=uuid4() if job_id is None else job_id,
        workers=workers,
        cpu_threads=cpu_threads,
        memory_bytes=memory_bytes
    )


# Assert Resource State
def assert_resources(
    status,
    workers=0,
    cpu_threads=0,
    memory_bytes=0
):

    assert status.total_workers == TOTAL_WORKERS
    assert status.total_cpu_threads == TOTAL_CPU_THREADS
    assert status.total_memory_bytes == TOTAL_MEMORY_BYTES

    assert status.allocated_workers == workers
    assert status.allocated_cpu_threads == cpu_threads
    assert status.allocated_memory_bytes == memory_bytes

    assert status.available_workers == (
        TOTAL_WORKERS - workers
    )

    assert status.available_cpu_threads == (
        TOTAL_CPU_THREADS - cpu_threads
    )

    assert status.available_memory_bytes == (
        TOTAL_MEMORY_BYTES - memory_bytes
    )

    assert status.utilization_percent == round(
        workers / TOTAL_WORKERS * 100, 2
    )

    assert status.cpu_utilization_percent == round(
        cpu_threads / TOTAL_CPU_THREADS * 100, 2
    )

    assert status.memory_utilization_percent == round(
        memory_bytes / TOTAL_MEMORY_BYTES * 100, 2
    )


# Assert HTTP Error
async def assert_http_error(status_code, operation):

    with pytest.raises(httpx.HTTPStatusError) as error:

        await operation

    assert error.value.response.status_code == status_code
    assert "detail" in error.value.response.json()


# Concurrent Execution Helper
async def run_concurrently(operations):

    operations = list(operations)

    start = asyncio.Event()
    all_ready = asyncio.Event()

    ready_count = 0

    async def execute(operation):

        nonlocal ready_count

        ready_count += 1

        if ready_count == len(operations):
            all_ready.set()

        await start.wait()

        try:

            return await operation()

        except httpx.HTTPStatusError as error:

            return error.response.status_code

    async def run():

        async with asyncio.TaskGroup() as group:

            tasks = [
                group.create_task(execute(operation))
                for operation in operations
            ]

            await all_ready.wait()

            start.set()

        return [
            task.result()
            for task in tasks
        ]

    return await asyncio.wait_for(
        run(),
        timeout=CONCURRENT_TIMEOUT
    )


# RMI-001
def test_health_check(integration_client):

    async def execute():

        async with integration_client() as client:

            result = await client.health_check()

            assert isinstance(result, HealthResponse)
            assert result.service == "ResourceManager"
            assert result.status == "UP"

    asyncio.run(execute())


# RMI-002
def test_system_status(integration_client):

    async def execute():

        async with integration_client() as client:

            result = await client.get_system_status()

            assert isinstance(result, SystemStatus)

            assert 0 <= result.cpu_usage_percent <= 100
            assert 0 <= result.memory_usage_percent <= 100

            assert result.memory_total_bytes > 0

            assert (
                0
                <= result.memory_available_bytes
                <= result.memory_total_bytes
            )

            assert result.memory_unavailable_bytes == (
                result.memory_total_bytes
                - result.memory_available_bytes
            )

    asyncio.run(execute())


# RMI-003
def test_initial_resources(integration_client):

    async def execute():

        async with integration_client() as client:

            status = await client.get_status()

            assert isinstance(status, ResourceStatus)

            assert_resources(status)

            assert await client.list_allocations() == []

    asyncio.run(execute())


# RMI-004
@pytest.mark.parametrize(
    "workers",
    [1, 2, 3]
)
def test_default_resource_requirements(
    integration_client,
    workers
):

    async def execute():

        async with integration_client() as client:

            request = AllocationRequest(
                job_id=uuid4(),
                workers=workers
            )

            result = await client.check_availability(
                workers=workers
            )

            assert isinstance(
                result,
                AvailabilityResponse
            )

            assert result.requested_workers == request.workers

            assert (
                result.requested_cpu_threads
                == request.cpu_threads
            )

            assert (
                result.requested_memory_bytes
                == request.memory_bytes
            )

            assert result.available is (
                workers <= TOTAL_WORKERS
            )

    asyncio.run(execute())


# RMI-005
def test_allocation_lifecycle(integration_client):

    async def execute():

        async with integration_client() as client:

            request = make_request(
                cpu_threads=4,
                memory_bytes=512 * MIB
            )

            record = await client.allocate(request)

            assert isinstance(record, AllocationRecord)
            assert record.job_id == request.job_id
            assert record.workers == request.workers
            assert record.cpu_threads == request.cpu_threads
            assert record.memory_bytes == request.memory_bytes

            assert await client.get_allocation(
                record.allocation_id
            ) == record

            assert await client.list_allocations() == [
                record
            ]

            assert_resources(
                await client.get_status(),
                workers=1,
                cpu_threads=4,
                memory_bytes=512 * MIB
            )

            result = await client.release(
                record.allocation_id
            )

            assert result is None

            assert_resources(
                await client.get_status()
            )

            assert await client.list_allocations() == []

    asyncio.run(execute())


# RMI-006
def test_duplicate_allocation(integration_client):

    async def execute():

        async with integration_client() as client:

            request = make_request()

            record = await client.allocate(request)

            await assert_http_error(
                409,
                client.allocate(request)
            )

            assert await client.list_allocations() == [
                record
            ]

            assert_resources(
                await client.get_status(),
                workers=1,
                cpu_threads=1,
                memory_bytes=64 * MIB
            )

    asyncio.run(execute())


# RMI-007 / RMI-008 / RMI-009
@pytest.mark.parametrize(
    "first_workers, first_cpu, first_memory",
    [
        (2, 2, 128 * MIB),
        (1, 8, 64 * MIB),
        (1, 1, 2048 * MIB)
    ],
    ids=[
        "worker_exhaustion",
        "cpu_exhaustion",
        "memory_exhaustion"
    ]
)
def test_resource_exhaustion(
    integration_client,
    first_workers,
    first_cpu,
    first_memory
):

    async def execute():

        async with integration_client() as client:

            record = await client.allocate(
                make_request(
                    workers=first_workers,
                    cpu_threads=first_cpu,
                    memory_bytes=first_memory
                )
            )

            availability = await client.check_availability()

            assert availability.available is False

            await assert_http_error(
                503,
                client.allocate(make_request())
            )

            assert_resources(
                await client.get_status(),
                workers=first_workers,
                cpu_threads=first_cpu,
                memory_bytes=first_memory
            )

            assert await client.list_allocations() == [
                record
            ]

            await client.release(record.allocation_id)

            assert_resources(
                await client.get_status()
            )

            availability = await client.check_availability()

            assert availability.available is True

    asyncio.run(execute())


# RMI-010
@pytest.mark.parametrize(
    "method_name",
    ["get_allocation", "release"]
)
def test_missing_allocation(
    integration_client,
    method_name
):

    async def execute():

        async with integration_client() as client:

            operation = getattr(
                client,
                method_name
            )

            await assert_http_error(
                404,
                operation(uuid4())
            )

            assert_resources(
                await client.get_status()
            )

    asyncio.run(execute())


# RMI-011
@pytest.mark.parametrize(
    "workers, cpu_threads, memory_bytes",
    [
        (0, None, None),
        (-1, None, None),
        (1, 0, None),
        (2, 1, None),
        (1, None, 0),
        (1, None, -1)
    ]
)
def test_invalid_resource_requirements(
    integration_client,
    workers,
    cpu_threads,
    memory_bytes
):

    async def execute():

        async with integration_client() as client:

            await assert_http_error(
                422,
                client.check_availability(
                    workers=workers,
                    cpu_threads=cpu_threads,
                    memory_bytes=memory_bytes
                )
            )

            assert_resources(
                await client.get_status()
            )

    asyncio.run(execute())


# RMI-012
@pytest.mark.parametrize(
    "workers, cpu_threads, memory_bytes",
    [
        (3, 3, 192 * MIB),
        (1, 9, 64 * MIB),
        (1, 1, 2049 * MIB)
    ],
    ids=[
        "workers",
        "cpu",
        "memory"
    ]
)
def test_failed_allocation_atomicity(
    integration_client,
    workers,
    cpu_threads,
    memory_bytes
):

    async def execute():

        async with integration_client() as client:

            existing = await client.allocate(
                make_request()
            )

            before_status = await client.get_status()

            before_records = await client.list_allocations()

            await assert_http_error(
                503,
                client.allocate(
                    make_request(
                        workers=workers,
                        cpu_threads=cpu_threads,
                        memory_bytes=memory_bytes
                    )
                )
            )

            assert await client.get_status() == before_status

            assert (
                await client.list_allocations()
                == before_records
            )

            assert before_records == [existing]

    asyncio.run(execute())


# RMI-013 / RMI-014 / RMI-015
@pytest.mark.parametrize(
    "cpu_threads, memory_bytes, expected_success",
    [
        (1, 64 * MIB, 2),
        (8, 64 * MIB, 1),
        (1, 2048 * MIB, 1)
    ],
    ids=[
        "workers",
        "cpu",
        "memory"
    ]
)
@pytest.mark.parametrize("attempt", range(3))
def test_concurrent_resource_allocation(
    integration_client,
    cpu_threads,
    memory_bytes,
    expected_success,
    attempt
):

    async def execute():

        async with integration_client() as client:

            requests = [
                make_request(
                    cpu_threads=cpu_threads,
                    memory_bytes=memory_bytes
                )
                for _ in range(CONCURRENT_REQUESTS)
            ]

            results = await run_concurrently(
                lambda request=request: client.allocate(request)
                for request in requests
            )

            records = [
                result
                for result in results
                if isinstance(result, AllocationRecord)
            ]

            assert len(records) == expected_success

            assert results.count(503) == (
                CONCURRENT_REQUESTS - expected_success
            )

            stored_records = await client.list_allocations()

            assert {
                record.allocation_id
                for record in stored_records
            } == {
                record.allocation_id
                for record in records
            }

            assert_resources(
                await client.get_status(),
                workers=expected_success,
                cpu_threads=expected_success * cpu_threads,
                memory_bytes=expected_success * memory_bytes
            )

            for record in records:

                await client.release(
                    record.allocation_id
                )

            assert_resources(
                await client.get_status()
            )

    asyncio.run(execute())


# RMI-016
def test_concurrent_duplicate_allocation(
    integration_client
):

    async def execute():

        async with integration_client() as client:

            request = make_request()

            results = await run_concurrently(
                lambda: client.allocate(request)
                for _ in range(CONCURRENT_REQUESTS)
            )

            records = [
                result
                for result in results
                if isinstance(result, AllocationRecord)
            ]

            assert len(records) == 1

            assert results.count(409) == (
                CONCURRENT_REQUESTS - 1
            )

            assert await client.list_allocations() == records

            assert_resources(
                await client.get_status(),
                workers=1,
                cpu_threads=1,
                memory_bytes=64 * MIB
            )

    asyncio.run(execute())


# RMI-017
def test_concurrent_release(integration_client):

    async def execute():

        async with integration_client() as client:

            records = [
                await client.allocate(
                    make_request(
                        cpu_threads=4,
                        memory_bytes=1024 * MIB
                    )
                )
                for _ in range(TOTAL_WORKERS)
            ]

            assert_resources(
                await client.get_status(),
                workers=TOTAL_WORKERS,
                cpu_threads=TOTAL_CPU_THREADS,
                memory_bytes=TOTAL_MEMORY_BYTES
            )

            results = await run_concurrently(
                lambda record=record: client.release(
                    record.allocation_id
                )
                for record in records
            )

            assert results == [None] * TOTAL_WORKERS

            assert await client.list_allocations() == []

            assert_resources(
                await client.get_status()
            )

    asyncio.run(execute())


# RMI-018
def test_concurrent_duplicate_release(
    integration_client
):

    async def execute():

        async with integration_client() as client:

            record = await client.allocate(
                make_request()
            )

            results = await run_concurrently(
                lambda: client.release(
                    record.allocation_id
                )
                for _ in range(CONCURRENT_REQUESTS)
            )

            assert results.count(None) == 1

            assert results.count(404) == (
                CONCURRENT_REQUESTS - 1
            )

            assert await client.list_allocations() == []

            assert_resources(
                await client.get_status()
            )

    asyncio.run(execute())


# RMI-019
def test_reallocation_after_release(
    integration_client
):

    async def execute():

        async with integration_client() as client:

            request = make_request()

            first = await client.allocate(request)

            await client.release(first.allocation_id)

            second = await client.allocate(request)

            assert first.job_id == second.job_id

            assert (
                first.allocation_id
                != second.allocation_id
            )

            assert await client.list_allocations() == [
                second
            ]

            await client.release(second.allocation_id)

            assert_resources(
                await client.get_status()
            )

    asyncio.run(execute())


# RMI-020
def test_client_cleanup(integration_client):

    async def execute():

        async with integration_client() as client:

            assert not client._client.is_closed

            await client.health_check()

        assert client._client.is_closed

        with pytest.raises(RuntimeError):

            await client.health_check()

    asyncio.run(execute())