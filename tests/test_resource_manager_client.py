import asyncio
import json

from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest

from pydantic import ValidationError

from common.config import RESOURCE_MANAGER_URL
from common.models import HealthResponse
from common.resource_manager_client import ResourceManagerClient

from services.resource_manager.models import (
    AllocationRequest,
    AllocationRecord,
    ResourceStatus,
    AvailabilityResponse,
    SystemStatus
)


# Test Configuration
TEST_URL = "http://resource-manager.test"
TEST_TIMEOUT = 3.0

MIB = 1024**2


# Mock HTTP Client
@pytest.fixture
def mock_client(monkeypatch):

    original_client = httpx.AsyncClient

    @asynccontextmanager
    async def create(handler):

        transport = httpx.MockTransport(handler)

        def factory(*args, **kwargs):

            kwargs["transport"] = transport

            return original_client(*args, **kwargs)

        with monkeypatch.context() as patch:

            patch.setattr(
                httpx,
                "AsyncClient",
                factory
            )

            client = ResourceManagerClient(
                resource_manager_url=TEST_URL,
                timeout=TEST_TIMEOUT
            )

        try:

            yield client

        finally:

            await client.close()

    return create


# Common Resource Status
@pytest.fixture
def resource_status():

    return ResourceStatus(
        total_workers=2,
        allocated_workers=0,
        total_cpu_threads=8,
        allocated_cpu_threads=0,
        total_memory_bytes=2048 * MIB,
        allocated_memory_bytes=0
    )


# Common Allocation Request
@pytest.fixture
def allocation_request():

    return AllocationRequest(
        job_id=uuid4(),
        workers=1,
        cpu_threads=4,
        memory_bytes=512 * MIB
    )


# Common Allocation Record
@pytest.fixture
def allocation_record(allocation_request):

    return AllocationRecord(
        **allocation_request.model_dump()
    )


# RMC-001
def test_default_configuration():

    async def execute():

        client = ResourceManagerClient()

        try:

            assert (
                str(client._client.base_url).rstrip("/")
                == RESOURCE_MANAGER_URL.rstrip("/")
            )

            assert client._client.timeout.connect == 5.0
            assert client._client.timeout.read == 5.0
            assert not client._client.is_closed

        finally:

            await client.close()

        assert client._client.is_closed

    asyncio.run(execute())


# RMC-002
def test_custom_configuration(mock_client):

    def handler(request):

        pytest.fail("Unexpected HTTP request")

    async def execute():

        async with mock_client(handler) as client:

            assert (
                str(client._client.base_url).rstrip("/")
                == TEST_URL
            )

            assert client._client.timeout.connect == TEST_TIMEOUT
            assert client._client.timeout.read == TEST_TIMEOUT

        assert client._client.is_closed

    asyncio.run(execute())


# RMC-003
def test_health_check(mock_client):

    payload = {
        "service": "ResourceManager",
        "status": "UP",
        "version": "0.1.0"
    }

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/health"

        return httpx.Response(
            200,
            json=payload
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.health_check()

            assert isinstance(result, HealthResponse)
            assert result.service == "ResourceManager"
            assert result.status == "UP"

    asyncio.run(execute())


# RMC-004
def test_system_status(mock_client):

    payload = {
        "cpu_physical_cores": 4,
        "cpu_logical_cores": 8,
        "cpu_usage_percent": 25.0,
        "memory_total_bytes": 8192 * MIB,
        "memory_available_bytes": 4096 * MIB,
        "memory_usage_percent": 50.0
    }

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/system"

        return httpx.Response(
            200,
            json=payload
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.get_system_status()

            assert isinstance(result, SystemStatus)
            assert result.cpu_logical_cores == 8
            assert result.memory_usage_percent == 50.0

            assert (
                result.memory_unavailable_bytes
                == 4096 * MIB
            )

    asyncio.run(execute())


# RMC-005
def test_resource_status(
    mock_client,
    resource_status
):

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/resources"

        return httpx.Response(
            200,
            json=resource_status.model_dump(mode="json")
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.get_status()

            assert isinstance(result, ResourceStatus)
            assert result == resource_status
            assert result.available_workers == 2
            assert result.available_cpu_threads == 8
            assert result.available_memory_bytes == 2048 * MIB

    asyncio.run(execute())


# RMC-006
@pytest.mark.parametrize(
    "workers, cpu_threads, memory_bytes, expected",
    [
        (1, None, None, True),
        (2, None, None, True),
        (3, None, None, False),
        (1, 4, None, True),
        (1, None, 512 * MIB, True),
        (1, 4, 512 * MIB, True),
        (1, 9, 512 * MIB, False),
        (1, 4, 4096 * MIB, False)
    ]
)
def test_resource_availability(
    mock_client,
    resource_status,
    workers,
    cpu_threads,
    memory_bytes,
    expected
):

    expected_params = {
        "workers": str(workers)
    }

    if cpu_threads is not None:
        expected_params["cpu_threads"] = str(cpu_threads)

    if memory_bytes is not None:
        expected_params["memory_bytes"] = str(memory_bytes)

    resolved_cpu = (
        workers
        if cpu_threads is None
        else cpu_threads
    )

    resolved_memory = (
        workers * 64 * MIB
        if memory_bytes is None
        else memory_bytes
    )

    payload = AvailabilityResponse(
        **resource_status.model_dump(
            exclude_computed_fields=True
        ),
        requested_workers=workers,
        requested_cpu_threads=resolved_cpu,
        requested_memory_bytes=resolved_memory
    )

    def handler(request):

        assert request.method == "GET"

        assert (
            request.url.path
            == "/resources/availability"
        )

        assert dict(request.url.params) == expected_params

        return httpx.Response(
            200,
            json=payload.model_dump(mode="json")
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.check_availability(
                workers=workers,
                cpu_threads=cpu_threads,
                memory_bytes=memory_bytes
            )

            assert isinstance(result, AvailabilityResponse)
            assert result.requested_workers == workers
            assert result.requested_cpu_threads == resolved_cpu
            assert result.requested_memory_bytes == resolved_memory
            assert result.available is expected

    asyncio.run(execute())


# RMC-007
def test_allocate_resources(
    mock_client,
    allocation_request,
    allocation_record
):

    def handler(request):

        assert request.method == "POST"
        assert request.url.path == "/allocations"

        assert json.loads(request.content) == (
            allocation_request.model_dump(mode="json")
        )

        return httpx.Response(
            201,
            json=allocation_record.model_dump(mode="json")
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.allocate(
                allocation_request
            )

            assert isinstance(result, AllocationRecord)
            assert result == allocation_record

    asyncio.run(execute())


# RMC-008
@pytest.mark.parametrize("count", [0, 1, 3])
def test_list_allocations(mock_client, count):

    records = [
        AllocationRecord(job_id=uuid4())
        for _ in range(count)
    ]

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/allocations"

        return httpx.Response(
            200,
            json=[
                record.model_dump(mode="json")
                for record in records
            ]
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.list_allocations()

            assert result == records

            assert all(
                isinstance(record, AllocationRecord)
                for record in result
            )

    asyncio.run(execute())


# RMC-009
def test_get_allocation(
    mock_client,
    allocation_record
):

    allocation_id = allocation_record.allocation_id

    def handler(request):

        assert request.method == "GET"

        assert (
            request.url.path
            == f"/allocations/{allocation_id}"
        )

        return httpx.Response(
            200,
            json=allocation_record.model_dump(mode="json")
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.get_allocation(
                allocation_id
            )

            assert result == allocation_record

    asyncio.run(execute())


# RMC-010
def test_release_resources(mock_client):

    allocation_id = uuid4()

    def handler(request):

        assert request.method == "DELETE"

        assert (
            request.url.path
            == f"/allocations/{allocation_id}"
        )

        return httpx.Response(204)

    async def execute():

        async with mock_client(handler) as client:

            result = await client.release(
                allocation_id
            )

            assert result is None

    asyncio.run(execute())


# RMC-011
@pytest.mark.parametrize(
    "status_code",
    [409, 422, 500, 503]
)
def test_allocation_http_error(
    mock_client,
    allocation_request,
    status_code
):

    calls = []

    def handler(request):

        assert request.method == "POST"
        assert request.url.path == "/allocations"

        calls.append(request)

        return httpx.Response(
            status_code,
            json={"detail": "Test error"}
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(httpx.HTTPStatusError) as error:

                await client.allocate(
                    allocation_request
                )

            assert (
                error.value.response.status_code
                == status_code
            )

    asyncio.run(execute())

    # Allocation requests must not be retried
    assert len(calls) == 1


# RMC-012
@pytest.mark.parametrize(
    "method_name",
    ["get_allocation", "release"]
)
def test_missing_allocation(
    mock_client,
    method_name
):

    allocation_id = uuid4()

    def handler(request):

        assert (
            request.url.path
            == f"/allocations/{allocation_id}"
        )

        return httpx.Response(
            404,
            json={"detail": "Allocation not found"}
        )

    async def execute():

        async with mock_client(handler) as client:

            operation = getattr(
                client,
                method_name
            )

            with pytest.raises(httpx.HTTPStatusError) as error:

                await operation(allocation_id)

            assert error.value.response.status_code == 404

    asyncio.run(execute())


# RMC-013
@pytest.mark.parametrize(
    "exception_type",
    [
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        httpx.PoolTimeout
    ]
)
def test_network_error(
    mock_client,
    allocation_request,
    exception_type
):

    calls = []

    def handler(request):

        calls.append(request)

        raise exception_type(
            "Simulated network failure",
            request=request
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(exception_type):

                await client.allocate(
                    allocation_request
                )

    asyncio.run(execute())

    assert len(calls) == 1


# RMC-014
def test_invalid_json(mock_client):

    def handler(request):

        return httpx.Response(
            200,
            content=b"Not valid JSON",
            headers={
                "Content-Type": "application/json"
            }
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(json.JSONDecodeError):

                await client.get_status()

    asyncio.run(execute())


# RMC-015
def test_invalid_response_model(mock_client):

    def handler(request):

        return httpx.Response(
            200,
            json={"unexpected": "data"}
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(ValidationError):

                await client.get_status()

    asyncio.run(execute())


# RMC-016
def test_invalid_resource_capacity(mock_client):

    def handler(request):

        return httpx.Response(
            200,
            json={
                "total_workers": 2,
                "allocated_workers": 3,
                "total_cpu_threads": 8,
                "allocated_cpu_threads": 0,
                "total_memory_bytes": 2048 * MIB,
                "allocated_memory_bytes": 0
            }
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(ValidationError):

                await client.get_status()

    asyncio.run(execute())


# RMC-017
def test_client_close(mock_client):

    def handler(request):

        pytest.fail("Unexpected HTTP request")

    async def execute():

        async with mock_client(handler) as client:

            assert not client._client.is_closed

        assert client._client.is_closed

        with pytest.raises(RuntimeError):

            await client.health_check()

    asyncio.run(execute())


# RMC-018
def test_client_cleanup_after_failure(mock_client):

    def handler(request):

        raise httpx.ConnectError(
            "Connection failed",
            request=request
        )

    async def execute():

        with pytest.raises(httpx.ConnectError):

            async with mock_client(handler) as client:

                await client.health_check()

        assert client._client.is_closed

    asyncio.run(execute())


# RMC-019
def test_availability_http_validation_error(mock_client):

    def handler(request):

        return httpx.Response(
            422,
            json={
                "detail": "Invalid resource requirement"
            }
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(httpx.HTTPStatusError) as error:

                await client.check_availability(
                    workers=2,
                    cpu_threads=1
                )

            assert error.value.response.status_code == 422

    asyncio.run(execute())


# RMC-020
def test_multiple_requests_reuse_client(mock_client):

    calls = []

    def handler(request):

        calls.append(request.url.path)

        return httpx.Response(
            200,
            json={
                "service": "ResourceManager",
                "status": "UP"
            }
        )

    async def execute():

        async with mock_client(handler) as client:

            original = client._client

            for _ in range(3):

                result = await client.health_check()

                assert result.status == "UP"
                assert client._client is original

    asyncio.run(execute())

    assert calls == ["/health"] * 3
