from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Barrier
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from services.resource_manager.main import app

from services.resource_manager.manager import (
    ResourceManager,
    InsufficientResourcesError,
    DuplicateAllocationError
)

from services.resource_manager.models import AllocationRequest


# Test Configuration
TEST_CAPACITY = 2
TEST_CPU_THREADS = 8
TEST_MEMORY_BYTES = 2048 * 1024**2
MIB = 1024**2
CONCURRENT_REQUESTS = 16
BARRIER_TIMEOUT = 10


# Isolated Resource Manager
@pytest.fixture
def manager():
    return ResourceManager(
        total_workers=TEST_CAPACITY,
        total_cpu_threads=TEST_CPU_THREADS,
        total_memory_bytes=TEST_MEMORY_BYTES
    )


# Isolated API Test Client
@pytest.fixture
def client(monkeypatch, manager):

    @asynccontextmanager
    async def test_lifespan(application):
        application.state.manager = manager
        yield

    monkeypatch.setattr(
        app.router,
        "lifespan_context",
        test_lifespan
    )

    with TestClient(app) as test_client:
        yield test_client


# Common Test Data
@pytest.fixture
def allocation_data():
    return {
        "job_id": str(uuid4()),
        "workers": 1
    }


# Common Allocation Helper
def allocate(client, data):

    response = client.post(
        "/allocations",
        json=data
    )

    assert response.status_code == 201, response.text

    return response.json()


# Common Concurrent Execution Helper
def run_concurrently(operation, count):

    barrier = Barrier(
        count,
        timeout=BARRIER_TIMEOUT
    )

    def execute(index):
        barrier.wait()
        return operation(index)

    with ThreadPoolExecutor(
        max_workers=count
    ) as executor:

        return list(
            executor.map(execute, range(count))
        )


# RM-001
def test_health_check(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["service"] == "ResourceManager"
    assert data["status"] == "UP"


# RM-002
def test_system_status(client):

    response = client.get("/system")

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["cpu_usage_percent"] <= 100
    assert 0 <= data["memory_usage_percent"] <= 100

    assert data["memory_total_bytes"] > 0

    assert (
        0
        <= data["memory_available_bytes"]
        <= data["memory_total_bytes"]
    )

    assert data["memory_unavailable_bytes"] == (
        data["memory_total_bytes"]
        - data["memory_available_bytes"]
    )

    for key in (
        "cpu_physical_cores",
        "cpu_logical_cores"
    ):
        assert data[key] is None or data[key] >= 1


# RM-003
def test_initial_resource_status(client):

    response = client.get("/resources")

    assert response.status_code == 200

    data = response.json()

    assert data["total_workers"] == TEST_CAPACITY
    assert data["allocated_workers"] == 0
    assert data["available_workers"] == TEST_CAPACITY
    assert data["utilization_percent"] == 0


# RM-004 / RM-005
@pytest.mark.parametrize(
    "workers, expected",
    [
        (TEST_CAPACITY, True),
        (TEST_CAPACITY + 1, False)
    ],
    ids=["available", "unavailable"]
)
def test_resource_availability(
    client,
    workers,
    expected
):

    response = client.get(
        "/resources/availability",
        params={"workers": workers}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["requested_workers"] == workers
    assert data["available"] is expected


# RM-006
def test_allocate_resources(client, allocation_data):

    record = allocate(client, allocation_data)

    assert record["job_id"] == allocation_data["job_id"]
    assert record["workers"] == allocation_data["workers"]

    assert "allocation_id" in record
    assert "allocated_at" in record


# RM-007
def test_resource_status_after_allocation(
    client,
    allocation_data
):

    allocate(client, allocation_data)

    data = client.get("/resources").json()

    assert data["allocated_workers"] == 1
    assert data["available_workers"] == TEST_CAPACITY - 1

    assert data["utilization_percent"] == round(
        1 / TEST_CAPACITY * 100,
        2
    )


# RM-008
def test_duplicate_allocation(client, allocation_data):

    allocate(client, allocation_data)

    response = client.post(
        "/allocations",
        json=allocation_data
    )

    assert response.status_code == 409
    assert "detail" in response.json()

    assert len(
        client.get("/allocations").json()
    ) == 1


# RM-009
def test_insufficient_resources(client):

    allocate(
        client,
        {
            "job_id": str(uuid4()),
            "workers": TEST_CAPACITY
        }
    )

    response = client.post(
        "/allocations",
        json={
            "job_id": str(uuid4()),
            "workers": 1
        }
    )

    assert response.status_code == 503
    assert "detail" in response.json()

    status = client.get("/resources").json()

    assert status["available_workers"] == 0
    assert status["allocated_workers"] == TEST_CAPACITY


# RM-010
def test_list_allocations(client):

    assert client.get("/allocations").json() == []

    first = allocate(
        client,
        {
            "job_id": str(uuid4()),
            "workers": 1
        }
    )

    second = allocate(
        client,
        {
            "job_id": str(uuid4()),
            "workers": 1
        }
    )

    response = client.get("/allocations")

    assert response.status_code == 200
    assert len(response.json()) == 2

    assert first in response.json()
    assert second in response.json()


# RM-011
def test_get_allocation(client, allocation_data):

    record = allocate(client, allocation_data)

    response = client.get(
        f"/allocations/{record['allocation_id']}"
    )

    assert response.status_code == 200
    assert response.json() == record


# RM-012
def test_get_missing_allocation(client):

    response = client.get(
        f"/allocations/{uuid4()}"
    )

    assert response.status_code == 404
    assert "detail" in response.json()


# RM-013
def test_release_resources(client, allocation_data):

    record = allocate(client, allocation_data)

    allocation_id = record["allocation_id"]

    response = client.delete(
        f"/allocations/{allocation_id}"
    )

    assert response.status_code == 204
    assert response.content == b""

    assert client.get(
        f"/allocations/{allocation_id}"
    ).status_code == 404

    assert client.get("/allocations").json() == []

    status = client.get("/resources").json()

    assert status["allocated_workers"] == 0
    assert status["available_workers"] == TEST_CAPACITY


# RM-014
def test_release_missing_allocation(client):

    response = client.delete(
        f"/allocations/{uuid4()}"
    )

    assert response.status_code == 404


# RM-015
def test_reallocate_after_release(
    client,
    allocation_data
):

    first = allocate(client, allocation_data)

    response = client.delete(
        f"/allocations/{first['allocation_id']}"
    )

    assert response.status_code == 204

    second = allocate(client, allocation_data)

    assert first["allocation_id"] != second["allocation_id"]
    assert first["job_id"] == second["job_id"]


# RM-016
@pytest.mark.parametrize(
    "changes",
    [
        {"workers": 0},
        {"workers": -1},
        {"workers": 1.5},
        {"workers": "1"},
        {"workers": True},
        {"job_id": "invalid-uuid"}
    ],
    ids=[
        "zero_workers",
        "negative_workers",
        "fractional_workers",
        "string_workers",
        "boolean_workers",
        "invalid_job_id"
    ]
)
def test_invalid_allocation(
    client,
    allocation_data,
    changes
):

    response = client.post(
        "/allocations",
        json={**allocation_data, **changes}
    )

    assert response.status_code == 422
    assert client.get("/allocations").json() == []


# RM-017
@pytest.mark.parametrize(
    "workers",
    [0, -1, "invalid"],
    ids=["zero", "negative", "invalid"]
)
def test_invalid_availability(client, workers):

    response = client.get(
        "/resources/availability",
        params={"workers": workers}
    )

    assert response.status_code == 422


# RM-018
def test_openapi_responses(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    post_responses = paths[
        "/allocations"
    ]["post"]["responses"]

    assert "201" in post_responses
    assert "409" in post_responses
    assert "503" in post_responses
    assert "422" in post_responses

    allocation_path = paths[
        "/allocations/{allocation_id}"
    ]

    assert "404" in allocation_path["get"]["responses"]
    assert "404" in allocation_path["delete"]["responses"]
    assert "204" in allocation_path["delete"]["responses"]


# RM-019
@pytest.mark.parametrize("attempt", range(5))
def test_concurrent_allocation(manager, attempt):

    def operation(index):

        request = AllocationRequest(
            job_id=uuid4(),
            workers=1
        )

        try:
            manager.allocate(request)
            return 201

        except InsufficientResourcesError:
            return 503

    results = run_concurrently(
        operation,
        CONCURRENT_REQUESTS
    )

    assert results.count(201) == TEST_CAPACITY

    assert results.count(503) == (
        CONCURRENT_REQUESTS - TEST_CAPACITY
    )

    status = manager.get_status()

    assert status.allocated_workers == TEST_CAPACITY
    assert status.available_workers == 0

    assert len(
        manager.list_allocations()
    ) == TEST_CAPACITY


# RM-020
def test_concurrent_duplicate_allocation(manager):

    job_id = uuid4()

    def operation(index):

        request = AllocationRequest(
            job_id=job_id,
            workers=1
        )

        try:
            manager.allocate(request)
            return 201

        except DuplicateAllocationError:
            return 409

    results = run_concurrently(
        operation,
        CONCURRENT_REQUESTS
    )

    assert results.count(201) == 1

    assert results.count(409) == (
        CONCURRENT_REQUESTS - 1
    )

    assert len(manager.list_allocations()) == 1
    assert manager.get_status().allocated_workers == 1


# RM-021
def test_concurrent_release(manager):

    records = [
        manager.allocate(
            AllocationRequest(
                job_id=uuid4(),
                workers=1
            )
        )
        for _ in range(TEST_CAPACITY)
    ]

    def operation(index):

        return manager.release(
            records[index].allocation_id
        )

    results = run_concurrently(
        operation,
        TEST_CAPACITY
    )

    assert len(results) == TEST_CAPACITY
    assert manager.list_allocations() == []

    status = manager.get_status()

    assert status.allocated_workers == 0
    assert status.available_workers == TEST_CAPACITY
    assert status.utilization_percent == 0

# RM-022
def test_initial_multidimensional_status(client):

    response = client.get("/resources")

    assert response.status_code == 200

    data = response.json()

    assert data["total_workers"] == TEST_CAPACITY
    assert data["total_cpu_threads"] == TEST_CPU_THREADS
    assert data["total_memory_bytes"] == TEST_MEMORY_BYTES

    assert data["allocated_workers"] == 0
    assert data["allocated_cpu_threads"] == 0
    assert data["allocated_memory_bytes"] == 0

    assert data["available_workers"] == TEST_CAPACITY
    assert data["available_cpu_threads"] == TEST_CPU_THREADS
    assert data["available_memory_bytes"] == TEST_MEMORY_BYTES

    assert data["utilization_percent"] == 0
    assert data["cpu_utilization_percent"] == 0
    assert data["memory_utilization_percent"] == 0


# RM-023
@pytest.mark.parametrize("workers", [1, 2, 3])
def test_resource_default_consistency(
    client,
    workers
):

    request = AllocationRequest(
        job_id=uuid4(),
        workers=workers
    )

    response = client.get(
        "/resources/availability",
        params={"workers": workers}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["requested_workers"] == request.workers

    assert (
        data["requested_cpu_threads"]
        == request.cpu_threads
        == workers
    )

    assert (
        data["requested_memory_bytes"]
        == request.memory_bytes
        == workers * 64 * MIB
    )

    assert data["available"] is (
        workers <= TEST_CAPACITY
    )

    allocation = client.post(
        "/allocations",
        json={
            "job_id": str(request.job_id),
            "workers": workers
        }
    )

    if workers <= TEST_CAPACITY:
        assert allocation.status_code == 201
        record = allocation.json()

        assert record["workers"] == data["requested_workers"]
        assert record["cpu_threads"] == data["requested_cpu_threads"]
        assert record["memory_bytes"] == data["requested_memory_bytes"]

    else:
        assert allocation.status_code == 503
        assert client.get("/allocations").json() == []


# RM-024
def test_custom_resource_requirements(client):

    requirements = {
        "workers": 1,
        "cpu_threads": 4,
        "memory_bytes": 512 * MIB
    }

    response = client.get(
        "/resources/availability",
        params=requirements
    )

    assert response.status_code == 200
    assert response.json()["available"] is True

    record = allocate(
        client,
        {
            "job_id": str(uuid4()),
            **requirements
        }
    )

    for key, value in requirements.items():
        assert record[key] == value

    status = client.get("/resources").json()

    assert status["allocated_workers"] == 1
    assert status["allocated_cpu_threads"] == 4
    assert status["allocated_memory_bytes"] == 512 * MIB

    assert status["available_workers"] == 1
    assert status["available_cpu_threads"] == 4
    assert status["available_memory_bytes"] == 1536 * MIB

    assert status["cpu_utilization_percent"] == 50
    assert status["memory_utilization_percent"] == 25


# RM-025 / RM-026 / RM-027
@pytest.mark.parametrize(
    "requirements",
    [
        {
            "workers": 1,
            "cpu_threads": 9,
            "memory_bytes": 64 * MIB
        },
        {
            "workers": 1,
            "cpu_threads": 1,
            "memory_bytes": 2049 * MIB
        },
        {
            "workers": 3,
            "cpu_threads": 9,
            "memory_bytes": 2049 * MIB
        }
    ],
    ids=[
        "RM-025-cpu",
        "RM-026-memory",
        "RM-027-multiple"
    ]
)
def test_multidimensional_insufficient_resources(
    client,
    requirements
):

    before = client.get("/resources").json()

    availability = client.get(
        "/resources/availability",
        params=requirements
    )

    assert availability.status_code == 200
    assert availability.json()["available"] is False

    response = client.post(
        "/allocations",
        json={
            "job_id": str(uuid4()),
            **requirements
        }
    )

    assert response.status_code == 503
    assert "detail" in response.json()

    assert client.get("/allocations").json() == []
    assert client.get("/resources").json() == before


# RM-028
def test_exact_resource_capacity(client):

    requirements = {
        "workers": TEST_CAPACITY,
        "cpu_threads": TEST_CPU_THREADS,
        "memory_bytes": TEST_MEMORY_BYTES
    }

    record = allocate(
        client,
        {
            "job_id": str(uuid4()),
            **requirements
        }
    )

    for key, value in requirements.items():
        assert record[key] == value

    status = client.get("/resources").json()

    assert status["available_workers"] == 0
    assert status["available_cpu_threads"] == 0
    assert status["available_memory_bytes"] == 0

    assert status["utilization_percent"] == 100
    assert status["cpu_utilization_percent"] == 100
    assert status["memory_utilization_percent"] == 100


# RM-029
@pytest.mark.parametrize(
    "requirements",
    [
        {
            "workers": 2,
            "cpu_threads": 2,
            "memory_bytes": 64 * MIB
        },
        {
            "workers": 1,
            "cpu_threads": 5,
            "memory_bytes": 64 * MIB
        },
        {
            "workers": 1,
            "cpu_threads": 1,
            "memory_bytes": 1537 * MIB
        }
    ],
    ids=["workers", "cpu", "memory"]
)
def test_failed_allocation_is_atomic(
    client,
    requirements
):

    allocate(
        client,
        {
            "job_id": str(uuid4()),
            "workers": 1,
            "cpu_threads": 4,
            "memory_bytes": 512 * MIB
        }
    )

    before_status = client.get("/resources").json()
    before_records = client.get("/allocations").json()

    response = client.post(
        "/allocations",
        json={
            "job_id": str(uuid4()),
            **requirements
        }
    )

    assert response.status_code == 503

    assert (
        client.get("/resources").json()
        == before_status
    )

    assert (
        client.get("/allocations").json()
        == before_records
    )


# RM-030
def test_release_all_resource_dimensions(client):

    before = client.get("/resources").json()

    record = allocate(
        client,
        {
            "job_id": str(uuid4()),
            "workers": 2,
            "cpu_threads": 6,
            "memory_bytes": 1024 * MIB
        }
    )

    response = client.delete(
        f"/allocations/{record['allocation_id']}"
    )

    assert response.status_code == 204
    assert response.content == b""

    assert client.get("/resources").json() == before
    assert client.get("/allocations").json() == []


# RM-031
@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, "1", True],
    ids=[
        "zero",
        "negative",
        "fractional",
        "string",
        "boolean"
    ]
)
def test_invalid_cpu_threads(client, value):

    response = client.post(
        "/allocations",
        json={
            "job_id": str(uuid4()),
            "workers": 1,
            "cpu_threads": value
        }
    )

    assert response.status_code == 422
    assert client.get("/allocations").json() == []


# RM-031: Query Validation
@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, "invalid"]
)
def test_invalid_cpu_query(client, value):

    response = client.get(
        "/resources/availability",
        params={"cpu_threads": value}
    )

    assert response.status_code == 422


# RM-032
@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, "1024", True],
    ids=[
        "zero",
        "negative",
        "fractional",
        "string",
        "boolean"
    ]
)
def test_invalid_memory_bytes(client, value):

    response = client.post(
        "/allocations",
        json={
            "job_id": str(uuid4()),
            "workers": 1,
            "memory_bytes": value
        }
    )

    assert response.status_code == 422
    assert client.get("/allocations").json() == []


# RM-032: Query Validation
@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, "invalid"]
)
def test_invalid_memory_query(client, value):

    response = client.get(
        "/resources/availability",
        params={"memory_bytes": value}
    )

    assert response.status_code == 422


# RM-033
def test_cpu_threads_cannot_be_less_than_workers(client):

    requirements = {
        "workers": 2,
        "cpu_threads": 1,
        "memory_bytes": 128 * MIB
    }

    response = client.get(
        "/resources/availability",
        params=requirements
    )

    assert response.status_code == 422

    response = client.post(
        "/allocations",
        json={
            "job_id": str(uuid4()),
            **requirements
        }
    )

    assert response.status_code == 422
    assert client.get("/allocations").json() == []


# Multidimensional Concurrent Allocation Helper
def run_resource_competition(
    manager,
    requirements
):

    def operation(index):

        request = AllocationRequest(
            job_id=uuid4(),
            **requirements
        )

        try:
            return manager.allocate(request)

        except InsufficientResourcesError:
            return None

    results = run_concurrently(
        operation,
        CONCURRENT_REQUESTS
    )

    successful = [
        record
        for record in results
        if record is not None
    ]

    assert len(successful) == 2
    assert results.count(None) == 14

    assert len(manager.list_allocations()) == 2

    assert len({
        record.allocation_id
        for record in successful
    }) == 2

    return successful


# RM-034
@pytest.mark.parametrize("attempt", range(5))
def test_concurrent_cpu_competition(attempt):

    manager = ResourceManager(
        total_workers=16,
        total_cpu_threads=8,
        total_memory_bytes=4096 * MIB
    )

    run_resource_competition(
        manager,
        {
            "workers": 1,
            "cpu_threads": 4,
            "memory_bytes": 64 * MIB
        }
    )

    status = manager.get_status()

    assert status.allocated_workers == 2
    assert status.allocated_cpu_threads == 8
    assert status.allocated_memory_bytes == 128 * MIB

    assert status.available_workers == 14
    assert status.available_cpu_threads == 0
    assert status.available_memory_bytes == 3968 * MIB


# RM-035
@pytest.mark.parametrize("attempt", range(5))
def test_concurrent_memory_competition(attempt):

    manager = ResourceManager(
        total_workers=16,
        total_cpu_threads=32,
        total_memory_bytes=2048 * MIB
    )

    run_resource_competition(
        manager,
        {
            "workers": 1,
            "cpu_threads": 1,
            "memory_bytes": 1024 * MIB
        }
    )

    status = manager.get_status()

    assert status.allocated_workers == 2
    assert status.allocated_cpu_threads == 2
    assert status.allocated_memory_bytes == 2048 * MIB

    assert status.available_workers == 14
    assert status.available_cpu_threads == 30
    assert status.available_memory_bytes == 0


# RM-036
@pytest.mark.parametrize("attempt", range(5))
def test_concurrent_multidimensional_lifecycle(
    manager,
    attempt
):

    before = manager.get_status().model_dump()

    records = run_resource_competition(
        manager,
        {
            "workers": 1,
            "cpu_threads": 4,
            "memory_bytes": 1024 * MIB
        }
    )

    status = manager.get_status()

    assert status.available_workers == 0
    assert status.available_cpu_threads == 0
    assert status.available_memory_bytes == 0

    def release_operation(index):

        return manager.release(
            records[index].allocation_id
        )

    released = run_concurrently(
        release_operation,
        len(records)
    )

    assert len(released) == 2
    assert manager.list_allocations() == []

    assert manager.get_status().model_dump() == before
