import threading

from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest

from fastapi.testclient import TestClient

from engines.models import (
    Argon2Config,
    HashInput,
    BatchRequest
)

from engines.argon2_engine import Argon2Engine

from services.resource_manager.manager import (
    ResourceManager,
    InsufficientResourcesError,
    AllocationNotFoundError
)

from services.vector_proc.main import (
    app,
    ExecutionManager
)

from services.vector_proc.coordinator import JobCoordinator
from services.vector_proc.repository import JobRepository


MIB = 1024**2


# Real Resource Allocation Adapter
class LocalResourceClient:

    def __init__(self):

        self.manager = ResourceManager(
            total_workers=2,
            total_cpu_threads=8,
            total_memory_bytes=2048 * MIB
        )

        self.allocation_error = None

    @staticmethod
    def raise_http_error(code, method):

        request = httpx.Request(
            method,
            "http://resource-manager.test/allocations"
        )

        httpx.Response(
            code,
            request=request
        ).raise_for_status()

    async def allocate(self, request):

        if self.allocation_error is not None:

            raise self.allocation_error

        try:

            return self.manager.allocate(request)

        except InsufficientResourcesError:

            self.raise_http_error(503, "POST")

    async def get_allocation(self, allocation_id):

        try:

            return self.manager.get_allocation(
                allocation_id
            )

        except AllocationNotFoundError:

            self.raise_http_error(404, "GET")

    async def release(self, allocation_id):

        try:

            self.manager.release(
                allocation_id
            )

        except AllocationNotFoundError:

            self.raise_http_error(404, "DELETE")


@pytest.fixture
def components(tmp_path):

    repository = JobRepository(
        tmp_path / "api_test.db"
    )

    resource_client = LocalResourceClient()

    coordinator = JobCoordinator(
        repository,
        resource_client
    )

    executions = ExecutionManager(
        coordinator
    )

    return (
        repository,
        resource_client,
        coordinator,
        executions
    )


@pytest.fixture
def client(monkeypatch, components):

    repository, resource_client, coordinator, executions = (
        components
    )

    @asynccontextmanager
    async def test_lifespan(application):

        application.state.repository = repository

        application.state.coordinator = coordinator

        application.state.executions = executions

        try:

            yield

        finally:

            await executions.shutdown()

    monkeypatch.setattr(
        app.router,
        "lifespan_context",
        test_lifespan
    )

    with TestClient(app) as client:

        yield client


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


def create_job(client, batch, workers=1):

    response = client.post(
        "/jobs",
        json={
            "workers": workers,
            "total_records": batch.total_records,
            "config": batch.config.model_dump(
                mode="json"
            )
        }
    )

    assert response.status_code == 201, response.text

    return response.json()


def allocate_job(client, job_id):

    response = client.post(
        f"/jobs/{job_id}/allocate"
    )

    assert response.status_code == 200, response.text

    return response.json()


def prepare_job(client, batch, workers=1):

    job = create_job(
        client,
        batch,
        workers
    )

    job_id = job["job_id"]

    allocate_job(
        client,
        job_id
    )

    response = client.post(
        f"/jobs/{job_id}/initialize",
        json={
            "batch": batch.model_dump(
                mode="json"
            )
        }
    )

    assert response.status_code == 200, response.text

    return response.json()


def wait_for_idle(client, components):

    executions = components[3]

    client.portal.call(
        executions.wait_for_idle
    )


# VPA-001
def test_health_check(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["service"] == "VectorProc"

    assert response.json()["status"] == "UP"


# VPA-002
def test_create_job(client, batch):

    job = create_job(client, batch)

    assert job["status"] == "CREATED"

    assert job["allocation_id"] is None

    assert not job["resources_allocated"]


# VPA-003
def test_create_job_location(client):

    response = client.post(
        "/jobs",
        json={
            "workers": 1,
            "total_records": 10
        }
    )

    assert response.status_code == 201

    job_id = response.json()["job_id"]

    assert response.headers["Location"] == (
        f"/jobs/{job_id}"
    )


# VPA-004
def test_list_jobs(client, batch):

    assert client.get("/jobs").json() == []

    first = create_job(client, batch)

    second = create_job(client, batch)

    jobs = client.get("/jobs").json()

    assert len(jobs) == 2

    assert {
        job["job_id"]
        for job in jobs
    } == {
        first["job_id"],
        second["job_id"]
    }


# VPA-005
def test_filter_jobs(client, batch):

    first = create_job(client, batch)

    second = create_job(client, batch)

    allocate_job(
        client,
        first["job_id"]
    )

    response = client.get(
        "/jobs",
        params={"status": "CREATED"}
    )

    assert response.status_code == 200

    assert response.json() == [second]


# VPA-006
def test_get_job(client, batch):

    job = create_job(client, batch)

    response = client.get(
        f"/jobs/{job['job_id']}"
    )

    assert response.status_code == 200

    assert response.json() == job


# VPA-007
@pytest.mark.parametrize(
    "method, suffix",
    [
        ("GET", ""),
        ("GET", "/result"),
        ("POST", "/allocate"),
        ("POST", "/execute"),
        ("POST", "/release"),
        ("POST", "/fail")
    ]
)
def test_missing_job(client, method, suffix):

    kwargs = {}

    if suffix == "/fail":

        kwargs["json"] = {
            "error_message": "Synthetic failure"
        }

    response = client.request(
        method,
        f"/jobs/{uuid4()}{suffix}",
        **kwargs
    )

    assert response.status_code == 404


# VPA-008
@pytest.mark.parametrize(
    "payload",
    [
        {"workers": 0, "total_records": 10},
        {"workers": -1, "total_records": 10},
        {"workers": True, "total_records": 10},
        {"workers": "1", "total_records": 10},
        {"workers": 1.5, "total_records": 10},
        {"workers": 2, "total_records": 1},
        {"workers": 1, "total_records": 0},
        {"workers": 1, "total_records": 10001}
    ]
)
def test_invalid_job_creation(client, payload):

    response = client.post(
        "/jobs",
        json=payload
    )

    assert response.status_code == 422

    assert client.get("/jobs").json() == []


# VPA-009
def test_invalid_job_uuid(client):

    response = client.get(
        "/jobs/invalid-uuid"
    )

    assert response.status_code == 422


# VPA-010
def test_allocate_resources(client, batch, components):

    job = create_job(
        client,
        batch,
        workers=2
    )

    allocated = allocate_job(
        client,
        job["job_id"]
    )

    assert allocated["status"] == "ALLOCATED"

    assert allocated["resources_allocated"]

    status = components[1].manager.get_status()

    assert status.allocated_workers == 2

    assert status.allocated_cpu_threads == 2

    assert status.allocated_memory_bytes == 16 * MIB


# VPA-011
def test_duplicate_allocation(client, batch):

    job = create_job(client, batch)

    allocate_job(
        client,
        job["job_id"]
    )

    response = client.post(
        f"/jobs/{job['job_id']}/allocate"
    )

    assert response.status_code == 409


# VPA-012
def test_resource_exhaustion(client, batch):

    first = create_job(
        client,
        batch,
        workers=2
    )

    second = create_job(
        client,
        batch
    )

    allocate_job(
        client,
        first["job_id"]
    )

    response = client.post(
        f"/jobs/{second['job_id']}/allocate"
    )

    assert response.status_code == 503

    assert client.get(
        f"/jobs/{second['job_id']}"
    ).json()["status"] == "CREATED"


# VPA-013
def test_initialize_job(client, batch, components):

    job = prepare_job(
        client,
        batch
    )

    assert job["status"] == "INITIALIZED"

    from uuid import UUID

    stored = components[0].get_input(
        UUID(job["job_id"])
    )

    assert stored == batch


# VPA-014
def test_initialize_without_allocation(client, batch):

    job = create_job(client, batch)

    response = client.post(
        f"/jobs/{job['job_id']}/initialize",
        json={
            "batch": batch.model_dump(mode="json")
        }
    )

    assert response.status_code == 409


# VPA-015
@pytest.mark.parametrize(
    "mismatch",
    ["config", "count"]
)
def test_initialization_mismatch(
    client,
    batch,
    mismatch
):

    job = create_job(client, batch)

    allocate_job(
        client,
        job["job_id"]
    )

    invalid = batch.model_copy(deep=True)

    if mismatch == "config":

        invalid.config.time_cost = 2

    else:

        invalid.records = invalid.records[:1]

    response = client.post(
        f"/jobs/{job['job_id']}/initialize",
        json={
            "batch": invalid.model_dump(mode="json")
        }
    )

    assert response.status_code == 422


# VPA-016
def test_execute_real_computation(
    client,
    batch,
    components
):

    job = prepare_job(
        client,
        batch,
        workers=2
    )

    job_id = job["job_id"]

    response = client.post(
        f"/jobs/{job_id}/execute"
    )

    assert response.status_code == 202

    assert response.json()["accepted"] is True

    assert response.headers["Location"] == (
        f"/jobs/{job_id}"
    )

    wait_for_idle(
        client,
        components
    )

    completed = client.get(
        f"/jobs/{job_id}"
    ).json()

    assert completed["status"] == "COMPLETED"

    assert not completed["resources_allocated"]

    response = client.get(
        f"/jobs/{job_id}/result"
    )

    assert response.status_code == 200

    result = response.json()["result"]

    assert result["metrics"]["total_records"] == 4

    assert result["metrics"]["workers"] == 2

    engine = Argon2Engine(
        batch.config
    )

    for record, output in zip(
        batch.records,
        result["results"],
        strict=True
    ):

        assert output["record_id"] == record.record_id

        assert engine.verify(
            record.password,
            output["encoded_hash"]
        )

    assert components[1].manager.list_allocations() == []


# VPA-017
def test_execute_invalid_state(client, batch):

    job = create_job(client, batch)

    response = client.post(
        f"/jobs/{job['job_id']}/execute"
    )

    assert response.status_code == 409


# VPA-018
def test_result_before_completion(client, batch):

    job = create_job(client, batch)

    response = client.get(
        f"/jobs/{job['job_id']}/result"
    )

    assert response.status_code == 409


# VPA-019
def test_running_job_and_resource_competition(
    client,
    batch,
    components,
    monkeypatch
):

    repository, resource_client, coordinator, executions = (
        components
    )

    entered = threading.Event()

    proceed = threading.Event()

    original_execute = coordinator._executor.execute

    def controlled_execute(request, workers):

        entered.set()

        if not proceed.wait(timeout=10):

            raise RuntimeError(
                "Synchronization timeout"
            )

        return original_execute(
            request,
            workers
        )

    monkeypatch.setattr(
        coordinator._executor,
        "execute",
        controlled_execute
    )

    first = prepare_job(
        client,
        batch,
        workers=2
    )

    second = create_job(
        client,
        batch
    )

    first_id = first["job_id"]

    second_id = second["job_id"]

    try:

        response = client.post(
            f"/jobs/{first_id}/execute"
        )

        assert response.status_code == 202

        assert entered.wait(timeout=10)

        running = client.get(
            f"/jobs/{first_id}"
        ).json()

        assert running["status"] == "RUNNING"

        assert resource_client.manager.get_status().allocated_workers == 2

        # Health API remains responsive.
        assert client.get("/health").status_code == 200

        # Duplicate execution is rejected.
        assert client.post(
            f"/jobs/{first_id}/execute"
        ).status_code == 409

        # Running jobs cannot release resources.
        assert client.post(
            f"/jobs/{first_id}/release"
        ).status_code == 409

        # Running jobs cannot be externally failed.
        assert client.post(
            f"/jobs/{first_id}/fail",
            json={
                "error_message": "Synthetic failure"
            }
        ).status_code == 409

        # No result while computation is active.
        assert client.get(
            f"/jobs/{first_id}/result"
        ).status_code == 409

        # All workers are occupied.
        assert client.post(
            f"/jobs/{second_id}/allocate"
        ).status_code == 503

    finally:

        proceed.set()

        wait_for_idle(
            client,
            components
        )

    assert client.get(
        f"/jobs/{first_id}"
    ).json()["status"] == "COMPLETED"

    assert client.post(
        f"/jobs/{second_id}/allocate"
    ).status_code == 200


# VPA-020
@pytest.mark.parametrize(
    "state",
    ["CREATED", "ALLOCATED", "INITIALIZED"]
)
def test_fail_job(
    client,
    batch,
    components,
    state
):

    if state == "INITIALIZED":

        job = prepare_job(
            client,
            batch
        )

    else:

        job = create_job(
            client,
            batch
        )

        if state == "ALLOCATED":

            allocate_job(
                client,
                job["job_id"]
            )

    response = client.post(
        f"/jobs/{job['job_id']}/fail",
        json={
            "error_message": "Synthetic failure"
        }
    )

    assert response.status_code == 200

    failed = response.json()

    assert failed["status"] == "FAILED"

    assert not failed["resources_allocated"]

    assert components[1].manager.list_allocations() == []


# VPA-021
def test_release_terminal_job(client, batch):

    job = create_job(
        client,
        batch
    )

    job_id = job["job_id"]

    response = client.post(
        f"/jobs/{job_id}/fail",
        json={
            "error_message": "Synthetic failure"
        }
    )

    assert response.status_code == 200

    failed = response.json()

    released = client.post(
        f"/jobs/{job_id}/release"
    )

    assert released.status_code == 200

    assert released.json() == failed


# VPA-022
def test_blank_failure_message(client, batch):

    job = create_job(client, batch)

    response = client.post(
        f"/jobs/{job['job_id']}/fail",
        json={
            "error_message": "   "
        }
    )

    assert response.status_code == 422


# VPA-023
@pytest.mark.parametrize(
    "error_type, expected",
    [
        (httpx.ConnectError, 503),
        (httpx.ConnectTimeout, 504),
        (httpx.ReadTimeout, 504),
        (httpx.WriteTimeout, 504),
        (httpx.PoolTimeout, 504)
    ]
)
def test_upstream_network_failure(
    client,
    batch,
    components,
    error_type,
    expected
):

    resource_client = components[1]

    resource_client.allocation_error = error_type(
        "Injected upstream failure"
    )

    job = create_job(
        client,
        batch
    )

    response = client.post(
        f"/jobs/{job['job_id']}/allocate"
    )

    assert response.status_code == expected


# VPA-024
def test_plaintext_not_exposed(
    client,
    batch
):

    job = create_job(
        client,
        batch
    )

    job_id = job["job_id"]

    allocate_job(
        client,
        job_id
    )

    secret = "synthetic-private-input"

    payload = batch.model_dump(mode="json")

    payload["records"][0]["password"] = secret

    payload["records"][0]["record_id"] = ""

    response = client.post(
        f"/jobs/{job_id}/initialize",
        json={"batch": payload}
    )

    assert response.status_code == 422

    assert secret not in response.text


# VPA-025
def test_openapi_documentation(client):

    response = client.get(
        "/openapi.json"
    )

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "201" in paths[
        "/jobs"
    ]["post"]["responses"]

    assert "202" in paths[
        "/jobs/{job_id}/execute"
    ]["post"]["responses"]

    assert "503" in paths[
        "/jobs/{job_id}/allocate"
    ]["post"]["responses"]

    assert "409" in paths[
        "/jobs/{job_id}/result"
    ]["get"]["responses"]


# VPA-026
def test_async_computation_failure(
    client,
    batch,
    components,
    monkeypatch
):

    coordinator = components[2]

    def reject_execution(*args, **kwargs):

        raise RuntimeError(
            "Injected computation failure"
        )

    monkeypatch.setattr(
        coordinator._executor,
        "execute",
        reject_execution
    )

    job = prepare_job(
        client,
        batch
    )

    job_id = job["job_id"]

    response = client.post(
        f"/jobs/{job_id}/execute"
    )

    assert response.status_code == 202

    wait_for_idle(
        client,
        components
    )

    failed = client.get(
        f"/jobs/{job_id}"
    ).json()

    assert failed["status"] == "FAILED"

    assert not failed["resources_allocated"]

    assert components[1].manager.list_allocations() == []


# VPA-027
def test_no_repeat_execution_after_completion(
    client,
    batch,
    components
):

    job = prepare_job(
        client,
        batch
    )

    job_id = job["job_id"]

    assert client.post(
        f"/jobs/{job_id}/execute"
    ).status_code == 202

    wait_for_idle(
        client,
        components
    )

    assert client.post(
        f"/jobs/{job_id}/execute"
    ).status_code == 409


# VPA-028
def test_execution_service_shutdown(
    client,
    batch,
    components
):

    job = prepare_job(
        client,
        batch
    )

    job_id = job["job_id"]

    executions = components[3]

    client.portal.call(
        executions.shutdown
    )

    response = client.post(
        f"/jobs/{job_id}/execute"
    )

    assert response.status_code == 503
