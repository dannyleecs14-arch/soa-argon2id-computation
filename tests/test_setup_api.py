import asyncio

from contextlib import asynccontextmanager
from datetime import datetime, UTC
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from common.config import APP_VERSION
from common.models import ServiceRecord

from engines.models import (
    Argon2Config,
    BatchRequest,
    HashInput
)

from services.setup.main import (
    app,
    WorkflowExecutionManager
)

from services.setup.models import (
    WorkflowRequest,
    WorkflowStatus,
    CompensationStatus
)

from services.setup.orchestrator import (
    WorkflowOrchestrator
)

from services.setup.exceptions import (
    InvalidWorkflowStateError
)


S = WorkflowStatus
C = CompensationStatus


# Common Workflow Request
@pytest.fixture
def workflow_request():

    return WorkflowRequest(
        batch=BatchRequest(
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
                for i in range(3)
            ]
        ),
        workers=1,
        timeout_seconds=10.0,
        poll_interval_seconds=0.1
    )


# Isolated Orchestrator
@pytest.fixture
def orchestrator():

    return WorkflowOrchestrator()


# Isolated API Client
@pytest.fixture
def client(monkeypatch, orchestrator):

    async def execute(workflow_id):

        orchestrator._transition(
            workflow_id,
            S.DISCOVERING
        )

        return orchestrator._transition(
            workflow_id,
            S.FAILED,
            error_message="Controlled test failure"
        )

    monkeypatch.setattr(
        orchestrator,
        "execute_workflow",
        execute
    )

    @asynccontextmanager
    async def lifespan(application):

        executions = WorkflowExecutionManager(
            orchestrator
        )

        application.state.orchestrator = orchestrator
        application.state.executions = executions

        try:
            yield

        finally:
            await executions.shutdown()

    monkeypatch.setattr(
        app.router,
        "lifespan_context",
        lifespan
    )

    with TestClient(app) as test_client:
        yield test_client


# Common Submission Helper
def submit(client, workflow_request):

    response = client.post(
        "/workflows",
        json=workflow_request.model_dump(
            mode="json"
        )
    )

    assert response.status_code == 202, response.text

    return response


# SA-001
def test_health_check(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["service"] == "Setup"
    assert data["status"] == "UP"
    assert data["version"] == APP_VERSION


# SA-002
def test_submit_workflow(client, workflow_request):

    response = submit(client, workflow_request)

    data = response.json()

    assert data["accepted"] is True
    assert "workflow_id" in data

    workflow_id = data["workflow_id"]

    assert data["status_url"] == (
        f"/workflows/{workflow_id}"
    )

    assert data["result_url"] == (
        f"/workflows/{workflow_id}/result"
    )


# SA-003
def test_location_header(client, workflow_request):

    response = submit(client, workflow_request)

    assert response.headers["Location"] == (
        response.json()["status_url"]
    )


# SA-004
def test_get_workflow(client, workflow_request):

    accepted = submit(
        client,
        workflow_request
    ).json()

    response = client.get(
        accepted["status_url"]
    )

    assert response.status_code == 200

    data = response.json()

    assert data["workflow_id"] == accepted["workflow_id"]
    assert data["workers"] == 1
    assert data["total_records"] == 3
    assert len(data["events"]) >= 1


# SA-005
def test_empty_workflow_list(client):

    response = client.get("/workflows")

    assert response.status_code == 200
    assert response.json() == []


# SA-006
@pytest.mark.parametrize("count", [1, 2, 5])
def test_list_workflows(client, workflow_request, count):

    ids = set()

    for _ in range(count):

        response = submit(
            client,
            workflow_request
        )

        ids.add(response.json()["workflow_id"])

    response = client.get("/workflows")

    assert response.status_code == 200

    assert {
        item["workflow_id"]
        for item in response.json()
    } == ids


# SA-007
@pytest.mark.parametrize(
    "status",
    list(WorkflowStatus)
)
def test_workflow_status_filter(
    client,
    orchestrator,
    workflow_request,
    status
):

    orchestrator.create_workflow(
        workflow_request
    )

    response = client.get(
        "/workflows",
        params={"status": status.value}
    )

    assert response.status_code == 200

    data = response.json()

    if status == S.CREATED:
        assert len(data) == 1
    else:
        assert data == []


# SA-008
def test_invalid_status_filter(client):

    response = client.get(
        "/workflows",
        params={"status": "INVALID"}
    )

    assert response.status_code == 422


# SA-009
@pytest.mark.parametrize(
    "suffix",
    ["", "/result"]
)
def test_unknown_workflow(client, suffix):

    response = client.get(
        f"/workflows/{uuid4()}{suffix}"
    )

    assert response.status_code == 404

    assert response.json() == {
        "detail": "Workflow not found"
    }


# SA-010
@pytest.mark.parametrize(
    "method, suffix",
    [
        ("GET", ""),
        ("GET", "/result"),
        ("POST", "/compensate")
    ]
)
def test_invalid_uuid(client, method, suffix):

    response = client.request(
        method,
        f"/workflows/invalid-uuid{suffix}"
    )

    assert response.status_code == 422


# SA-011
def test_result_not_ready(
    client,
    orchestrator,
    workflow_request
):

    workflow = orchestrator.create_workflow(
        workflow_request
    )

    response = client.get(
        f"/workflows/{workflow.workflow_id}/result"
    )

    assert response.status_code == 409


# SA-012
@pytest.mark.parametrize(
    "changes",
    [
        {"workers": 0},
        {"workers": -1},
        {"workers": True},
        {"workers": "1"},
        {"workers": 1.5},
        {"workers": 4},
        {"timeout_seconds": 0},
        {"timeout_seconds": -1},
        {"timeout_seconds": 86401},
        {"poll_interval_seconds": 0},
        {"poll_interval_seconds": 31},
        {"unexpected_field": True}
    ]
)
def test_invalid_workflow_request(
    client,
    workflow_request,
    changes
):

    payload = workflow_request.model_dump(
        mode="json"
    )

    payload.update(changes)

    response = client.post(
        "/workflows",
        json=payload
    )

    assert response.status_code == 422

    assert response.json() == {
        "detail": "Request validation failed"
    }

    assert client.get("/workflows").json() == []


# SA-013
def test_missing_batch(client):

    response = client.post(
        "/workflows",
        json={"workers": 1}
    )

    assert response.status_code == 422


# SA-014
def test_invalid_json(client):

    response = client.post(
        "/workflows",
        content=b"{invalid-json",
        headers={
            "Content-Type": "application/json"
        }
    )

    assert response.status_code == 422


# SA-015
def test_validation_error_privacy(
    client,
    workflow_request
):

    secret = "synthetic-secret-DO-NOT-RETURN"

    payload = workflow_request.model_dump(
        mode="json"
    )

    payload["batch"]["records"][0]["password"] = secret
    payload["batch"]["records"][0]["record_id"] = ""

    response = client.post(
        "/workflows",
        json=payload
    )

    assert response.status_code == 422
    assert secret not in response.text
    assert "password" not in response.text


# SA-016
def test_workflow_response_privacy(
    client,
    workflow_request
):

    accepted = submit(
        client,
        workflow_request
    ).json()

    response = client.get(
        accepted["status_url"]
    )

    assert response.status_code == 200

    for record in workflow_request.batch.records:
        assert record.password not in response.text

    assert "batch" not in response.json()


# SA-017
def test_unknown_compensation(client):

    response = client.post(
        f"/workflows/{uuid4()}/compensate"
    )

    assert response.status_code == 404


# SA-018
def test_created_workflow_cannot_compensate(
    client,
    orchestrator,
    workflow_request
):

    workflow = orchestrator.create_workflow(
        workflow_request
    )

    response = client.post(
        f"/workflows/{workflow.workflow_id}/compensate"
    )

    assert response.status_code == 409


# SA-019
def test_compensation_dispatch(
    client,
    orchestrator,
    workflow_request,
    monkeypatch
):

    workflow = orchestrator.create_workflow(
        workflow_request
    )

    failed = orchestrator._transition(
        workflow.workflow_id,
        S.FAILED,
        error_message="Controlled failure"
    )

    mock = AsyncMock(return_value=failed)

    monkeypatch.setattr(
        orchestrator,
        "retry_compensation",
        mock
    )

    response = client.post(
        f"/workflows/{workflow.workflow_id}/compensate"
    )

    assert response.status_code == 200
    assert response.json()["status"] == "FAILED"

    mock.assert_awaited_once_with(
        workflow.workflow_id
    )


# SA-020
def test_openapi_contract(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "202" in paths[
        "/workflows"
    ]["post"]["responses"]

    assert "422" in paths[
        "/workflows"
    ]["post"]["responses"]

    assert "503" in paths[
        "/workflows"
    ]["post"]["responses"]

    assert "404" in paths[
        "/workflows/{workflow_id}"
    ]["get"]["responses"]

    assert "409" in paths[
        "/workflows/{workflow_id}/result"
    ]["get"]["responses"]

    assert "409" in paths[
        "/workflows/{workflow_id}/compensate"
    ]["post"]["responses"]


# SA-021
def test_service_lifecycle(monkeypatch):

    registry = AsyncMock()

    now = datetime.now(UTC)

    registry.register.return_value = ServiceRecord(
        id=1,
        name="Setup",
        url="http://127.0.0.1:8000/",
        version=APP_VERSION,
        created_at=now,
        updated_at=now
    )

    monkeypatch.setattr(
        "services.setup.main.RegistryClient",
        lambda *args, **kwargs: registry
    )

    with TestClient(app) as test_client:

        assert test_client.get(
            "/health"
        ).status_code == 200

        registry.register.assert_awaited_once()

        registered = registry.register.call_args.args[0]

        assert registered.name == "Setup"
        assert registered.version == APP_VERSION

        registry.unregister.assert_not_awaited()

    registry.unregister.assert_awaited_once_with(1)
    registry.close.assert_awaited_once()


# SA-022
def test_registration_failure(monkeypatch):

    import httpx

    registry = AsyncMock()

    registry.register.side_effect = httpx.ConnectError(
        "Registry unavailable"
    )

    monkeypatch.setattr(
        "services.setup.main.RegistryClient",
        lambda *args, **kwargs: registry
    )

    with pytest.raises(httpx.ConnectError):

        with TestClient(app):
            pytest.fail("Service should not start")

    registry.unregister.assert_not_awaited()
    registry.close.assert_awaited_once()


# SA-023
def test_unregister_failure(monkeypatch):

    import httpx

    registry = AsyncMock()

    now = datetime.now(UTC)

    registry.register.return_value = ServiceRecord(
        id=1,
        name="Setup",
        url="http://127.0.0.1:8000/",
        version=APP_VERSION,
        created_at=now,
        updated_at=now
    )

    registry.unregister.side_effect = (
        httpx.ConnectError("Registry unavailable")
    )

    monkeypatch.setattr(
        "services.setup.main.RegistryClient",
        lambda *args, **kwargs: registry
    )

    with TestClient(app) as test_client:
        assert test_client.get("/health").status_code == 200

    registry.unregister.assert_awaited_once_with(1)
    registry.close.assert_awaited_once()


# SA-024
def test_execution_manager_shutdown(workflow_request):

    async def operation():

        orchestrator = WorkflowOrchestrator()

        entered = asyncio.Event()
        release = asyncio.Event()
        completed = asyncio.Event()

        async def execute(workflow_id):

            entered.set()

            await release.wait()

            completed.set()

        orchestrator.execute_workflow = execute

        manager = WorkflowExecutionManager(
            orchestrator
        )

        accepted = await manager.submit(
            workflow_request
        )

        await asyncio.wait_for(
            entered.wait(),
            timeout=5
        )

        shutdown = asyncio.create_task(
            manager.shutdown()
        )

        try:

            # Yield control without simulating computation.
            await asyncio.sleep(0)

            assert not shutdown.done()

            assert accepted.workflow_id in manager._tasks

        finally:
            release.set()

            await asyncio.wait_for(
                shutdown,
                timeout=5
            )

        assert completed.is_set()
        assert manager._tasks == {}

    asyncio.run(operation())


# SA-025
def test_submission_after_shutdown(workflow_request):

    from fastapi import HTTPException

    async def operation():

        manager = WorkflowExecutionManager(
            WorkflowOrchestrator()
        )

        await manager.shutdown()

        with pytest.raises(HTTPException) as error:

            await manager.submit(
                workflow_request
            )

        assert error.value.status_code == 503

    asyncio.run(operation())


# SA-026
def test_compensation_after_shutdown():

    from fastapi import HTTPException

    async def operation():

        manager = WorkflowExecutionManager(
            WorkflowOrchestrator()
        )

        await manager.shutdown()

        with pytest.raises(HTTPException) as error:
            await manager.compensate(uuid4())

        assert error.value.status_code == 503

    asyncio.run(operation())


# SA-027
def test_concurrent_workflow_submissions(workflow_request):

    async def operation():

        orchestrator = WorkflowOrchestrator()

        manager = WorkflowExecutionManager(
            orchestrator
        )

        executed = set()

        async def execute(workflow_id):
            executed.add(workflow_id)

        orchestrator.execute_workflow = execute

        accepted = await asyncio.gather(
            *[
                manager.submit(workflow_request)
                for _ in range(16)
            ]
        )

        await manager.shutdown()

        ids = {
            item.workflow_id
            for item in accepted
        }

        assert len(ids) == 16
        assert executed == ids
        assert manager._tasks == {}

        assert len(
            orchestrator.list_workflows()
        ) == 16

    asyncio.run(operation())


# SA-028
def test_failed_background_task_cleanup(workflow_request):

    async def operation():

        orchestrator = WorkflowOrchestrator()

        async def execute(workflow_id):
            raise RuntimeError("Controlled task error")

        orchestrator.execute_workflow = execute

        manager = WorkflowExecutionManager(
            orchestrator
        )

        await manager.submit(workflow_request)

        await asyncio.wait_for(
            manager.shutdown(),
            timeout=5
        )

        assert manager._tasks == {}

    asyncio.run(operation())
