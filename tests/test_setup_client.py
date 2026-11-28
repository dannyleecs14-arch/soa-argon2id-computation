import asyncio
import json

from uuid import uuid4

import httpx
import pytest

from pydantic import ValidationError

from common.config import SETUP_URL
from common.setup_client import (
    SetupClient,
    SetupResponseError
)

from engines.models import (
    Argon2Config,
    BatchRequest,
    HashInput
)

from engines.executor import BatchExecutor

from services.vector_proc.models import JobResult

from services.setup.models import (
    WorkflowRequest,
    WorkflowInfo,
    WorkflowStatus,
    WorkflowServices,
    WorkflowAccepted,
    WorkflowResult,
    CompensationStatus
)

from services.setup.state_machine import (
    WorkflowStateMachine
)


S = WorkflowStatus
C = CompensationStatus

TEST_URL = "http://setup.test"


# Execute an operation using an isolated HTTP transport
def run_client(handler, operation):

    async def execute():

        async with SetupClient(
            setup_url=TEST_URL,
            transport=httpx.MockTransport(handler)
        ) as client:

            return await operation(client)

    return asyncio.run(execute())


@pytest.fixture
def workflow_request():

    return WorkflowRequest(
        workers=1,
        batch=BatchRequest(
            config=Argon2Config(
                memory_cost=8192,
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
        )
    )


@pytest.fixture
def workflow(workflow_request):

    return WorkflowInfo.from_request(
        workflow_request
    )


@pytest.fixture
def accepted(workflow):

    base = f"/workflows/{workflow.workflow_id}"

    return WorkflowAccepted(
        workflow_id=workflow.workflow_id,
        status_url=base,
        result_url=f"{base}/result"
    )


@pytest.fixture
def failed_workflow(workflow):

    return WorkflowStateMachine.transition(
        workflow,
        S.FAILED,
        error_message="Synthetic test failure"
    )


@pytest.fixture
def workflow_result(workflow_request, workflow):

    transition = WorkflowStateMachine.transition

    workflow = transition(
        workflow,
        S.DISCOVERING
    )

    workflow = transition(
        workflow,
        S.CHECKING_RESOURCES,
        services=WorkflowServices(
            registry_url="http://registry.test",
            vector_proc_url="http://vector.test",
            resource_manager_url="http://resource.test"
        )
    )

    workflow = transition(
        workflow,
        S.CREATING_JOB
    )

    workflow = transition(
        workflow,
        S.ALLOCATING,
        job_id=uuid4()
    )

    for status in (
        S.INITIALIZING,
        S.EXECUTING,
        S.MONITORING
    ):

        workflow = transition(
            workflow,
            status
        )

    batch_result = BatchExecutor().execute(
        workflow_request.batch,
        workers=workflow_request.workers
    )

    workflow = transition(
        workflow,
        S.COLLECTING
    )

    result = JobResult(
        job_id=workflow.job_id,
        result=batch_result,
        completed_at=workflow.updated_at
    )

    workflow = transition(
        workflow,
        S.RELEASING
    )

    workflow = transition(
        workflow,
        S.COMPLETED
    )

    return WorkflowResult(
        workflow=workflow,
        job_result=result,
        duration_seconds=(
            workflow.finished_at
            - workflow.started_at
        ).total_seconds(),
        resources_released=True
    )


# SC-001
def test_default_configuration():

    async def execute():

        async with SetupClient() as client:

            assert (
                str(client._client.base_url).rstrip("/")
                == SETUP_URL.rstrip("/")
            )

            assert client._client.timeout.connect == 5.0
            assert client._client.timeout.read == 5.0
            assert not client._client.is_closed

        assert client._client.is_closed

    asyncio.run(execute())


# SC-002
def test_custom_configuration():

    async def execute():

        async with SetupClient(
            setup_url=TEST_URL,
            timeout=3.0
        ) as client:

            assert (
                str(client._client.base_url).rstrip("/")
                == TEST_URL
            )

            assert client._client.timeout.connect == 3.0
            assert client._client.timeout.read == 3.0

    asyncio.run(execute())


# SC-003
def test_health_check():

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/health"

        return httpx.Response(
            200,
            json={
                "service": "Setup",
                "status": "UP"
            }
        )

    result = run_client(
        handler,
        lambda client: client.health_check()
    )

    assert result.service == "Setup"
    assert result.status == "UP"


# SC-004
def test_submit_workflow(workflow_request, accepted):

    def handler(request):

        assert request.method == "POST"
        assert request.url.path == "/workflows"

        assert json.loads(request.content) == (
            workflow_request.model_dump(mode="json")
        )

        return httpx.Response(
            202,
            json=accepted.model_dump(mode="json"),
            headers={
                "Location": accepted.status_url
            }
        )

    result = run_client(
        handler,
        lambda client: client.submit_workflow(
            workflow_request
        )
    )

    assert result == accepted


# SC-005
@pytest.mark.parametrize(
    "status_code",
    [200, 201, 204]
)
def test_invalid_submission_status(
    workflow_request,
    accepted,
    status_code
):

    def handler(request):

        return httpx.Response(
            status_code,
            json=accepted.model_dump(mode="json")
        )

    with pytest.raises(SetupResponseError):

        run_client(
            handler,
            lambda client: client.submit_workflow(
                workflow_request
            )
        )


# SC-006
@pytest.mark.parametrize(
    "location",
    [None, "/incorrect", "https://example.com/"]
)
def test_invalid_location(
    workflow_request,
    accepted,
    location
):

    def handler(request):

        headers = {}

        if location is not None:
            headers["Location"] = location

        return httpx.Response(
            202,
            json=accepted.model_dump(mode="json"),
            headers=headers
        )

    with pytest.raises(SetupResponseError):

        run_client(
            handler,
            lambda client: client.submit_workflow(
                workflow_request
            )
        )


# SC-007
def test_submission_not_accepted(
    workflow_request,
    accepted
):

    payload = accepted.model_dump(mode="json")
    payload["accepted"] = False

    def handler(request):

        return httpx.Response(
            202,
            json=payload,
            headers={
                "Location": accepted.status_url
            }
        )

    with pytest.raises(SetupResponseError):

        run_client(
            handler,
            lambda client: client.submit_workflow(
                workflow_request
            )
        )


# SC-008
@pytest.mark.parametrize(
    "field",
    ["status_url", "result_url"]
)
def test_invalid_acceptance_urls(
    workflow_request,
    accepted,
    field
):

    payload = accepted.model_dump(mode="json")
    payload[field] = "/incorrect"

    def handler(request):

        return httpx.Response(
            202,
            json=payload,
            headers={
                "Location": accepted.status_url
            }
        )

    with pytest.raises(ValidationError):

        run_client(
            handler,
            lambda client: client.submit_workflow(
                workflow_request
            )
        )


# SC-009
@pytest.mark.parametrize("count", [0, 1, 3])
def test_list_workflows(workflow_request, count):

    workflows = [
        WorkflowInfo.from_request(workflow_request)
        for _ in range(count)
    ]

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/workflows"
        assert not request.url.params

        return httpx.Response(
            200,
            json=[
                workflow.model_dump(mode="json")
                for workflow in workflows
            ]
        )

    result = run_client(
        handler,
        lambda client: client.list_workflows()
    )

    assert result == workflows


# SC-010
@pytest.mark.parametrize(
    "status",
    list(WorkflowStatus)
)
def test_status_filter(status):

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/workflows"

        assert dict(request.url.params) == {
            "status": status.value
        }

        return httpx.Response(200, json=[])

    assert run_client(
        handler,
        lambda client: client.list_workflows(status)
    ) == []


# SC-011
def test_incorrect_filtered_status(workflow):

    def handler(request):

        return httpx.Response(
            200,
            json=[
                workflow.model_dump(mode="json")
            ]
        )

    with pytest.raises(SetupResponseError):

        run_client(
            handler,
            lambda client: client.list_workflows(
                S.COMPLETED
            )
        )


# SC-012
def test_duplicate_workflow_ids(workflow):

    payload = workflow.model_dump(mode="json")

    def handler(request):

        return httpx.Response(
            200,
            json=[payload, payload]
        )

    with pytest.raises(SetupResponseError):

        run_client(
            handler,
            lambda client: client.list_workflows()
        )


# SC-013
def test_get_workflow(workflow):

    def handler(request):

        assert request.method == "GET"

        assert request.url.path == (
            f"/workflows/{workflow.workflow_id}"
        )

        return httpx.Response(
            200,
            json=workflow.model_dump(mode="json")
        )

    result = run_client(
        handler,
        lambda client: client.get_workflow(
            workflow.workflow_id
        )
    )

    assert result == workflow


# SC-014
def test_wrong_workflow_identity(workflow):

    def handler(request):

        return httpx.Response(
            200,
            json=workflow.model_dump(mode="json")
        )

    with pytest.raises(SetupResponseError):

        run_client(
            handler,
            lambda client: client.get_workflow(uuid4())
        )


# SC-015
def test_complete_workflow_result(workflow_result):

    workflow_id = workflow_result.workflow.workflow_id

    def handler(request):

        assert request.method == "GET"

        assert request.url.path == (
            f"/workflows/{workflow_id}/result"
        )

        return httpx.Response(
            200,
            json=workflow_result.model_dump(mode="json")
        )

    result = run_client(
        handler,
        lambda client: client.get_result(workflow_id)
    )

    assert result == workflow_result
    assert result.resources_released

    batch = result.job_result.result

    assert batch.algorithm == "argon2id"
    assert len(batch.results) == 3

    assert batch.metrics.throughput > 0


# SC-016
def test_result_without_computed_fields(workflow_result):

    def handler(request):

        return httpx.Response(
            200,
            json=workflow_result.model_dump(
                mode="json",
                exclude_computed_fields=True
            )
        )

    result = run_client(
        handler,
        lambda client: client.get_result(
            workflow_result.workflow.workflow_id
        )
    )

    assert result == workflow_result


# SC-017
@pytest.mark.parametrize(
    "field",
    [
        "throughput",
        "average_hash_duration_seconds"
    ]
)
@pytest.mark.parametrize(
    "value",
    [-1, "invalid", True, None]
)
def test_invalid_computed_metric(
    workflow_result,
    field,
    value
):

    payload = workflow_result.model_dump(mode="json")

    payload["job_result"]["result"]["metrics"][field] = value

    def handler(request):

        return httpx.Response(200, json=payload)

    with pytest.raises(SetupResponseError):

        run_client(
            handler,
            lambda client: client.get_result(
                workflow_result.workflow.workflow_id
            )
        )


# SC-018
def test_unknown_result_metric(workflow_result):

    payload = workflow_result.model_dump(mode="json")

    payload["job_result"]["result"]["metrics"][
        "unexpected_metric"
    ] = 100

    def handler(request):

        return httpx.Response(200, json=payload)

    with pytest.raises(ValidationError):

        run_client(
            handler,
            lambda client: client.get_result(
                workflow_result.workflow.workflow_id
            )
        )


# SC-019
def test_wrong_result_identity(workflow_result):

    def handler(request):

        return httpx.Response(
            200,
            json=workflow_result.model_dump(mode="json")
        )

    with pytest.raises(SetupResponseError):

        run_client(
            handler,
            lambda client: client.get_result(uuid4())
        )


# SC-020
def test_result_resources_not_released(workflow_result):

    payload = workflow_result.model_dump(mode="json")
    payload["resources_released"] = False

    def handler(request):

        return httpx.Response(200, json=payload)

    with pytest.raises(ValidationError):

        run_client(
            handler,
            lambda client: client.get_result(
                workflow_result.workflow.workflow_id
            )
        )


# SC-021
def test_compensation(failed_workflow):

    pending = WorkflowStateMachine.update_compensation(
        failed_workflow,
        C.PENDING
    )

    completed = WorkflowStateMachine.update_compensation(
        pending,
        C.COMPLETED
    )

    workflow_id = completed.workflow_id

    def handler(request):

        assert request.method == "POST"

        assert request.url.path == (
            f"/workflows/{workflow_id}/compensate"
        )

        return httpx.Response(
            200,
            json=completed.model_dump(mode="json")
        )

    result = run_client(
        handler,
        lambda client: client.compensate(workflow_id)
    )

    assert result.status == S.FAILED
    assert result.compensation_status == C.COMPLETED


# SC-022
def test_compensation_wrong_status(workflow):

    def handler(request):

        return httpx.Response(
            200,
            json=workflow.model_dump(mode="json")
        )

    with pytest.raises(SetupResponseError):

        run_client(
            handler,
            lambda client: client.compensate(
                workflow.workflow_id
            )
        )


# SC-023
@pytest.mark.parametrize(
    "status_code",
    [404, 409, 422, 500, 503]
)
def test_http_errors(workflow_request, status_code):

    calls = []

    def handler(request):

        calls.append(request)

        return httpx.Response(
            status_code,
            json={"detail": "Synthetic HTTP error"}
        )

    with pytest.raises(httpx.HTTPStatusError) as error:

        run_client(
            handler,
            lambda client: client.submit_workflow(
                workflow_request
            )
        )

    assert error.value.response.status_code == status_code

    assert len(calls) == 1


# SC-024
@pytest.mark.parametrize(
    "exception",
    [
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        httpx.PoolTimeout
    ]
)
def test_network_errors(workflow_request, exception):

    calls = []

    def handler(request):

        calls.append(request)

        raise exception(
            "Synthetic network failure",
            request=request
        )

    with pytest.raises(exception):

        run_client(
            handler,
            lambda client: client.submit_workflow(
                workflow_request
            )
        )

    assert len(calls) == 1


# SC-025
def test_invalid_json():

    def handler(request):

        return httpx.Response(
            200,
            content=b"invalid-json"
        )

    with pytest.raises(json.JSONDecodeError):

        run_client(
            handler,
            lambda client: client.health_check()
        )


# SC-026
def test_invalid_workflow_model():

    def handler(request):

        return httpx.Response(
            200,
            json={"unexpected": "value"}
        )

    with pytest.raises(ValidationError):

        run_client(
            handler,
            lambda client: client.get_workflow(uuid4())
        )


# SC-027
def test_unknown_workflow_field(workflow):

    payload = workflow.model_dump(mode="json")
    payload["unexpected"] = True

    def handler(request):

        return httpx.Response(200, json=payload)

    with pytest.raises(ValidationError):

        run_client(
            handler,
            lambda client: client.get_workflow(
                workflow.workflow_id
            )
        )


# SC-028
def test_client_cleanup_after_error():

    def handler(request):

        raise httpx.ConnectError(
            "Synthetic failure",
            request=request
        )

    async def execute():

        client = SetupClient(
            setup_url=TEST_URL,
            transport=httpx.MockTransport(handler)
        )

        with pytest.raises(httpx.ConnectError):

            async with client:

                await client.health_check()

        assert client._client.is_closed

    asyncio.run(execute())


# SC-029
def test_explicit_close():

    async def execute():

        client = SetupClient()

        await client.close()

        assert client._client.is_closed

        with pytest.raises(RuntimeError):

            await client.health_check()

    asyncio.run(execute())


# SC-030
def test_client_reuse():

    calls = []

    def handler(request):

        calls.append(request.url.path)

        return httpx.Response(
            200,
            json={
                "service": "Setup",
                "status": "UP"
            }
        )

    async def operation(client):

        original = client._client

        for _ in range(3):

            result = await client.health_check()

            assert result.status == "UP"
            assert client._client is original

    run_client(handler, operation)

    assert calls == ["/health"] * 3
