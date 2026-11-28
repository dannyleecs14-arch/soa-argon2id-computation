import asyncio
import json

from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest

from pydantic import ValidationError

from common.config import VECTOR_PROC_URL
from common.models import HealthResponse

from common.vector_proc_client import (
    VectorProcClient,
    VectorProcResponseError
)

from engines.models import (
    Argon2Config,
    HashInput,
    BatchRequest
)

from engines.executor import BatchExecutor

from services.vector_proc.models import (
    JobCreateRequest,
    JobInitializeRequest,
    JobInfo,
    JobStatus,
    JobResult,
    ExecutionAccepted
)

from services.vector_proc.state_machine import (
    JobStateMachine
)


TEST_URL = "http://vector-proc.test"


@pytest.fixture
def mock_client():

    @asynccontextmanager
    async def create(handler):

        client = VectorProcClient(
            vector_proc_url=TEST_URL,
            timeout=3.0,
            transport=httpx.MockTransport(handler)
        )

        try:

            yield client

        finally:

            await client.close()

    return create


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
            for i in range(3)
        ]
    )


@pytest.fixture
def create_request(batch):

    return JobCreateRequest(
        workers=1,
        total_records=batch.total_records,
        config=batch.config
    )


@pytest.fixture
def job(create_request):

    return JobInfo.from_request(
        create_request
    )


@pytest.fixture
def allocated(job):

    return JobStateMachine.transition(
        job,
        JobStatus.ALLOCATED,
        allocation_id=uuid4()
    )


@pytest.fixture
def initialized(allocated):

    return JobStateMachine.transition(
        allocated,
        JobStatus.INITIALIZED
    )


@pytest.fixture
def completed(initialized):

    running = JobStateMachine.transition(
        initialized,
        JobStatus.RUNNING
    )

    return JobStateMachine.transition(
        running,
        JobStatus.COMPLETED
    )


@pytest.fixture
def job_result(completed, batch):

    result = BatchExecutor().execute(
        batch,
        workers=1
    )

    return JobResult(
        job_id=completed.job_id,
        result=result,
        completed_at=completed.finished_at
    )


def json_response(model, status=200):

    return httpx.Response(
        status,
        json=model.model_dump(mode="json")
    )


# VPC-001
def test_default_configuration():

    async def execute():

        client = VectorProcClient()

        try:

            assert (
                str(client._client.base_url).rstrip("/")
                == VECTOR_PROC_URL.rstrip("/")
            )

            assert client._client.timeout.connect == 5.0
            assert client._client.timeout.read == 5.0
            assert not client._client.is_closed

        finally:

            await client.close()

        assert client._client.is_closed

    asyncio.run(execute())


# VPC-002
def test_health_check(mock_client):

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/health"

        return httpx.Response(
            200,
            json={
                "service": "VectorProc",
                "status": "UP"
            }
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.health_check()

            assert isinstance(result, HealthResponse)
            assert result.service == "VectorProc"
            assert result.status == "UP"

    asyncio.run(execute())


# VPC-003
def test_create_job(
    mock_client,
    create_request,
    job
):

    def handler(request):

        assert request.method == "POST"
        assert request.url.path == "/jobs"

        assert json.loads(request.content) == (
            create_request.model_dump(mode="json")
        )

        return json_response(
            job,
            status=201
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.create_job(
                create_request
            )

            assert result == job
            assert result.status == JobStatus.CREATED

    asyncio.run(execute())


# VPC-004
@pytest.mark.parametrize(
    "status",
    [None, *list(JobStatus)]
)
def test_list_jobs(mock_client, job, status):

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/jobs"

        expected = (
            {}
            if status is None
            else {"status": status.value}
        )

        assert dict(request.url.params) == expected

        return httpx.Response(
            200,
            json=[job.model_dump(mode="json")]
        )

    async def execute():

        async with mock_client(handler) as client:

            results = await client.list_jobs(
                status
            )

            assert results == [job]

    asyncio.run(execute())


# VPC-005
def test_empty_job_list(mock_client):

    async def execute():

        async with mock_client(
            lambda request: httpx.Response(
                200,
                json=[]
            )
        ) as client:

            assert await client.list_jobs() == []

    asyncio.run(execute())


# VPC-006
def test_get_job(mock_client, job):

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == f"/jobs/{job.job_id}"

        return json_response(job)

    async def execute():

        async with mock_client(handler) as client:

            assert await client.get_job(
                job.job_id
            ) == job

    asyncio.run(execute())


# VPC-007
def test_allocate(mock_client, allocated):

    def handler(request):

        assert request.method == "POST"

        assert request.url.path == (
            f"/jobs/{allocated.job_id}/allocate"
        )

        return json_response(allocated)

    async def execute():

        async with mock_client(handler) as client:

            result = await client.allocate(
                allocated.job_id
            )

            assert result == allocated
            assert result.resources_allocated

    asyncio.run(execute())


# VPC-008
def test_initialize(
    mock_client,
    initialized,
    batch
):

    initialization = JobInitializeRequest(
        batch=batch
    )

    def handler(request):

        assert request.method == "POST"

        assert request.url.path == (
            f"/jobs/{initialized.job_id}/initialize"
        )

        assert json.loads(request.content) == (
            initialization.model_dump(mode="json")
        )

        return json_response(initialized)

    async def execute():

        async with mock_client(handler) as client:

            result = await client.initialize(
                initialized.job_id,
                initialization
            )

            assert result == initialized

    asyncio.run(execute())


# VPC-009
def test_execute(mock_client, initialized):

    job_id = initialized.job_id

    accepted = ExecutionAccepted(
        job_id=job_id,
        status_url=f"/jobs/{job_id}",
        result_url=f"/jobs/{job_id}/result"
    )

    calls = []

    def handler(request):

        calls.append(request)

        assert request.method == "POST"

        assert request.url.path == (
            f"/jobs/{job_id}/execute"
        )

        return json_response(
            accepted,
            status=202
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.execute(job_id)

            assert result == accepted
            assert result.accepted

    asyncio.run(execute())

    assert len(calls) == 1


# VPC-010
@pytest.mark.parametrize(
    "exclude_computed",
    [True, False]
)
def test_get_result(
    mock_client,
    job_result,
    exclude_computed
):

    payload = job_result.model_dump(
        mode="json",
        exclude_computed_fields=exclude_computed
    )

    def handler(request):

        assert request.method == "GET"

        assert request.url.path == (
            f"/jobs/{job_result.job_id}/result"
        )

        return httpx.Response(
            200,
            json=payload
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.get_result(
                job_result.job_id
            )

            assert result == job_result

            assert (
                result.result.metrics.throughput
                == job_result.result.metrics.throughput
            )

    asyncio.run(execute())


# VPC-011
@pytest.mark.parametrize(
    "field",
    [
        "throughput",
        "average_hash_duration_seconds"
    ]
)
def test_incorrect_computed_metric(
    mock_client,
    job_result,
    field
):

    payload = job_result.model_dump(
        mode="json"
    )

    payload["result"]["metrics"][field] = -1

    async def execute():

        async with mock_client(
            lambda request: httpx.Response(
                200,
                json=payload
            )
        ) as client:

            with pytest.raises(
                VectorProcResponseError
            ):

                await client.get_result(
                    job_result.job_id
                )

    asyncio.run(execute())


# VPC-012
def test_unknown_metric_rejected(
    mock_client,
    job_result
):

    payload = job_result.model_dump(
        mode="json"
    )

    payload["result"]["metrics"]["unknown"] = 123

    async def execute():

        async with mock_client(
            lambda request: httpx.Response(
                200,
                json=payload
            )
        ) as client:

            with pytest.raises(ValidationError):

                await client.get_result(
                    job_result.job_id
                )

    asyncio.run(execute())


# VPC-013
def test_release(mock_client, completed):

    released = JobStateMachine.release_resources(
        completed
    )

    def handler(request):

        assert request.method == "POST"

        assert request.url.path == (
            f"/jobs/{released.job_id}/release"
        )

        return json_response(released)

    async def execute():

        async with mock_client(handler) as client:

            result = await client.release(
                released.job_id
            )

            assert result == released
            assert not result.resources_allocated

    asyncio.run(execute())


# VPC-014
def test_fail(mock_client, job):

    message = "Synthetic test failure"

    failed = JobStateMachine.transition(
        job,
        JobStatus.FAILED,
        error_message=message
    )

    def handler(request):

        assert request.method == "POST"

        assert request.url.path == (
            f"/jobs/{job.job_id}/fail"
        )

        assert json.loads(request.content) == {
            "error_message": message
        }

        return json_response(failed)

    async def execute():

        async with mock_client(handler) as client:

            result = await client.fail(
                job.job_id,
                message
            )

            assert result == failed
            assert result.status == JobStatus.FAILED

    asyncio.run(execute())


# VPC-015
@pytest.mark.parametrize(
    "status",
    [404, 409, 422, 500, 502, 503, 504]
)
def test_http_error(
    mock_client,
    job,
    status
):

    calls = []

    def handler(request):

        calls.append(request)

        return httpx.Response(
            status,
            json={"detail": "Synthetic failure"}
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(
                httpx.HTTPStatusError
            ) as error:

                await client.allocate(job.job_id)

            assert (
                error.value.response.status_code
                == status
            )

    asyncio.run(execute())

    assert len(calls) == 1


# VPC-016
@pytest.mark.parametrize(
    "error_type",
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
    job,
    error_type
):

    calls = []

    def handler(request):

        calls.append(request)

        raise error_type(
            "Simulated network error",
            request=request
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(error_type):

                await client.allocate(job.job_id)

    asyncio.run(execute())

    assert len(calls) == 1


# VPC-017
def test_unexpected_success_status(
    mock_client,
    create_request,
    job
):

    async def execute():

        async with mock_client(
            lambda request: json_response(
                job,
                status=200
            )
        ) as client:

            with pytest.raises(
                VectorProcResponseError
            ):

                await client.create_job(
                    create_request
                )

    asyncio.run(execute())


# VPC-018
def test_wrong_job_identity(mock_client, job):

    async def execute():

        async with mock_client(
            lambda request: json_response(job)
        ) as client:

            with pytest.raises(
                VectorProcResponseError
            ):

                await client.get_job(uuid4())

    asyncio.run(execute())


# VPC-019
def test_invalid_json(mock_client, job):

    async def execute():

        async with mock_client(
            lambda request: httpx.Response(
                200,
                content=b"invalid-json"
            )
        ) as client:

            with pytest.raises(json.JSONDecodeError):

                await client.get_job(job.job_id)

    asyncio.run(execute())


# VPC-020
def test_invalid_response_model(mock_client, job):

    async def execute():

        async with mock_client(
            lambda request: httpx.Response(
                200,
                json={"unexpected": "data"}
            )
        ) as client:

            with pytest.raises(ValidationError):

                await client.get_job(job.job_id)

    asyncio.run(execute())


# VPC-021
def test_invalid_job_list(mock_client):

    async def execute():

        async with mock_client(
            lambda request: httpx.Response(
                200,
                json={}
            )
        ) as client:

            with pytest.raises(ValidationError):

                await client.list_jobs()

    asyncio.run(execute())


# VPC-022
def test_execution_not_accepted(mock_client, job):

    payload = ExecutionAccepted(
        job_id=job.job_id,
        accepted=False,
        status_url=f"/jobs/{job.job_id}",
        result_url=f"/jobs/{job.job_id}/result"
    )

    async def execute():

        async with mock_client(
            lambda request: json_response(
                payload,
                status=202
            )
        ) as client:

            with pytest.raises(
                VectorProcResponseError
            ):

                await client.execute(job.job_id)

    asyncio.run(execute())


# VPC-023
@pytest.mark.parametrize(
    "field",
    ["status_url", "result_url"]
)
def test_invalid_execution_urls(
    mock_client,
    job,
    field
):

    payload = ExecutionAccepted(
        job_id=job.job_id,
        status_url=f"/jobs/{job.job_id}",
        result_url=f"/jobs/{job.job_id}/result"
    ).model_dump(mode="json")

    payload[field] = "http://unexpected.test/"

    async def execute():

        async with mock_client(
            lambda request: httpx.Response(
                202,
                json=payload
            )
        ) as client:

            with pytest.raises(
                VectorProcResponseError
            ):

                await client.execute(job.job_id)

    asyncio.run(execute())


# VPC-024
@pytest.mark.parametrize(
    "message",
    ["", "   ", "x" * 2049]
)
def test_invalid_failure_message(
    mock_client,
    job,
    message
):

    def handler(request):

        pytest.fail("Unexpected HTTP request")

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(ValueError):

                await client.fail(
                    job.job_id,
                    message
                )

    asyncio.run(execute())


# VPC-025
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


# VPC-026
def test_connection_reuse(mock_client):

    calls = []

    def handler(request):

        calls.append(request.url.path)

        return httpx.Response(
            200,
            json={
                "service": "VectorProc",
                "status": "UP"
            }
        )

    async def execute():

        async with mock_client(handler) as client:

            original = client._client

            for _ in range(3):

                await client.health_check()

                assert client._client is original

    asyncio.run(execute())

    assert calls == ["/health"] * 3


# VPC-027
def test_cleanup_after_network_failure(mock_client):

    def handler(request):

        raise httpx.ConnectError(
            "Simulated connection failure",
            request=request
        )

    async def execute():

        with pytest.raises(httpx.ConnectError):

            async with mock_client(handler) as client:

                await client.health_check()

        assert client._client.is_closed

    asyncio.run(execute())


# VPC-028
def test_shared_api_contract():

    from services.vector_proc import main
    from services.vector_proc import models

    assert (
        main.ExecutionAccepted
        is models.ExecutionAccepted
    )

    assert (
        main.JobFailRequest
        is models.JobFailRequest
    )
