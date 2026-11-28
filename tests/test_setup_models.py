from datetime import datetime, UTC, timedelta
from uuid import uuid4

import pytest

from pydantic import ValidationError

from engines.models import (
    Argon2Config,
    BatchRequest,
    HashInput,
    HashResult,
    BatchMetrics,
    BatchResult
)

from services.vector_proc.models import JobResult

from services.setup.models import (
    WorkflowRequest,
    WorkflowStatus,
    WorkflowInfo,
    WorkflowServices,
    WorkflowEvent,
    WorkflowAccepted,
    WorkflowResult,
    CompensationStatus
)

from services.setup.exceptions import (
    SetupError,
    WorkflowError,
    WorkflowNotFoundError,
    InvalidWorkflowStateError,
    InvalidWorkflowTransitionError,
    ServiceDiscoveryError,
    WorkflowResourceError,
    WorkflowExecutionError,
    WorkflowTimeoutError,
    WorkflowIntegrityError,
    WorkflowCompensationError
)


MIB = 1024**2


@pytest.fixture
def batch():

    return BatchRequest(
        config=Argon2Config(
            memory_cost=8 * 1024,
            time_cost=1,
            parallelism=2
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
def submission(batch):

    return WorkflowRequest(
        batch=batch,
        workers=2
    )


@pytest.fixture
def workflow(submission):

    return WorkflowInfo.from_request(
        submission
    )


@pytest.fixture
def services():

    return WorkflowServices(
        registry_url="http://127.0.0.1:8001",
        vector_proc_url="http://127.0.0.1:8002",
        resource_manager_url="http://127.0.0.1:8003"
    )


@pytest.fixture
def completed(workflow, services):

    now = datetime.now(UTC)

    data = workflow.model_dump()

    data.update({
        "status": WorkflowStatus.COMPLETED,
        "job_id": uuid4(),
        "services": services,
        "started_at": workflow.created_at,
        "finished_at": now,
        "updated_at": now,
        "events": []
    })

    return WorkflowInfo.model_validate(data)


@pytest.fixture
def result(completed):

    batch_result = BatchResult(
        config=completed.config,
        results=[
            HashResult(
                record_id=f"record-{i}",
                encoded_hash="$argon2id$synthetic-test-value",
                duration_seconds=0.1
            )
            for i in range(completed.total_records)
        ],
        metrics=BatchMetrics(
            workers=completed.workers,
            total_records=completed.total_records,
            duration_seconds=0.2,
            total_hash_duration_seconds=0.3
        )
    )

    return WorkflowResult(
        workflow=completed,
        job_result=JobResult(
            job_id=completed.job_id,
            result=batch_result,
            completed_at=completed.finished_at
        ),
        duration_seconds=0.2,
        resources_released=True
    )


# SET-001
def test_default_request(batch):

    request = WorkflowRequest(batch=batch)

    assert request.workers == 1
    assert request.timeout_seconds == 7200
    assert request.poll_interval_seconds == 1
    assert request.total_records == 3


# SET-002
def test_resource_requirements(submission):

    assert submission.required_cpu_threads == 4
    assert submission.required_memory_bytes == 16 * MIB


# SET-003
@pytest.mark.parametrize("workers", [1, 2, 3])
def test_valid_workers(batch, workers):

    request = WorkflowRequest(
        batch=batch,
        workers=workers
    )

    assert request.workers == workers


# SET-004
@pytest.mark.parametrize(
    "workers",
    [0, -1, 4, 1.5, True, "2"]
)
def test_invalid_workers(batch, workers):

    with pytest.raises(ValidationError):

        WorkflowRequest(
            batch=batch,
            workers=workers
        )


# SET-005
@pytest.mark.parametrize(
    "timeout",
    [0, -1, 86401, float("inf"), float("nan"), True]
)
def test_invalid_timeout(batch, timeout):

    with pytest.raises(ValidationError):

        WorkflowRequest(
            batch=batch,
            timeout_seconds=timeout
        )


# SET-006
@pytest.mark.parametrize(
    "interval",
    [0, -1, 0.01, 31, float("inf"), float("nan")]
)
def test_invalid_poll_interval(batch, interval):

    with pytest.raises(ValidationError):

        WorkflowRequest(
            batch=batch,
            poll_interval_seconds=interval
        )


# SET-007
def test_poll_interval_exceeds_timeout(batch):

    with pytest.raises(ValidationError):

        WorkflowRequest(
            batch=batch,
            timeout_seconds=1,
            poll_interval_seconds=2
        )


# SET-008
def test_request_json_roundtrip(submission):

    restored = WorkflowRequest.model_validate_json(
        submission.model_dump_json()
    )

    assert restored == submission


# SET-009
def test_unknown_request_field(batch):

    with pytest.raises(ValidationError):

        WorkflowRequest(
            batch=batch,
            unexpected=True
        )


# SET-010
def test_job_request_conversion(submission):

    request = submission.to_job_request()

    assert request.workers == submission.workers

    assert (
        request.total_records
        == submission.total_records
    )

    assert request.config == submission.batch.config

    assert (
        request.required_cpu_threads
        == submission.required_cpu_threads
    )

    assert (
        request.required_memory_bytes
        == submission.required_memory_bytes
    )

    assert request.config is not submission.batch.config


# SET-011
def test_workflow_creation(workflow, submission):

    assert workflow.status == WorkflowStatus.CREATED
    assert workflow.job_id is None
    assert workflow.services is None
    assert workflow.started_at is None
    assert workflow.finished_at is None
    assert not workflow.is_terminal

    assert workflow.workers == submission.workers
    assert workflow.total_records == submission.total_records

    assert len(workflow.events) == 1

    assert (
        workflow.events[0].status
        == WorkflowStatus.CREATED
    )


# SET-012
def test_unique_workflow_ids(submission):

    first = WorkflowInfo.from_request(submission)
    second = WorkflowInfo.from_request(submission)

    assert first.workflow_id != second.workflow_id


# SET-013
def test_workflow_snapshot(submission, workflow):

    assert workflow.config == submission.batch.config
    assert workflow.config is not submission.batch.config


# SET-014
def test_workflow_contains_no_input_passwords(workflow):

    serialized = workflow.model_dump_json()

    assert "synthetic-password-" not in serialized
    assert '"password"' not in serialized


# SET-015
def test_workflow_json_roundtrip(workflow):

    restored = WorkflowInfo.model_validate_json(
        workflow.model_dump_json()
    )

    assert restored == workflow


# SET-016
def test_workflow_resource_requirements(workflow):

    assert workflow.required_cpu_threads == 4
    assert workflow.required_memory_bytes == 16 * MIB


# SET-017
def test_service_urls(services):

    assert services.registry_url.port == 8001
    assert services.vector_proc_url.port == 8002
    assert services.resource_manager_url.port == 8003


# SET-018
@pytest.mark.parametrize(
    "url",
    ["invalid", "ftp://example.com", ""]
)
def test_invalid_service_url(url):

    with pytest.raises(ValidationError):

        WorkflowServices(
            registry_url=url,
            vector_proc_url="http://localhost:8002",
            resource_manager_url="http://localhost:8003"
        )


# SET-019
@pytest.mark.parametrize(
    "message",
    ["", "   ", "x" * 2049]
)
def test_invalid_event_message(message):

    with pytest.raises(ValidationError):

        WorkflowEvent(
            status=WorkflowStatus.CREATED,
            message=message
        )


# SET-020
@pytest.mark.parametrize(
    "changes",
    [
        {"workers": 0},
        {"workers": 4},
        {"total_records": 0},
        {"job_id": uuid4()},
        {"error_message": "Unexpected error"},
        {"compensation_status": CompensationStatus.FAILED}
    ]
)
def test_invalid_created_workflow(workflow, changes):

    data = workflow.model_dump()
    data.update(changes)

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-021
def test_invalid_update_time(workflow):

    data = workflow.model_dump()

    data["updated_at"] = (
        workflow.created_at - timedelta(seconds=1)
    )

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-022
def test_naive_timestamp_rejected(workflow):

    data = workflow.model_dump()

    data["created_at"] = datetime.now().replace(
        tzinfo=None
    )

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-023
def test_active_workflow_requires_start_time(workflow):

    data = workflow.model_dump()

    data["status"] = WorkflowStatus.DISCOVERING
    data["events"] = []

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-024
def test_active_workflow_requires_services(workflow):

    data = workflow.model_dump()

    data.update({
        "status": WorkflowStatus.CHECKING_RESOURCES,
        "started_at": workflow.created_at,
        "events": []
    })

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-025
def test_active_workflow_requires_job_id(
    workflow,
    services
):

    data = workflow.model_dump()

    data.update({
        "status": WorkflowStatus.MONITORING,
        "started_at": workflow.created_at,
        "services": services,
        "events": []
    })

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-026
def test_invalid_event_status(workflow):

    data = workflow.model_dump()

    data["events"][-1]["status"] = (
        WorkflowStatus.MONITORING
    )

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-027
def test_invalid_event_timestamp(workflow):

    data = workflow.model_dump()

    data["events"][0]["timestamp"] = (
        workflow.updated_at + timedelta(seconds=1)
    )

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-028
@pytest.mark.parametrize(
    "compensation",
    list(CompensationStatus)
)
def test_failed_workflow(workflow, compensation):

    data = workflow.model_dump()

    data.update({
        "status": WorkflowStatus.FAILED,
        "finished_at": workflow.updated_at,
        "error_message": "Synthetic failure",
        "compensation_status": compensation,
        "events": []
    })

    failed = WorkflowInfo.model_validate(data)

    assert failed.is_terminal
    assert failed.status == WorkflowStatus.FAILED
    assert failed.compensation_status == compensation


# SET-029
def test_failed_workflow_requires_error(workflow):

    data = workflow.model_dump()

    data.update({
        "status": WorkflowStatus.FAILED,
        "finished_at": workflow.updated_at,
        "events": []
    })

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-030
def test_completed_workflow(completed):

    assert completed.is_terminal
    assert completed.job_id is not None
    assert completed.finished_at is not None
    assert completed.services is not None


# SET-031
def test_completed_requires_finish_time(completed):

    data = completed.model_dump()
    data["finished_at"] = None

    with pytest.raises(ValidationError):

        WorkflowInfo.model_validate(data)


# SET-032
def test_workflow_acceptance():

    workflow_id = uuid4()

    accepted = WorkflowAccepted(
        workflow_id=workflow_id,
        status_url=f"/workflows/{workflow_id}",
        result_url=f"/workflows/{workflow_id}/result"
    )

    assert accepted.accepted


# SET-033
@pytest.mark.parametrize(
    "field",
    ["status_url", "result_url"]
)
def test_invalid_acceptance_url(field):

    workflow_id = uuid4()

    data = {
        "workflow_id": workflow_id,
        "status_url": f"/workflows/{workflow_id}",
        "result_url": f"/workflows/{workflow_id}/result"
    }

    data[field] = "/invalid"

    with pytest.raises(ValidationError):

        WorkflowAccepted(**data)


# SET-034
def test_valid_workflow_result(result):

    assert result.resources_released
    assert result.workflow.is_terminal

    assert (
        result.workflow.job_id
        == result.job_result.job_id
    )


# SET-035
def test_result_json_roundtrip(result):

    restored = WorkflowResult.model_validate_json(
        result.model_dump_json(
            exclude_computed_fields=True
        )
    )

    assert restored == result


# SET-036
def test_result_contains_no_plaintext(result):

    serialized = result.model_dump_json()

    assert "synthetic-password-" not in serialized
    assert '"password"' not in serialized


# SET-037
def test_result_job_mismatch(result):

    data = result.model_dump(
        exclude_computed_fields=True
    )

    data["job_result"]["job_id"] = uuid4()

    with pytest.raises(ValidationError):

        WorkflowResult.model_validate(data)


# SET-038
def test_result_requires_released_resources(result):

    data = result.model_dump(
        exclude_computed_fields=True
    )

    data["resources_released"] = False

    with pytest.raises(ValidationError):

        WorkflowResult.model_validate(data)


# SET-039
def test_result_configuration_mismatch(result):

    data = result.model_dump(
        exclude_computed_fields=True
    )

    data["job_result"]["result"]["config"]["time_cost"] = 2

    with pytest.raises(ValidationError):

        WorkflowResult.model_validate(data)


# SET-040
def test_result_worker_mismatch(result):

    data = result.model_dump(
        exclude_computed_fields=True
    )

    data["job_result"]["result"]["metrics"]["workers"] = 1

    with pytest.raises(ValidationError):

        WorkflowResult.model_validate(data)


# SET-041
@pytest.mark.parametrize(
    "duration",
    [-1, float("inf"), float("nan")]
)
def test_invalid_workflow_duration(result, duration):

    data = result.model_dump(
        exclude_computed_fields=True
    )

    data["duration_seconds"] = duration

    with pytest.raises(ValidationError):

        WorkflowResult.model_validate(data)


# SET-042
@pytest.mark.parametrize(
    "exception",
    [
        WorkflowNotFoundError,
        InvalidWorkflowStateError,
        InvalidWorkflowTransitionError,
        ServiceDiscoveryError,
        WorkflowResourceError,
        WorkflowExecutionError,
        WorkflowTimeoutError,
        WorkflowIntegrityError,
        WorkflowCompensationError
    ]
)
def test_exception_hierarchy(exception):

    assert issubclass(exception, WorkflowError)
    assert issubclass(exception, SetupError)
