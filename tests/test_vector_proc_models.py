from datetime import datetime, UTC, timedelta
from uuid import uuid4

import pytest

from pydantic import ValidationError

from engines.models import (
    Argon2Config,
    HashInput,
    BatchRequest,
    MAX_BATCH_SIZE
)

from services.vector_proc.models import (
    JobCreateRequest,
    JobInitializeRequest,
    JobInfo,
    JobStatus
)

from services.vector_proc.state_machine import JobStateMachine


MIB = 1024**2


# Common Job Factory
@pytest.fixture
def job():

    return JobInfo.from_request(
        JobCreateRequest(
            workers=2,
            total_records=10
        )
    )


# VPM-001
def test_default_create_request():

    request = JobCreateRequest(
        total_records=10
    )

    assert request.workers == 1
    assert request.total_records == 10
    assert request.config == Argon2Config()


# VPM-002
@pytest.mark.parametrize(
    "workers, parallelism, memory_mib",
    [
        (1, 1, 8),
        (2, 1, 64),
        (2, 2, 128),
        (4, 2, 256),
        (8, 4, 256)
    ]
)
def test_resource_requirements(
    workers,
    parallelism,
    memory_mib
):

    request = JobCreateRequest(
        workers=workers,
        total_records=100,
        config=Argon2Config(
            parallelism=parallelism,
            memory_cost=memory_mib * 1024
        )
    )

    assert request.required_cpu_threads == (
        workers * parallelism
    )

    assert request.required_memory_bytes == (
        workers * memory_mib * MIB
    )


# VPM-003
@pytest.mark.parametrize(
    "changes",
    [
        {"workers": 0},
        {"workers": -1},
        {"workers": 1.5},
        {"workers": True},
        {"workers": "1"},
        {"workers": 11},
        {"total_records": 0},
        {"total_records": -1},
        {"total_records": 1.5},
        {"total_records": True},
        {"total_records": "10"},
        {"total_records": MAX_BATCH_SIZE + 1}
    ]
)
def test_invalid_create_request(changes):

    data = {
        "workers": 1,
        "total_records": 10
    }

    data.update(changes)

    with pytest.raises(ValidationError):

        JobCreateRequest.model_validate(data)


# VPM-004
def test_extra_field_forbidden():

    with pytest.raises(ValidationError):

        JobCreateRequest.model_validate({
            "total_records": 10,
            "unknown": True
        })


# VPM-005
def test_create_job_information(job):

    assert job.status == JobStatus.CREATED
    assert job.workers == 2
    assert job.total_records == 10

    assert job.created_at == job.updated_at

    assert job.started_at is None
    assert job.finished_at is None
    assert job.allocation_id is None
    assert job.error_message is None

    assert job.resources_allocated is False


# VPM-006
def test_configuration_snapshot():

    request = JobCreateRequest(
        total_records=10
    )

    job = JobInfo.from_request(request)

    original = job.config.time_cost

    request.config.time_cost = 1

    assert job.config.time_cost == original


# VPM-007
def test_job_json_roundtrip(job):

    restored = JobInfo.model_validate_json(
        job.model_dump_json()
    )

    assert restored == job


# VPM-008
def test_create_request_json_roundtrip():

    request = JobCreateRequest(
        workers=2,
        total_records=100
    )

    restored = JobCreateRequest.model_validate_json(
        request.model_dump_json()
    )

    assert restored == request


# VPM-009
@pytest.mark.parametrize(
    "status",
    [
        JobStatus.ALLOCATED,
        JobStatus.INITIALIZED,
        JobStatus.RUNNING,
        JobStatus.COMPLETED,
        JobStatus.FAILED
    ]
)
def test_invalid_lifecycle_status(job, status):

    data = job.model_dump()

    data["status"] = status

    with pytest.raises(ValidationError):

        JobInfo.model_validate(data)


# VPM-010
@pytest.mark.parametrize(
    "changes",
    [
        {"resources_allocated": True},
        {"allocation_id": uuid4()},
        {"error_message": "Unexpected failure"}
    ]
)
def test_invalid_created_state(job, changes):

    data = job.model_dump()

    data.update(changes)

    with pytest.raises(ValidationError):

        JobInfo.model_validate(data)


# VPM-011
@pytest.mark.parametrize(
    "field",
    [
        "created_at",
        "updated_at",
        "started_at",
        "finished_at"
    ]
)
def test_timezone_required(job, field):

    data = job.model_dump()

    data[field] = datetime.now().replace(
        tzinfo=None
    )

    with pytest.raises(ValidationError):

        JobInfo.model_validate(data)


# VPM-012
def test_invalid_update_time(job):

    data = job.model_dump()

    data["updated_at"] = (
        job.created_at - timedelta(seconds=1)
    )

    with pytest.raises(ValidationError):

        JobInfo.model_validate(data)


# VPM-013
def test_initialize_request():

    batch = BatchRequest(
        records=[
            HashInput(
                record_id="record-1",
                password="synthetic-password"
            )
        ]
    )

    request = JobInitializeRequest(
        batch=batch
    )

    assert request.batch.total_records == 1

    restored = JobInitializeRequest.model_validate_json(
        request.model_dump_json()
    )

    assert restored == request


# VPM-014
def test_allocated_job_roundtrip(job):

    allocation_id = uuid4()

    allocated = JobStateMachine.transition(
        job,
        JobStatus.ALLOCATED,
        allocation_id=allocation_id
    )

    restored = JobInfo.model_validate_json(
        allocated.model_dump_json()
    )

    assert restored == allocated
    assert restored.allocation_id == allocation_id
    assert restored.resources_allocated is True
