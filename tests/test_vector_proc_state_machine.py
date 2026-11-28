from itertools import product
from uuid import uuid4

import pytest

from services.vector_proc.models import (
    JobCreateRequest,
    JobInfo,
    JobStatus
)

from services.vector_proc.state_machine import (
    JobStateMachine
)

from services.vector_proc.exceptions import (
    VectorProcError,
    JobError,
    InvalidJobTransitionError,
    InvalidJobStateError,
    JobResourceError,
    RepositoryError,
    RepositoryIntegrityError
)


EXPECTED_TRANSITIONS = {
    JobStatus.CREATED: {
        JobStatus.ALLOCATED,
        JobStatus.FAILED
    },
    JobStatus.ALLOCATED: {
        JobStatus.INITIALIZED,
        JobStatus.FAILED
    },
    JobStatus.INITIALIZED: {
        JobStatus.RUNNING,
        JobStatus.FAILED
    },
    JobStatus.RUNNING: {
        JobStatus.COMPLETED,
        JobStatus.FAILED
    },
    JobStatus.COMPLETED: set(),
    JobStatus.FAILED: set()
}


@pytest.fixture
def job():

    return JobInfo.from_request(
        JobCreateRequest(
            workers=2,
            total_records=10
        )
    )


def advance(job, status):

    if status == JobStatus.CREATED:

        return job

    if status == JobStatus.FAILED:

        return JobStateMachine.transition(
            job,
            JobStatus.FAILED,
            error_message="Test failure"
        )

    job = JobStateMachine.transition(
        job,
        JobStatus.ALLOCATED,
        allocation_id=uuid4()
    )

    if status == JobStatus.ALLOCATED:

        return job

    job = JobStateMachine.transition(
        job,
        JobStatus.INITIALIZED
    )

    if status == JobStatus.INITIALIZED:

        return job

    job = JobStateMachine.transition(
        job,
        JobStatus.RUNNING
    )

    if status == JobStatus.RUNNING:

        return job

    return JobStateMachine.transition(
        job,
        JobStatus.COMPLETED
    )


# VPS-001
@pytest.mark.parametrize(
    "current, target",
    list(product(JobStatus, repeat=2))
)
def test_transition_matrix(
    current,
    target
):

    expected = (
        target in EXPECTED_TRANSITIONS[current]
    )

    assert JobStateMachine.can_transition(
        current,
        target
    ) is expected

    if expected:

        JobStateMachine.validate_transition(
            current,
            target
        )

    else:

        with pytest.raises(
            InvalidJobTransitionError
        ):

            JobStateMachine.validate_transition(
                current,
                target
            )


# VPS-002
@pytest.mark.parametrize(
    "current, target",
    list(product(JobStatus, repeat=2))
)
def test_actual_transition_matrix(
    job,
    current,
    target
):

    source = advance(job, current)

    before = source.model_dump()

    kwargs = {}

    if target == JobStatus.ALLOCATED:

        kwargs["allocation_id"] = uuid4()

    if target == JobStatus.FAILED:

        kwargs["error_message"] = "Test failure"

    if target in EXPECTED_TRANSITIONS[current]:

        result = JobStateMachine.transition(
            source,
            target,
            **kwargs
        )

        assert result.status == target
        assert result.job_id == source.job_id

    else:

        with pytest.raises(
            InvalidJobTransitionError
        ):

            JobStateMachine.transition(
                source,
                target,
                **kwargs
            )

    assert source.model_dump() == before


# VPS-003
@pytest.mark.parametrize(
    "status",
    list(JobStatus)
)
def test_terminal_states(status):

    assert JobStateMachine.is_terminal(status) is (
        status in {
            JobStatus.COMPLETED,
            JobStatus.FAILED
        }
    )


# VPS-004
@pytest.mark.parametrize(
    "allocation_id",
    [None, "", "invalid-uuid", 123, True]
)
def test_invalid_allocation_id(
    job,
    allocation_id
):

    with pytest.raises(JobResourceError):

        JobStateMachine.transition(
            job,
            JobStatus.ALLOCATED,
            allocation_id=allocation_id
        )


# VPS-005
def test_successful_lifecycle(job):

    allocation_id = uuid4()

    original = job.model_dump()

    allocated = JobStateMachine.transition(
        job,
        JobStatus.ALLOCATED,
        allocation_id=allocation_id
    )

    initialized = JobStateMachine.transition(
        allocated,
        JobStatus.INITIALIZED
    )

    running = JobStateMachine.transition(
        initialized,
        JobStatus.RUNNING
    )

    completed = JobStateMachine.transition(
        running,
        JobStatus.COMPLETED
    )

    released = JobStateMachine.release_resources(
        completed
    )

    assert job.model_dump() == original

    assert allocated.resources_allocated
    assert initialized.resources_allocated
    assert running.resources_allocated
    assert completed.resources_allocated

    assert not released.resources_allocated

    for state in (
        allocated,
        initialized,
        running,
        completed,
        released
    ):

        assert state.allocation_id == allocation_id
        assert state.job_id == job.job_id

    assert running.started_at is not None

    assert completed.finished_at >= running.started_at

    assert released.status == JobStatus.COMPLETED

    assert released.finished_at == completed.finished_at


# VPS-006
@pytest.mark.parametrize(
    "status",
    [
        JobStatus.CREATED,
        JobStatus.ALLOCATED,
        JobStatus.INITIALIZED,
        JobStatus.RUNNING
    ]
)
def test_failure_from_active_state(
    job,
    status
):

    current = advance(job, status)

    failed = JobStateMachine.transition(
        current,
        JobStatus.FAILED,
        error_message="  Computation failed  "
    )

    assert failed.status == JobStatus.FAILED
    assert failed.error_message == "Computation failed"
    assert failed.finished_at is not None

    assert (
        failed.resources_allocated
        == current.resources_allocated
    )

    released = JobStateMachine.release_resources(
        failed
    )

    assert not released.resources_allocated

    assert (
        released.allocation_id
        == current.allocation_id
    )


# VPS-007
@pytest.mark.parametrize(
    "message",
    [None, "", " ", 123, "x" * 2049]
)
def test_invalid_failure_message(
    job,
    message
):

    with pytest.raises(InvalidJobStateError):

        JobStateMachine.transition(
            job,
            JobStatus.FAILED,
            error_message=message
        )


# VPS-008
@pytest.mark.parametrize(
    "status",
    [
        JobStatus.CREATED,
        JobStatus.ALLOCATED,
        JobStatus.INITIALIZED,
        JobStatus.RUNNING
    ]
)
def test_cannot_release_active_job(
    job,
    status
):

    current = advance(job, status)

    with pytest.raises(InvalidJobStateError):

        JobStateMachine.release_resources(
            current
        )


# VPS-009
def test_release_is_idempotent(job):

    completed = advance(
        job,
        JobStatus.COMPLETED
    )

    first = JobStateMachine.release_resources(
        completed
    )

    second = JobStateMachine.release_resources(
        first
    )

    assert second == first

    assert first.allocation_id == completed.allocation_id


# VPS-010
def test_allocation_id_cannot_be_reassigned(job):

    allocated = advance(
        job,
        JobStatus.ALLOCATED
    )

    with pytest.raises(JobResourceError):

        JobStateMachine.transition(
            allocated,
            JobStatus.INITIALIZED,
            allocation_id=uuid4()
        )


# VPS-011
def test_exception_hierarchy():

    assert issubclass(JobError, VectorProcError)

    assert issubclass(
        InvalidJobTransitionError,
        JobError
    )

    assert issubclass(
        InvalidJobStateError,
        JobError
    )

    assert issubclass(
        JobResourceError,
        JobError
    )

    assert issubclass(
        RepositoryIntegrityError,
        RepositoryError
    )

    assert issubclass(
        RepositoryError,
        VectorProcError
    )


# VPS-012
def test_error_message_only_for_failed_jobs(job):

    with pytest.raises(InvalidJobStateError):

        JobStateMachine.transition(
            job,
            JobStatus.ALLOCATED,
            allocation_id=uuid4(),
            error_message="Invalid message"
        )
