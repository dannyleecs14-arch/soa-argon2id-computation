from uuid import uuid4

import pytest

from engines.models import (
    Argon2Config,
    BatchRequest,
    HashInput
)

from services.setup.models import (
    WorkflowInfo,
    WorkflowRequest,
    WorkflowServices,
    WorkflowStatus,
    CompensationStatus
)

from services.setup.state_machine import (
    WorkflowStateMachine,
    WORKFLOW_SEQUENCE,
    ALLOWED_TRANSITIONS,
    TERMINAL_STATES,
    COMPENSATION_TRANSITIONS
)

from services.setup.exceptions import (
    InvalidWorkflowTransitionError,
    InvalidWorkflowStateError
)


FSM = WorkflowStateMachine
S = WorkflowStatus
C = CompensationStatus


@pytest.fixture
def workflow():

    request = WorkflowRequest(
        workers=2,
        batch=BatchRequest(
            config=Argon2Config(
                memory_cost=8 * 1024,
                time_cost=1,
                parallelism=1
            ),
            records=[
                HashInput(
                    record_id=f"record-{i}",
                    password=f"synthetic-{i}"
                )
                for i in range(3)
            ]
        )
    )

    return WorkflowInfo.from_request(request)


@pytest.fixture
def services():

    return WorkflowServices(
        registry_url="http://127.0.0.1:8001",
        vector_proc_url="http://127.0.0.1:8002",
        resource_manager_url="http://127.0.0.1:8003"
    )


def advance(
    workflow,
    services,
    target
):

    if workflow.status == target:

        return workflow

    current = workflow

    for status in WORKFLOW_SEQUENCE[1:]:

        kwargs = {}

        if status == S.CHECKING_RESOURCES:

            kwargs["services"] = services

        if status == S.ALLOCATING:

            kwargs["job_id"] = uuid4()

        current = FSM.transition(
            current,
            status,
            **kwargs
        )

        if status == target:

            return current

    raise AssertionError("Target not reached")


@pytest.fixture
def failed(workflow, services):

    allocated = advance(
        workflow,
        services,
        S.INITIALIZING
    )

    return FSM.transition(
        allocated,
        S.FAILED,
        error_message="Synthetic failure"
    )


# Explicit Expected Workflow Contract
EXPECTED = {

    S.CREATED: {S.DISCOVERING, S.FAILED},

    S.DISCOVERING: {
        S.CHECKING_RESOURCES, S.FAILED
    },

    S.CHECKING_RESOURCES: {
        S.CREATING_JOB, S.FAILED
    },

    S.CREATING_JOB: {
        S.ALLOCATING, S.FAILED
    },

    S.ALLOCATING: {
        S.INITIALIZING, S.FAILED
    },

    S.INITIALIZING: {
        S.EXECUTING, S.FAILED
    },

    S.EXECUTING: {
        S.MONITORING, S.FAILED
    },

    S.MONITORING: {
        S.COLLECTING, S.FAILED
    },

    S.COLLECTING: {
        S.RELEASING, S.FAILED
    },

    S.RELEASING: {
        S.COMPLETED, S.FAILED
    },

    S.COMPLETED: set(),

    S.FAILED: set()

}


# SSM-001: Exhaustive Transition Matrix
@pytest.mark.parametrize("current", list(S))
@pytest.mark.parametrize("target", list(S))
def test_transition_matrix(current, target):

    expected = target in EXPECTED[current]

    assert FSM.can_transition(
        current,
        target
    ) is expected

    if expected:

        FSM.validate_transition(current, target)

    else:

        with pytest.raises(
            InvalidWorkflowTransitionError
        ):

            FSM.validate_transition(
                current,
                target
            )


# SSM-002
def test_complete_lifecycle(workflow, services):

    completed = advance(
        workflow,
        services,
        S.COMPLETED
    )

    assert completed.status == S.COMPLETED

    assert completed.is_terminal

    assert completed.started_at is not None
    assert completed.finished_at is not None
    assert completed.job_id is not None

    assert completed.services == services

    assert completed.compensation_status == C.NOT_REQUIRED

    assert [
        event.status
        for event in completed.events
    ] == list(WORKFLOW_SEQUENCE)


# SSM-003
def test_original_workflow_is_unchanged(workflow):

    original = workflow.model_dump_json()

    discovered = FSM.transition(
        workflow,
        S.DISCOVERING
    )

    assert discovered is not workflow

    assert workflow.model_dump_json() == original

    assert workflow.status == S.CREATED
    assert len(workflow.events) == 1

    assert discovered.status == S.DISCOVERING
    assert len(discovered.events) == 2


# SSM-004
def test_workflow_start_timestamp(workflow):

    started = FSM.transition(
        workflow,
        S.DISCOVERING
    )

    assert started.started_at == started.updated_at

    assert started.started_at >= workflow.created_at


# SSM-005
def test_discovery_requires_services(workflow):

    discovered = FSM.transition(
        workflow,
        S.DISCOVERING
    )

    with pytest.raises(InvalidWorkflowStateError):

        FSM.transition(
            discovered,
            S.CHECKING_RESOURCES
        )


# SSM-006
def test_services_cannot_be_assigned_early(
    workflow,
    services
):

    with pytest.raises(InvalidWorkflowStateError):

        FSM.transition(
            workflow,
            S.DISCOVERING,
            services=services
        )


# SSM-007
def test_service_discovery_snapshot(
    workflow,
    services
):

    discovered = FSM.transition(
        workflow,
        S.DISCOVERING
    )

    checking = FSM.transition(
        discovered,
        S.CHECKING_RESOURCES,
        services=services
    )

    assert checking.services == services

    assert checking.services is not services


# SSM-008
def test_allocation_requires_job_id(
    workflow,
    services
):

    creating = advance(
        workflow,
        services,
        S.CREATING_JOB
    )

    with pytest.raises(InvalidWorkflowStateError):

        FSM.transition(
            creating,
            S.ALLOCATING
        )


# SSM-009
def test_job_id_cannot_be_assigned_early(workflow):

    with pytest.raises(InvalidWorkflowStateError):

        FSM.transition(
            workflow,
            S.DISCOVERING,
            job_id=uuid4()
        )


# SSM-010
def test_job_identity_is_preserved(
    workflow,
    services
):

    allocating = advance(
        workflow,
        services,
        S.ALLOCATING
    )

    initializing = FSM.transition(
        allocating,
        S.INITIALIZING
    )

    assert initializing.job_id == allocating.job_id


# SSM-011: Failure From Every Active State
@pytest.mark.parametrize(
    "status",
    WORKFLOW_SEQUENCE[:-1]
)
def test_failure_from_active_state(
    workflow,
    services,
    status
):

    current = advance(
        workflow,
        services,
        status
    )

    failed = FSM.transition(
        current,
        S.FAILED,
        error_message="Synthetic failure"
    )

    assert failed.status == S.FAILED
    assert failed.is_terminal

    assert failed.finished_at == failed.updated_at

    assert failed.error_message == "Synthetic failure"

    assert failed.job_id == current.job_id

    expected = (
        C.PENDING
        if (
            current.job_id is not None
            or status == S.CREATING_JOB
        )
        else C.NOT_REQUIRED
    )

    assert failed.compensation_status == expected


# SSM-012
@pytest.mark.parametrize(
    "message",
    [None, "", "   ", "x" * 2049, 123]
)
def test_invalid_failure_message(workflow, message):

    with pytest.raises(InvalidWorkflowStateError):

        FSM.transition(
            workflow,
            S.FAILED,
            error_message=message
        )


# SSM-013
def test_error_on_normal_transition(workflow):

    with pytest.raises(InvalidWorkflowStateError):

        FSM.transition(
            workflow,
            S.DISCOVERING,
            error_message="Unexpected error"
        )


# SSM-014
def test_custom_event_message(workflow):

    result = FSM.transition(
        workflow,
        S.DISCOVERING,
        message="  Discovering services  "
    )

    assert (
        result.events[-1].message
        == "Discovering services"
    )


# SSM-015
@pytest.mark.parametrize(
    "message",
    ["", "   ", "x" * 2049, 123]
)
def test_invalid_event_message(workflow, message):

    with pytest.raises(InvalidWorkflowStateError):

        FSM.transition(
            workflow,
            S.DISCOVERING,
            message=message
        )


# SSM-016
def test_event_timestamps(workflow, services):

    result = advance(
        workflow,
        services,
        S.COMPLETED
    )

    timestamps = [
        event.timestamp
        for event in result.events
    ]

    assert timestamps == sorted(timestamps)

    assert timestamps[-1] == result.finished_at


# SSM-017
def test_workflow_json_roundtrip(workflow, services):

    completed = advance(
        workflow,
        services,
        S.COMPLETED
    )

    restored = WorkflowInfo.model_validate_json(
        completed.model_dump_json()
    )

    assert restored == completed


# SSM-018
@pytest.mark.parametrize("status", list(S))
def test_terminal_states(status):

    assert FSM.is_terminal(status) is (
        status in {S.COMPLETED, S.FAILED}
    )


# SSM-019
def test_transition_map_immutable():

    with pytest.raises(TypeError):

        ALLOWED_TRANSITIONS[S.CREATED] = frozenset()


# SSM-020
def test_terminal_states_immutable():

    assert isinstance(TERMINAL_STATES, frozenset)


# Explicit Compensation Contract
EXPECTED_COMPENSATION = {

    C.NOT_REQUIRED: {C.PENDING},

    C.PENDING: {
        C.COMPLETED,
        C.FAILED,
        C.DEFERRED
    },

    C.COMPLETED: set(),

    C.FAILED: {C.PENDING},

    C.DEFERRED: {C.PENDING}

}


# SSM-021
@pytest.mark.parametrize("current", list(C))
@pytest.mark.parametrize("target", list(C))
def test_compensation_matrix(
    failed,
    current,
    target
):

    data = failed.model_dump()

    data["compensation_status"] = current

    workflow = WorkflowInfo.model_validate(data)

    assert (
        target
        in FSM.allowed_compensation_transitions(current)
    ) is (
        target
        in EXPECTED_COMPENSATION[current]
    )

    if (
        current == target
        or target in EXPECTED_COMPENSATION[current]
    ):

        result = FSM.update_compensation(
            workflow,
            target
        )

        assert result.compensation_status == target

        assert result.status == S.FAILED

        assert result.finished_at == workflow.finished_at

        assert result.job_id == workflow.job_id

    else:

        with pytest.raises(
            InvalidWorkflowTransitionError
        ):

            FSM.update_compensation(
                workflow,
                target
            )


# SSM-022
def test_compensation_success(failed):

    result = FSM.update_compensation(
        failed,
        C.COMPLETED
    )

    assert result.status == S.FAILED

    assert result.compensation_status == C.COMPLETED

    assert result.error_message == failed.error_message


# SSM-023
@pytest.mark.parametrize(
    "intermediate",
    [C.FAILED, C.DEFERRED]
)
def test_compensation_retry(failed, intermediate):

    current = FSM.update_compensation(
        failed,
        intermediate
    )

    current = FSM.update_compensation(
        current,
        C.PENDING
    )

    current = FSM.update_compensation(
        current,
        C.COMPLETED
    )

    assert current.compensation_status == C.COMPLETED

    assert current.finished_at == failed.finished_at


# SSM-024
def test_active_workflow_cannot_compensate(workflow):

    with pytest.raises(InvalidWorkflowStateError):

        FSM.update_compensation(
            workflow,
            C.PENDING
        )


# SSM-025
def test_completed_workflow_cannot_compensate(
    workflow,
    services
):

    completed = advance(
        workflow,
        services,
        S.COMPLETED
    )

    with pytest.raises(InvalidWorkflowStateError):

        FSM.update_compensation(
            completed,
            C.PENDING
        )


# SSM-026
def test_compensation_idempotency(failed):

    first = FSM.update_compensation(
        failed,
        C.COMPLETED
    )

    second = FSM.update_compensation(
        first,
        C.COMPLETED
    )

    assert first == second

    assert len(first.events) == len(second.events)


# SSM-027
def test_compensation_event(failed):

    result = FSM.update_compensation(
        failed,
        C.DEFERRED,
        message="Remote computation is still running"
    )

    assert len(result.events) == len(failed.events) + 1

    assert result.events[-1].status == S.FAILED

    assert (
        result.events[-1].message
        == "Remote computation is still running"
    )


# SSM-028
def test_compensation_original_unchanged(failed):

    original = failed.model_dump_json()

    FSM.update_compensation(
        failed,
        C.COMPLETED
    )

    assert failed.model_dump_json() == original


# SSM-029
def test_compensation_map_immutable():

    with pytest.raises(TypeError):

        COMPENSATION_TRANSITIONS[C.PENDING] = frozenset()


# SSM-030
def test_workflow_identity_preserved(
    workflow,
    services
):

    completed = advance(
        workflow,
        services,
        S.COMPLETED
    )

    assert completed.workflow_id == workflow.workflow_id

    assert completed.config == workflow.config

    assert completed.workers == workflow.workers

    assert (
        completed.total_records
        == workflow.total_records
    )

    assert completed.created_at == workflow.created_at


# SSM-031
def test_no_plaintext_in_workflow(
    workflow,
    services
):

    completed = advance(
        workflow,
        services,
        S.COMPLETED
    )

    content = completed.model_dump_json()

    assert '"password"' not in content

    assert "synthetic-0" not in content
