from datetime import datetime, UTC
from types import MappingProxyType
from uuid import UUID

from services.setup.models import (
    WorkflowInfo,
    WorkflowStatus,
    WorkflowServices,
    WorkflowEvent,
    CompensationStatus
)

from services.setup.exceptions import (
    InvalidWorkflowStateError,
    InvalidWorkflowTransitionError
)


# Normal Workflow Sequence
WORKFLOW_SEQUENCE = (
    WorkflowStatus.CREATED,
    WorkflowStatus.DISCOVERING,
    WorkflowStatus.CHECKING_RESOURCES,
    WorkflowStatus.CREATING_JOB,
    WorkflowStatus.ALLOCATING,
    WorkflowStatus.INITIALIZING,
    WorkflowStatus.EXECUTING,
    WorkflowStatus.MONITORING,
    WorkflowStatus.COLLECTING,
    WorkflowStatus.RELEASING,
    WorkflowStatus.COMPLETED
)


# Terminal Workflow States
TERMINAL_STATES = frozenset({
    WorkflowStatus.COMPLETED,
    WorkflowStatus.FAILED
})


# Allowed Workflow Transitions
ALLOWED_TRANSITIONS = MappingProxyType({
    **{
        current: frozenset({
            target,
            WorkflowStatus.FAILED
        })
        for current, target in zip(
            WORKFLOW_SEQUENCE,
            WORKFLOW_SEQUENCE[1:]
        )
    },
    WorkflowStatus.COMPLETED: frozenset(),
    WorkflowStatus.FAILED: frozenset()
})


# Allowed Compensation Transitions
COMPENSATION_TRANSITIONS = MappingProxyType({

    CompensationStatus.NOT_REQUIRED: frozenset({
        CompensationStatus.PENDING
    }),

    CompensationStatus.PENDING: frozenset({
        CompensationStatus.COMPLETED,
        CompensationStatus.FAILED,
        CompensationStatus.DEFERRED
    }),

    CompensationStatus.COMPLETED: frozenset(),

    CompensationStatus.FAILED: frozenset({
        CompensationStatus.PENDING
    }),

    CompensationStatus.DEFERRED: frozenset({
        CompensationStatus.PENDING
    })

})


# Workflow State Machine
class WorkflowStateMachine:

    # Get Allowed Workflow Transitions
    @staticmethod
    def allowed_transitions(
        status: WorkflowStatus
    ) -> frozenset[WorkflowStatus]:

        return ALLOWED_TRANSITIONS[status]

    # Check Terminal State
    @staticmethod
    def is_terminal(
        status: WorkflowStatus
    ) -> bool:

        return status in TERMINAL_STATES

    # Check Workflow Transition
    @classmethod
    def can_transition(
        cls,
        current_status: WorkflowStatus,
        target_status: WorkflowStatus
    ) -> bool:

        return (
            target_status
            in cls.allowed_transitions(current_status)
        )

    # Validate Workflow Transition
    @classmethod
    def validate_transition(
        cls,
        current_status: WorkflowStatus,
        target_status: WorkflowStatus
    ) -> None:

        if not cls.can_transition(
            current_status,
            target_status
        ):

            raise InvalidWorkflowTransitionError(
                f"Cannot transition workflow from "
                f"{current_status.value} "
                f"to {target_status.value}"
            )

    # Validate Event Message
    @staticmethod
    def _validate_message(
        message: str
    ) -> str:

        if (
            not isinstance(message, str)
            or not message.strip()
            or len(message) > 2048
        ):

            raise InvalidWorkflowStateError(
                "A valid event message is required"
            )

        return message.strip()

    # Perform Workflow Transition
    @classmethod
    def transition(
        cls,
        workflow: WorkflowInfo,
        target_status: WorkflowStatus,
        *,
        message: str | None = None,
        services: WorkflowServices | None = None,
        job_id: UUID | None = None,
        error_message: str | None = None
    ) -> WorkflowInfo:

        # Snapshot and Revalidate
        workflow = WorkflowInfo.model_validate(
            workflow.model_dump()
        )

        cls.validate_transition(
            workflow.status,
            target_status
        )

        # Service Discovery Result
        if target_status == WorkflowStatus.CHECKING_RESOURCES:

            if not isinstance(
                services,
                WorkflowServices
            ):

                raise InvalidWorkflowStateError(
                    "Discovered services are required"
                )

        elif services is not None:

            raise InvalidWorkflowStateError(
                "Services can only be assigned "
                "after discovery"
            )

        # Remote Job Identity
        if target_status == WorkflowStatus.ALLOCATING:

            if not isinstance(job_id, UUID):

                raise InvalidWorkflowStateError(
                    "Remote job ID is required"
                )

        elif job_id is not None:

            raise InvalidWorkflowStateError(
                "Job ID can only be assigned "
                "after job creation"
            )

        # Failure Information
        if target_status == WorkflowStatus.FAILED:

            error_message = cls._validate_message(
                error_message
            )

        elif error_message is not None:

            raise InvalidWorkflowStateError(
                "Only failed workflows may contain errors"
            )

        # Workflow Clock
        now = max(
            datetime.now(UTC),
            workflow.updated_at
        )

        data = workflow.model_dump()

        data.update({
            "status": target_status,
            "updated_at": now
        })

        # Workflow Started
        if target_status == WorkflowStatus.DISCOVERING:

            data["started_at"] = now

        # Discovery Completed
        if target_status == WorkflowStatus.CHECKING_RESOURCES:

            data["services"] = services.model_dump()

        # Remote Job Created
        if target_status == WorkflowStatus.ALLOCATING:

            data["job_id"] = job_id

        # Workflow Finished
        if target_status in TERMINAL_STATES:

            data["finished_at"] = now

        # Workflow Failed
        if target_status == WorkflowStatus.FAILED:

            data["error_message"] = error_message

            # Remote operations may have succeeded even
            # when their HTTP responses were lost.
            remote_job_possible = (
                workflow.job_id is not None
                or workflow.status
                    == WorkflowStatus.CREATING_JOB
            )

            if remote_job_possible:

                data["compensation_status"] = (
                    CompensationStatus.PENDING
                )

        # Event Message
        if message is None:

            message = (
                f"Workflow entered {target_status.value}"
            )

        message = cls._validate_message(message)

        data["events"].append(
            WorkflowEvent(
                status=target_status,
                timestamp=now,
                message=message
            ).model_dump()
        )

        return WorkflowInfo.model_validate(data)

    # Get Allowed Compensation Transitions
    @staticmethod
    def allowed_compensation_transitions(
        status: CompensationStatus
    ) -> frozenset[CompensationStatus]:

        return COMPENSATION_TRANSITIONS[status]

    # Update Compensation Status
    @classmethod
    def update_compensation(
        cls,
        workflow: WorkflowInfo,
        target_status: CompensationStatus,
        *,
        message: str | None = None
    ) -> WorkflowInfo:

        workflow = WorkflowInfo.model_validate(
            workflow.model_dump()
        )

        if workflow.status != WorkflowStatus.FAILED:

            raise InvalidWorkflowStateError(
                "Only failed workflows support compensation"
            )

        # Idempotent Update
        if workflow.compensation_status == target_status:

            return workflow

        allowed = cls.allowed_compensation_transitions(
            workflow.compensation_status
        )

        if target_status not in allowed:

            raise InvalidWorkflowTransitionError(
                "Invalid compensation transition: "
                f"{workflow.compensation_status.value} "
                f"to {target_status.value}"
            )

        now = max(
            datetime.now(UTC),
            workflow.updated_at
        )

        if message is None:

            message = (
                f"Compensation entered {target_status.value}"
            )

        message = cls._validate_message(message)

        data = workflow.model_dump()

        data.update({
            "updated_at": now,
            "compensation_status": target_status
        })

        data["events"].append(
            WorkflowEvent(
                status=WorkflowStatus.FAILED,
                timestamp=now,
                message=message
            ).model_dump()
        )

        return WorkflowInfo.model_validate(data)
