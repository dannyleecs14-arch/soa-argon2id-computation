
from datetime import datetime, UTC
from types import MappingProxyType
from typing import Mapping
from uuid import UUID

from services.vector_proc.models import (
    JobInfo,
    JobStatus
)

from services.vector_proc.exceptions import (
    InvalidJobTransitionError,
    InvalidJobStateError,
    JobResourceError
)


# Allowed Job State Transitions
ALLOWED_TRANSITIONS: Mapping[
    JobStatus,
    frozenset[JobStatus]
] = MappingProxyType({

    JobStatus.CREATED: frozenset({
        JobStatus.ALLOCATED,
        JobStatus.FAILED
    }),

    JobStatus.ALLOCATED: frozenset({
        JobStatus.INITIALIZED,
        JobStatus.FAILED
    }),

    JobStatus.INITIALIZED: frozenset({
        JobStatus.RUNNING,
        JobStatus.FAILED
    }),

    JobStatus.RUNNING: frozenset({
        JobStatus.COMPLETED,
        JobStatus.FAILED
    }),

    JobStatus.COMPLETED: frozenset(),

    JobStatus.FAILED: frozenset()

})


# Terminal Job States
TERMINAL_STATES = frozenset({

    JobStatus.COMPLETED,
    JobStatus.FAILED

})


# Computation Job State Machine
class JobStateMachine:

    # Get Allowed Next States
    @staticmethod
    def allowed_transitions(
        status: JobStatus
    ) -> frozenset[JobStatus]:

        return ALLOWED_TRANSITIONS[status]

    # Check Terminal State
    @staticmethod
    def is_terminal(
        status: JobStatus
    ) -> bool:

        return status in TERMINAL_STATES

    # Check State Transition
    @classmethod
    def can_transition(
        cls,
        current_status: JobStatus,
        target_status: JobStatus
    ) -> bool:

        return (
            target_status
            in cls.allowed_transitions(current_status)
        )

    # Validate State Transition
    @classmethod
    def validate_transition(
        cls,
        current_status: JobStatus,
        target_status: JobStatus
    ) -> None:

        if not cls.can_transition(
            current_status,
            target_status
        ):

            raise InvalidJobTransitionError(
                f"Cannot transition job from "
                f"{current_status.value} "
                f"to {target_status.value}"
            )

    # Perform State Transition
    @classmethod
    def transition(
        cls,
        job: JobInfo,
        target_status: JobStatus,
        error_message: str | None = None,
        *,
        allocation_id: UUID | None = None
    ) -> JobInfo:

        job = JobInfo.model_validate(
            job.model_dump()
        )

        cls.validate_transition(
            job.status,
            target_status
        )

        # Validate Allocation Identity
        if target_status == JobStatus.ALLOCATED:
            if not isinstance(allocation_id, UUID):
                raise JobResourceError(
                    "Resource allocation requires a valid UUID"
                )

        elif allocation_id is not None:
            raise JobResourceError(
                "Allocation ID can only be assigned during allocation"
            )

        # Validate Error Message
        if target_status == JobStatus.FAILED:

            if (
                not isinstance(error_message, str)
                or not error_message.strip()
                or len(error_message) > 2048
            ):

                raise InvalidJobStateError(
                    "Failed jobs require a valid error message"
                )

        elif error_message is not None:

            raise InvalidJobStateError(
                "Only failed jobs may contain an error message"
            )

        # Ensure Resources Are Available
        if target_status in {

            JobStatus.INITIALIZED,
            JobStatus.RUNNING,
            JobStatus.COMPLETED

        }:

            if not job.resources_allocated:

                raise JobResourceError(
                    "Job resources have not been allocated"
                )

        now = max(
            datetime.now(UTC),
            job.updated_at
        )

        data = job.model_dump()

        data.update({
            "status": target_status,
            "updated_at": now
        })

        # Resources Allocated
        if target_status == JobStatus.ALLOCATED:

            data["resources_allocated"] = True
            data["allocation_id"] = allocation_id

        # Computation Started
        elif target_status == JobStatus.RUNNING:

            data["started_at"] = now

        # Computation Completed
        elif target_status == JobStatus.COMPLETED:

            data["finished_at"] = now

        # Computation Failed
        elif target_status == JobStatus.FAILED:

            data["finished_at"] = now
            data["error_message"] = error_message.strip()

        # Return Fully Validated Job Information
        return JobInfo.model_validate(data)

    # Mark Resources as Released
    @classmethod
    def release_resources(
        cls,
        job: JobInfo
    ) -> JobInfo:

        job = JobInfo.model_validate(
            job.model_dump()
        )

        if not cls.is_terminal(job.status):

            raise InvalidJobStateError(
                "Resources can only be released "
                "from terminal jobs"
            )

        # Idempotent Resource State Update
        if not job.resources_allocated:

            return job

        data = job.model_dump()

        data.update({
            "resources_allocated": False,
            "updated_at": max(
                datetime.now(UTC),
                job.updated_at
            )
        })

        return JobInfo.model_validate(data)

