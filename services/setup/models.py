from datetime import datetime, UTC
from enum import StrEnum
from typing import Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AwareDatetime,
    HttpUrl,
    model_validator
)

from engines.models import (
    BatchRequest,
    Argon2Config,
    MAX_BATCH_SIZE
)

from services.vector_proc.models import (
    JobCreateRequest,
    JobResult
)


# Common Workflow Model
class WorkflowModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        validate_default=True
    )


# Workflow Lifecycle
class WorkflowStatus(StrEnum):

    CREATED = "CREATED"
    DISCOVERING = "DISCOVERING"
    CHECKING_RESOURCES = "CHECKING_RESOURCES"
    CREATING_JOB = "CREATING_JOB"
    ALLOCATING = "ALLOCATING"
    INITIALIZING = "INITIALIZING"
    EXECUTING = "EXECUTING"
    MONITORING = "MONITORING"
    COLLECTING = "COLLECTING"
    RELEASING = "RELEASING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# Compensation Status
class CompensationStatus(StrEnum):

    NOT_REQUIRED = "NOT_REQUIRED"
    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    DEFERRED = "DEFERRED"


# Workflow Submission
class WorkflowRequest(WorkflowModel):

    batch: BatchRequest = Field(
        repr=False
    )

    workers: int = Field(
        default=1,
        ge=1,
        strict=True
    )

    timeout_seconds: float = Field(
        default=7200.0,
        gt=0,
        le=86400,
        allow_inf_nan=False,
        strict=True
    )

    poll_interval_seconds: float = Field(
        default=1.0,
        ge=0.1,
        le=30.0,
        allow_inf_nan=False,
        strict=True
    )

    @model_validator(mode="after")
    def validate_request(self) -> Self:

        if self.workers > self.batch.total_records:

            raise ValueError(
                "Worker count cannot exceed record count"
            )

        if (
            self.poll_interval_seconds
            > self.timeout_seconds
        ):

            raise ValueError(
                "Polling interval cannot exceed timeout"
            )

        return self

    @property
    def total_records(self) -> int:

        return self.batch.total_records

    @property
    def required_cpu_threads(self) -> int:

        return (
            self.workers
            * self.batch.config.parallelism
        )

    @property
    def required_memory_bytes(self) -> int:

        return (
            self.workers
            * self.batch.config.memory_cost_bytes
        )

    def to_job_request(self) -> JobCreateRequest:

        return JobCreateRequest(
            workers=self.workers,
            total_records=self.total_records,
            config=self.batch.config.model_copy(
                deep=True
            )
        )


# Discovered Service Endpoints
class WorkflowServices(WorkflowModel):

    registry_url: HttpUrl
    vector_proc_url: HttpUrl
    resource_manager_url: HttpUrl


# Workflow Event
class WorkflowEvent(WorkflowModel):

    status: WorkflowStatus

    timestamp: AwareDatetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    message: str = Field(
        min_length=1,
        max_length=2048
    )

    @model_validator(mode="after")
    def validate_message(self) -> Self:

        if not self.message.strip():

            raise ValueError(
                "Event message cannot be blank"
            )

        return self


# Workflow Information
class WorkflowInfo(WorkflowModel):

    workflow_id: UUID = Field(
        default_factory=uuid4
    )

    status: WorkflowStatus = WorkflowStatus.CREATED

    workers: int = Field(
        ge=1,
        strict=True
    )

    total_records: int = Field(
        ge=1,
        le=MAX_BATCH_SIZE,
        strict=True
    )

    config: Argon2Config

    job_id: UUID | None = None

    services: WorkflowServices | None = None

    created_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    updated_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    started_at: AwareDatetime | None = None

    finished_at: AwareDatetime | None = None

    compensation_status: CompensationStatus = (
        CompensationStatus.NOT_REQUIRED
    )

    error_message: str | None = Field(
        default=None,
        min_length=1,
        max_length=2048
    )

    events: list[WorkflowEvent] = Field(
        default_factory=list
    )

    @classmethod
    def from_request(
        cls,
        request: WorkflowRequest
    ) -> Self:

        now = datetime.now(UTC)

        return cls(
            workers=request.workers,
            total_records=request.total_records,
            config=request.batch.config.model_copy(
                deep=True
            ),
            created_at=now,
            updated_at=now,
            events=[
                WorkflowEvent(
                    status=WorkflowStatus.CREATED,
                    timestamp=now,
                    message="Workflow created"
                )
            ]
        )

    @property
    def required_cpu_threads(self) -> int:

        return (
            self.workers
            * self.config.parallelism
        )

    @property
    def required_memory_bytes(self) -> int:

        return (
            self.workers
            * self.config.memory_cost_bytes
        )

    @property
    def is_terminal(self) -> bool:

        return self.status in {
            WorkflowStatus.COMPLETED,
            WorkflowStatus.FAILED
        }

    @model_validator(mode="after")
    def validate_workflow(self) -> Self:

        if self.workers > self.total_records:

            raise ValueError(
                "Worker count cannot exceed record count"
            )

        if self.updated_at < self.created_at:

            raise ValueError(
                "Update time precedes creation time"
            )

        if self.started_at is not None:

            if not (
                self.created_at
                <= self.started_at
                <= self.updated_at
            ):

                raise ValueError(
                    "Invalid workflow start time"
                )

        if self.finished_at is not None:

            if not (
                self.created_at
                <= self.finished_at
                <= self.updated_at
            ):

                raise ValueError(
                    "Invalid workflow finish time"
                )

            if (
                self.started_at is not None
                and self.finished_at < self.started_at
            ):

                raise ValueError(
                    "Finish time precedes start time"
                )

        if self.is_terminal:

            if self.finished_at is None:

                raise ValueError(
                    "Terminal workflow requires finish time"
                )

        elif self.finished_at is not None:

            raise ValueError(
                "Active workflow cannot have finish time"
            )

        if self.status == WorkflowStatus.CREATED:

            if (
                self.job_id is not None
                or self.started_at is not None
            ):

                raise ValueError(
                    "Created workflow cannot contain active job"
                )

        elif self.status != WorkflowStatus.FAILED:

            if self.started_at is None:

                raise ValueError(
                    "Active workflow requires start time"
                )

        if self.status in {
            WorkflowStatus.CHECKING_RESOURCES,
            WorkflowStatus.CREATING_JOB,
            WorkflowStatus.ALLOCATING,
            WorkflowStatus.INITIALIZING,
            WorkflowStatus.EXECUTING,
            WorkflowStatus.MONITORING,
            WorkflowStatus.COLLECTING,
            WorkflowStatus.RELEASING,
            WorkflowStatus.COMPLETED
        }:

            if self.services is None:

                raise ValueError(
                    "Discovered services are required"
                )

        if self.status in {
            WorkflowStatus.ALLOCATING,
            WorkflowStatus.INITIALIZING,
            WorkflowStatus.EXECUTING,
            WorkflowStatus.MONITORING,
            WorkflowStatus.COLLECTING,
            WorkflowStatus.RELEASING,
            WorkflowStatus.COMPLETED
        }:

            if self.job_id is None:

                raise ValueError(
                    "Workflow requires a remote job ID"
                )

        if self.status == WorkflowStatus.FAILED:

            if (
                self.error_message is None
                or not self.error_message.strip()
            ):

                raise ValueError(
                    "Failed workflow requires an error message"
                )

        else:

            if self.error_message is not None:

                raise ValueError(
                    "Only failed workflows may contain errors"
                )

            if (
                self.compensation_status
                != CompensationStatus.NOT_REQUIRED
            ):

                raise ValueError(
                    "Compensation requires a failed workflow"
                )

        previous = self.created_at

        for event in self.events:

            if not (
                previous
                <= event.timestamp
                <= self.updated_at
            ):

                raise ValueError(
                    "Invalid workflow event order"
                )

            previous = event.timestamp

        if (
            self.events
            and self.events[-1].status != self.status
        ):

            raise ValueError(
                "Latest event does not match workflow status"
            )

        return self


# Workflow Acceptance Response
class WorkflowAccepted(WorkflowModel):

    workflow_id: UUID

    accepted: bool = Field(
        default=True,
        strict=True
    )

    status_url: str

    result_url: str

    @model_validator(mode="after")
    def validate_urls(self) -> Self:

        expected = f"/workflows/{self.workflow_id}"

        if self.status_url != expected:

            raise ValueError(
                "Invalid workflow status URL"
            )

        if self.result_url != f"{expected}/result":

            raise ValueError(
                "Invalid workflow result URL"
            )

        return self


# Completed Workflow Result
class WorkflowResult(WorkflowModel):

    workflow: WorkflowInfo

    job_result: JobResult

    duration_seconds: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    resources_released: bool = Field(
        strict=True
    )

    @model_validator(mode="after")
    def validate_result(self) -> Self:

        if (
            self.workflow.status
            != WorkflowStatus.COMPLETED
        ):

            raise ValueError(
                "Workflow must be completed"
            )

        if (
            self.workflow.job_id
            != self.job_result.job_id
        ):

            raise ValueError(
                "Result job ID does not match workflow"
            )

        batch = self.job_result.result

        if (
            batch.config != self.workflow.config
            or batch.metrics.workers
                != self.workflow.workers
            or batch.metrics.total_records
                != self.workflow.total_records
        ):

            raise ValueError(
                "Computation result does not match workflow"
            )

        if (
            self.workflow.started_at is not None
            and self.job_result.completed_at
                < self.workflow.started_at
        ):

            raise ValueError(
                "Result predates workflow execution"
            )

        if (
            self.workflow.finished_at is not None
            and self.job_result.completed_at
                > self.workflow.finished_at
        ):

            raise ValueError(
                "Result exceeds workflow finish time"
            )

        if not self.resources_released:

            raise ValueError(
                "Completed workflow requires released resources"
            )

        return self
