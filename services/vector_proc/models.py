from datetime import datetime, UTC
from enum import StrEnum
from typing import Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AwareDatetime,
    model_validator
)

from engines.models import (
    Argon2Config,
    BatchRequest,
    BatchResult,
    MAX_BATCH_SIZE
)


# Common Job Model
class JobModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True
    )


# Computation Job Status
class JobStatus(StrEnum):

    CREATED = "CREATED"
    ALLOCATED = "ALLOCATED"
    INITIALIZED = "INITIALIZED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# Create Computation Job
class JobCreateRequest(JobModel):

    workers: int = Field(
        default=1,
        ge=1,
        strict=True
    )

    total_records: int = Field(
        ge=1,
        le=MAX_BATCH_SIZE,
        strict=True
    )

    config: Argon2Config = Field(
        default_factory=Argon2Config
    )

    # Validate Worker Count
    @model_validator(mode="after")
    def validate_workers(self) -> Self:

        if self.workers > self.total_records:

            raise ValueError(
                "Worker count cannot exceed record count"
            )

        return self

    # Required CPU Threads
    @property
    def required_cpu_threads(self) -> int:

        return (
            self.workers
            * self.config.parallelism
        )

    # Required Memory in Bytes
    @property
    def required_memory_bytes(self) -> int:

        return (
            self.workers
            * self.config.memory_cost_bytes
        )


# Initialize Computation Job
class JobInitializeRequest(JobModel):

    batch: BatchRequest = Field(
        repr=False
    )


# Computation Job Information
class JobInfo(JobModel):

    job_id: UUID = Field(
        default_factory=uuid4
    )

    status: JobStatus = JobStatus.CREATED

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

    created_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    updated_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    started_at: AwareDatetime | None = None

    finished_at: AwareDatetime | None = None

    allocation_id: UUID | None = None

    resources_allocated: bool = Field(
        default=False,
        strict=True
    )

    error_message: str | None = Field(
        default=None,
        min_length=1,
        max_length=2048
    )

    # Create Job Information from Request
    @classmethod
    def from_request(
        cls,
        request: JobCreateRequest
    ) -> Self:

        now = datetime.now(UTC)

        return cls(
            workers=request.workers,
            total_records=request.total_records,
            config=request.config.model_copy(
                deep=True
            ),
            created_at=now,
            updated_at=now
        )

    # Validate Job Information
    @model_validator(mode="after")
    def validate_job(self) -> Self:

        if self.workers > self.total_records:

            raise ValueError(
                "Worker count cannot exceed record count"
            )

        if self.updated_at < self.created_at:

            raise ValueError(
                "Update time cannot precede creation time"
            )

        if self.started_at is not None:

            if self.started_at < self.created_at:

                raise ValueError(
                    "Start time cannot precede creation time"
                )

            if self.started_at > self.updated_at:

                raise ValueError(
                    "Start time cannot exceed update time"
                )

        if self.finished_at is not None:

            if self.finished_at < self.created_at:

                raise ValueError(
                    "Finish time cannot precede creation time"
                )

            if self.finished_at > self.updated_at:

                raise ValueError(
                    "Finish time cannot exceed update time"
                )

            if (
                self.started_at is not None
                and self.finished_at < self.started_at
            ):

                raise ValueError(
                    "Finish time cannot precede start time"
                )

        # Validate Resource Allocation
        if self.resources_allocated and self.allocation_id is None:
            raise ValueError(
                "Allocated resources require an allocation ID"
            )

        if self.status == JobStatus.CREATED:
            if (
                self.resources_allocated
                or self.allocation_id is not None
            ):
                raise ValueError(
                    "Created jobs cannot have allocated resources"
                )

        if self.status in {
            JobStatus.ALLOCATED,
            JobStatus.INITIALIZED,
            JobStatus.RUNNING
        }:
            if not self.resources_allocated:
                raise ValueError(
                    "Active jobs require allocated resources"
                )

        # Validate Lifecycle Timestamps
        if self.status in {
            JobStatus.CREATED,
            JobStatus.ALLOCATED,
            JobStatus.INITIALIZED
        }:
            if self.started_at is not None:
                raise ValueError(
                    "Computation has not started"
                )

        if self.status in {
            JobStatus.RUNNING,
            JobStatus.COMPLETED
        }:
            if self.started_at is None:
                raise ValueError(
                    "Job requires a start timestamp"
                )

        if self.status in {
            JobStatus.COMPLETED,
            JobStatus.FAILED
        }:
            if self.finished_at is None:
                raise ValueError(
                    "Terminal jobs require a finish timestamp"
                )

        elif self.finished_at is not None:
            raise ValueError(
                "Active jobs cannot have a finish timestamp"
            )

        # Validate Error Information
        if self.status == JobStatus.FAILED:
            if (
                self.error_message is None
                or not self.error_message.strip()
            ):
                raise ValueError(
                    "Failed jobs require an error message"
                )

        elif self.error_message is not None:
            raise ValueError(
                "Only failed jobs may contain an error message"
            )

        if self.status == JobStatus.COMPLETED:
            if self.allocation_id is None:
                raise ValueError(
                    "Completed jobs require an allocation ID"
                )

        return self


# Complete Computation Job Result
class JobResult(JobModel):

    job_id: UUID

    result: BatchResult

    completed_at: AwareDatetime


# Shared API Contract Models
class JobFailRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    error_message: str = Field(
        default="Job terminated by client",
        min_length=1,
        max_length=2048
    )


class ExecutionAccepted(BaseModel):

    job_id: UUID

    accepted: bool = True

    message: str = (
        "Computation accepted"
    )

    status_url: str

    result_url: str
