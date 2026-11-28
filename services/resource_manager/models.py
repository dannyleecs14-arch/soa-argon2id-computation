from datetime import datetime, UTC
from typing import Self
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    computed_field,
    model_validator
)

from common.config import (
    MAX_COMPUTE_CPU_THREADS,
    MAX_COMPUTE_MEMORY_BYTES
)


# Resource Allocation Request
class AllocationRequest(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        validate_default=True
    )

    job_id: UUID

    workers: int = Field(
        default=1,
        ge=1,
        strict=True
    )

    cpu_threads: int = Field(
        default_factory=lambda data: data["workers"],
        ge=1,
        strict=True
    )

    memory_bytes: int = Field(
        default_factory=lambda data: (
            data["workers"] * 64 * 1024 * 1024
        ),
        gt=0,
        strict=True
    )

    @model_validator(mode="after")
    def validate_resources(self) -> Self:

        if self.cpu_threads < self.workers:
            raise ValueError(
                "CPU threads cannot be less than workers"
            )

        return self


# Resource Allocation Record
class AllocationRecord(AllocationRequest):

    allocation_id: UUID = Field(
        default_factory=uuid4
    )

    allocated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )


# Computing Resource Status
class ResourceStatus(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        validate_default=True
    )

    total_workers: int = Field(ge=1)

    allocated_workers: int = Field(ge=0)

    total_cpu_threads: int = Field(
        default=MAX_COMPUTE_CPU_THREADS,
        ge=1,
        strict=True
    )

    allocated_cpu_threads: int = Field(
        default=0,
        ge=0,
        strict=True
    )

    total_memory_bytes: int = Field(
        default=MAX_COMPUTE_MEMORY_BYTES,
        gt=0,
        strict=True
    )

    allocated_memory_bytes: int = Field(
        default=0,
        ge=0,
        strict=True
    )

    @model_validator(mode="after")
    def validate_capacity(self) -> Self:

        if self.allocated_workers > self.total_workers:
            raise ValueError(
                "Allocated workers exceed total capacity"
            )

        if self.allocated_cpu_threads > self.total_cpu_threads:
            raise ValueError(
                "Allocated CPU threads exceed total capacity"
            )

        if self.allocated_memory_bytes > self.total_memory_bytes:
            raise ValueError(
                "Allocated memory exceeds total capacity"
            )

        return self

    @computed_field
    @property
    def available_workers(self) -> int:

        return (
            self.total_workers
            - self.allocated_workers
        )

    @computed_field
    @property
    def utilization_percent(self) -> float:

        return round(
            self.allocated_workers
            / self.total_workers * 100,
            2
        )

    @computed_field
    @property
    def available_cpu_threads(self) -> int:

        return (
            self.total_cpu_threads
            - self.allocated_cpu_threads
        )

    @computed_field
    @property
    def cpu_utilization_percent(self) -> float:

        return round(
            self.allocated_cpu_threads
            / self.total_cpu_threads * 100,
            2
        )

    @computed_field
    @property
    def available_memory_bytes(self) -> int:

        return (
            self.total_memory_bytes
            - self.allocated_memory_bytes
        )

    @computed_field
    @property
    def memory_utilization_percent(self) -> float:

        return round(
            self.allocated_memory_bytes
            / self.total_memory_bytes * 100,
            2
        )


# Resource Availability
class AvailabilityResponse(ResourceStatus):

    requested_workers: int = Field(ge=1)

    requested_cpu_threads: int = Field(
        default_factory=lambda data: (
            data["requested_workers"]
        ),
        ge=1,
        strict=True
    )

    requested_memory_bytes: int = Field(
        default_factory=lambda data: (
            data["requested_workers"] * 64 * 1024 * 1024
        ),
        gt=0,
        strict=True
    )

    @model_validator(mode="after")
    def validate_requested_resources(self) -> Self:

        if self.requested_cpu_threads < self.requested_workers:
            raise ValueError(
                "Requested CPU threads cannot be less than workers"
            )

        return self

    @computed_field
    @property
    def available(self) -> bool:

        return (
            self.available_workers
            >= self.requested_workers

            and self.available_cpu_threads
            >= self.requested_cpu_threads

            and self.available_memory_bytes
            >= self.requested_memory_bytes
        )


# Physical System Status
class SystemStatus(BaseModel):

    cpu_physical_cores: int | None = Field(ge=1)

    cpu_logical_cores: int | None = Field(ge=1)

    cpu_usage_percent: float = Field(ge=0, le=100)

    memory_total_bytes: int = Field(gt=0)

    memory_available_bytes: int = Field(ge=0)

    memory_usage_percent: float = Field(ge=0, le=100)

    @computed_field
    @property
    def memory_unavailable_bytes(self) -> int:

        return (
            self.memory_total_bytes
            - self.memory_available_bytes
        )
