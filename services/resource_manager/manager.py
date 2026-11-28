from threading import Lock
from uuid import UUID

from common.config import (
    MAX_COMPUTE_WORKERS,
    MAX_COMPUTE_CPU_THREADS,
    MAX_COMPUTE_MEMORY_BYTES
)

from services.resource_manager.models import (
    AllocationRequest,
    AllocationRecord,
    ResourceStatus,
    AvailabilityResponse
)


# Resource Allocation Exceptions
class ResourceManagerError(Exception):
    pass


class InsufficientResourcesError(ResourceManagerError):
    pass


class DuplicateAllocationError(ResourceManagerError):
    pass


class AllocationNotFoundError(ResourceManagerError):
    pass


# Resource Manager
class ResourceManager:

    def __init__(
        self,
        total_workers: int = MAX_COMPUTE_WORKERS,
        total_cpu_threads: int = MAX_COMPUTE_CPU_THREADS,
        total_memory_bytes: int = MAX_COMPUTE_MEMORY_BYTES
    ) -> None:

        self._validate_positive_integer(
            "Total workers",
            total_workers
        )

        self._validate_positive_integer(
            "Total CPU threads",
            total_cpu_threads
        )

        self._validate_positive_integer(
            "Total memory bytes",
            total_memory_bytes
        )

        self._total_workers = total_workers
        self._total_cpu_threads = total_cpu_threads
        self._total_memory_bytes = total_memory_bytes

        self._allocations: dict[
            UUID,
            AllocationRecord
        ] = {}

        self._lock = Lock()

    # Validate Positive Integer
    @staticmethod
    def _validate_positive_integer(
        name: str,
        value: int
    ) -> None:

        if type(value) is not int or value < 1:
            raise ValueError(
                f"{name} must be a positive integer"
            )

    # Internal Resource Status
    # Must be called while holding the lock
    def _get_status_unlocked(self) -> ResourceStatus:

        allocated_workers = sum(
            record.workers
            for record in self._allocations.values()
        )

        allocated_cpu_threads = sum(
            record.cpu_threads
            for record in self._allocations.values()
        )

        allocated_memory_bytes = sum(
            record.memory_bytes
            for record in self._allocations.values()
        )

        return ResourceStatus(
            total_workers=self._total_workers,
            allocated_workers=allocated_workers,
            total_cpu_threads=self._total_cpu_threads,
            allocated_cpu_threads=allocated_cpu_threads,
            total_memory_bytes=self._total_memory_bytes,
            allocated_memory_bytes=allocated_memory_bytes
        )

    # Resource Status
    def get_status(self) -> ResourceStatus:

        with self._lock:
            return self._get_status_unlocked()

    # Check Resource Availability
    def check_availability(
        self,
        workers: int = 1,
        cpu_threads: int | None = None,
        memory_bytes: int | None = None
    ) -> AvailabilityResponse:

        self._validate_positive_integer(
            "Requested workers",
            workers
        )

        # Derive CPU requirements when omitted
        if cpu_threads is None:
            cpu_threads = workers

        self._validate_positive_integer(
            "Requested CPU threads",
            cpu_threads
        )

        # Derive memory requirements when omitted
        if memory_bytes is None:
            memory_bytes = workers * 64 * 1024**2

        self._validate_positive_integer(
            "Requested memory bytes",
            memory_bytes
        )

        with self._lock:

            status = self._get_status_unlocked()

            return AvailabilityResponse(
                **status.model_dump(
                    exclude_computed_fields=True
                ),
                requested_workers=workers,
                requested_cpu_threads=cpu_threads,
                requested_memory_bytes=memory_bytes
            )

    # Validate Resource Capacity
    @staticmethod
    def _validate_capacity(
        request: AllocationRequest,
        status: ResourceStatus
    ) -> None:

        requirements = (
            (
                "workers",
                request.workers,
                status.available_workers
            ),
            (
                "CPU threads",
                request.cpu_threads,
                status.available_cpu_threads
            ),
            (
                "memory bytes",
                request.memory_bytes,
                status.available_memory_bytes
            )
        )

        for name, required, available in requirements:

            if required > available:

                raise InsufficientResourcesError(
                    f"Requested {required} {name}, "
                    f"but only {available} available"
                )

    # Allocate Resources
    def allocate(
        self,
        request: AllocationRequest
    ) -> AllocationRecord:

        # Snapshot and Revalidate Request
        request = AllocationRequest.model_validate(
            request.model_dump()
        )

        with self._lock:

            # Prevent Duplicate Job Allocations
            if any(
                record.job_id == request.job_id
                for record in self._allocations.values()
            ):

                raise DuplicateAllocationError(
                    f"Job {request.job_id} "
                    f"already has an allocation"
                )

            # Check Available Capacity
            status = self._get_status_unlocked()

            self._validate_capacity(
                request,
                status
            )

            # Create Allocation
            record = AllocationRecord(
                **request.model_dump()
            )

            # Store Allocation
            self._allocations[
                record.allocation_id
            ] = record

            return record.model_copy(deep=True)

    # List Allocations
    def list_allocations(
        self
    ) -> list[AllocationRecord]:

        with self._lock:

            return [
                record.model_copy(deep=True)
                for record in self._allocations.values()
            ]

    # Get Allocation
    def get_allocation(
        self,
        allocation_id: UUID
    ) -> AllocationRecord:

        with self._lock:

            record = self._allocations.get(
                allocation_id
            )

            if record is None:

                raise AllocationNotFoundError(
                    f"Allocation {allocation_id} not found"
                )

            return record.model_copy(deep=True)

    # Release Resources
    def release(
        self,
        allocation_id: UUID
    ) -> AllocationRecord:

        with self._lock:

            record = self._allocations.pop(
                allocation_id,
                None
            )

            if record is None:

                raise AllocationNotFoundError(
                    f"Allocation {allocation_id} not found"
                )

            return record.model_copy(deep=True)
