from uuid import UUID

import httpx

from common.config import RESOURCE_MANAGER_URL
from common.models import HealthResponse

from services.resource_manager.models import (
    AllocationRequest,
    AllocationRecord,
    ResourceStatus,
    AvailabilityResponse,
    SystemStatus
)


class ResourceManagerClient:

    def __init__(
        self,
        resource_manager_url: str = RESOURCE_MANAGER_URL,
        timeout: float = 5.0
    ) -> None:

        self._client = httpx.AsyncClient(
            base_url=resource_manager_url,
            timeout=timeout,
            trust_env=False
        )

    # Health Check
    async def health_check(self) -> HealthResponse:

        response = await self._client.get(
            "/health"
        )

        response.raise_for_status()

        return HealthResponse.model_validate(
            response.json()
        )

    # Physical System Status
    async def get_system_status(self) -> SystemStatus:

        response = await self._client.get(
            "/system"
        )

        response.raise_for_status()

        return SystemStatus.model_validate(
            response.json()
        )

    # Computing Resource Status
    async def get_status(self) -> ResourceStatus:

        response = await self._client.get(
            "/resources"
        )

        response.raise_for_status()

        return ResourceStatus.model_validate(
            response.json()
        )

    # Check Resource Availability
    async def check_availability(
        self,
        workers: int = 1,
        cpu_threads: int | None = None,
        memory_bytes: int | None = None
    ) -> AvailabilityResponse:

        params = {
            "workers": workers
        }

        if cpu_threads is not None:
            params["cpu_threads"] = cpu_threads

        if memory_bytes is not None:
            params["memory_bytes"] = memory_bytes

        response = await self._client.get(
            "/resources/availability",
            params=params
        )

        response.raise_for_status()

        return AvailabilityResponse.model_validate(
            response.json()
        )

    # Allocate Resources
    async def allocate(
        self,
        request: AllocationRequest
    ) -> AllocationRecord:

        response = await self._client.post(
            "/allocations",
            json=request.model_dump(mode="json")
        )

        response.raise_for_status()

        return AllocationRecord.model_validate(
            response.json()
        )

    # List Allocations
    async def list_allocations(
        self
    ) -> list[AllocationRecord]:

        response = await self._client.get(
            "/allocations"
        )

        response.raise_for_status()

        return [
            AllocationRecord.model_validate(record)
            for record in response.json()
        ]

    # Get Allocation
    async def get_allocation(
        self,
        allocation_id: UUID
    ) -> AllocationRecord:

        response = await self._client.get(
            f"/allocations/{allocation_id}"
        )

        response.raise_for_status()

        return AllocationRecord.model_validate(
            response.json()
        )

    # Release Resources
    async def release(
        self,
        allocation_id: UUID
    ) -> None:

        response = await self._client.delete(
            f"/allocations/{allocation_id}"
        )

        response.raise_for_status()

    # Close HTTP Client
    async def close(self) -> None:

        await self._client.aclose()
