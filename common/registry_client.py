import httpx

from common.models import (
    ServiceInfo,
    ServiceRecord,
    RegistrationResponse
)


class RegistryClient:

    def __init__(
        self,
        registry_url: str,
        timeout: float = 5.0
    ):
        self._client = httpx.AsyncClient(
            base_url=registry_url,
            timeout=timeout,
            trust_env=False
        )

    # Register Service
    async def register(
        self,
        service: ServiceInfo
    ) -> ServiceRecord:

        response = await self._client.post(
            "/services",
            json=service.model_dump(mode="json")
        )

        # Recover an existing registration
        if response.status_code == 409:

            records = await self.discover(
                name=service.name,
                version=service.version
            )

            for record in records:
                if record.url == service.url:
                    return record

        response.raise_for_status()

        result = RegistrationResponse.model_validate(
            response.json()
        )

        return result.service

    # Discover Services
    async def discover(
        self,
        name: str,
        version: str | None = None
    ) -> list[ServiceRecord]:

        params = {"name": name}

        if version is not None:
            params["version"] = version

        response = await self._client.get(
            "/discover",
            params=params
        )

        response.raise_for_status()

        return [
            ServiceRecord.model_validate(record)
            for record in response.json()
        ]

    # Unregister Service
    async def unregister(
        self,
        service_id: int
    ) -> None:

        response = await self._client.delete(
            f"/services/{service_id}"
        )

        # Already unregistered
        if response.status_code == 404:
            return

        response.raise_for_status()

    # Close HTTP Client
    async def close(self) -> None:
        await self._client.aclose()