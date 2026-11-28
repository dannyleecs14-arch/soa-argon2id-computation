from uuid import UUID

import httpx

from pydantic import TypeAdapter

from common.config import VECTOR_PROC_URL
from common.models import HealthResponse

from services.vector_proc.models import (
    JobCreateRequest,
    JobInitializeRequest,
    JobFailRequest,
    JobInfo,
    JobStatus,
    JobResult,
    ExecutionAccepted
)


# Invalid Upstream API Response
class VectorProcResponseError(Exception):
    pass


# VectorProc HTTP Client
class VectorProcClient:

    def __init__(
        self,
        vector_proc_url: str = VECTOR_PROC_URL,
        timeout: float = 5.0,
        *,
        transport: httpx.AsyncBaseTransport | None = None
    ) -> None:

        self._client = httpx.AsyncClient(
            base_url=vector_proc_url,
            timeout=timeout,
            trust_env=False,
            transport=transport
        )

    # Validate HTTP Response
    @staticmethod
    def _check_response(
        response: httpx.Response,
        expected_status: int
    ) -> None:

        response.raise_for_status()

        if response.status_code != expected_status:

            raise VectorProcResponseError(
                f"Expected HTTP {expected_status}, "
                f"received HTTP {response.status_code}"
            )

    # Validate Returned Job Identity
    @staticmethod
    def _check_job_id(
        expected: UUID,
        actual: UUID
    ) -> None:

        if actual != expected:

            raise VectorProcResponseError(
                "Response job ID does not match request"
            )

    # Parse Job Response
    @classmethod
    def _parse_job(
        cls,
        response: httpx.Response,
        expected_status: int = 200,
        job_id: UUID | None = None
    ) -> JobInfo:

        cls._check_response(
            response,
            expected_status
        )

        job = JobInfo.model_validate(
            response.json()
        )

        if job_id is not None:

            cls._check_job_id(
                job_id,
                job.job_id
            )

        return job

    # Health Check
    async def health_check(self) -> HealthResponse:

        response = await self._client.get(
            "/health"
        )

        self._check_response(
            response,
            200
        )

        return HealthResponse.model_validate(
            response.json()
        )

    # Create Job
    async def create_job(
        self,
        request: JobCreateRequest
    ) -> JobInfo:

        response = await self._client.post(
            "/jobs",
            json=request.model_dump(mode="json")
        )

        return self._parse_job(
            response,
            expected_status=201
        )

    # List Jobs
    async def list_jobs(
        self,
        status: JobStatus | None = None
    ) -> list[JobInfo]:

        params = {}

        if status is not None:

            params["status"] = status.value

        response = await self._client.get(
            "/jobs",
            params=params
        )

        self._check_response(
            response,
            200
        )

        return TypeAdapter(
            list[JobInfo]
        ).validate_python(
            response.json()
        )

    # Get Job
    async def get_job(
        self,
        job_id: UUID
    ) -> JobInfo:

        response = await self._client.get(
            f"/jobs/{job_id}"
        )

        return self._parse_job(
            response,
            job_id=job_id
        )

    # Allocate Computing Resources
    async def allocate(
        self,
        job_id: UUID
    ) -> JobInfo:

        response = await self._client.post(
            f"/jobs/{job_id}/allocate"
        )

        return self._parse_job(
            response,
            job_id=job_id
        )

    # Initialize Job
    async def initialize(
        self,
        job_id: UUID,
        request: JobInitializeRequest
    ) -> JobInfo:

        response = await self._client.post(
            f"/jobs/{job_id}/initialize",
            json=request.model_dump(mode="json")
        )

        return self._parse_job(
            response,
            job_id=job_id
        )

    # Submit Asynchronous Computation
    async def execute(
        self,
        job_id: UUID
    ) -> ExecutionAccepted:

        response = await self._client.post(
            f"/jobs/{job_id}/execute"
        )

        self._check_response(
            response,
            202
        )

        accepted = ExecutionAccepted.model_validate(
            response.json()
        )

        self._check_job_id(
            job_id,
            accepted.job_id
        )

        if not accepted.accepted:

            raise VectorProcResponseError(
                "Computation was not accepted"
            )

        if (
            accepted.status_url != f"/jobs/{job_id}"
            or accepted.result_url
                != f"/jobs/{job_id}/result"
        ):

            raise VectorProcResponseError(
                "Unexpected execution response URLs"
            )

        return accepted

    # Get Computation Result
    async def get_result(
        self,
        job_id: UUID
    ) -> JobResult:

        response = await self._client.get(
            f"/jobs/{job_id}/result"
        )

        self._check_response(
            response,
            200
        )

        payload = response.json()

        derived = {}

        # Remove only the known computed fields.
        # All other fields retain strict validation.

        if isinstance(payload, dict):

            batch_result = payload.get("result")

            if isinstance(batch_result, dict):

                metrics = batch_result.get("metrics")

                if isinstance(metrics, dict):

                    for name in (
                        "throughput",
                        "average_hash_duration_seconds"
                    ):

                        if name in metrics:

                            derived[name] = metrics.pop(name)

        result = JobResult.model_validate(
            payload
        )

        self._check_job_id(
            job_id,
            result.job_id
        )

        # Verify upstream derived metrics.

        for name, received in derived.items():

            expected = getattr(
                result.result.metrics,
                name
            )

            if (
                type(received) not in (int, float)
                or received != expected
            ):

                raise VectorProcResponseError(
                    f"Invalid computed metric: {name}"
                )

        return result

    # Release Computing Resources
    async def release(
        self,
        job_id: UUID
    ) -> JobInfo:

        response = await self._client.post(
            f"/jobs/{job_id}/release"
        )

        return self._parse_job(
            response,
            job_id=job_id
        )

    # Fail Job
    async def fail(
        self,
        job_id: UUID,
        error_message: str = "Job terminated by client"
    ) -> JobInfo:

        request = JobFailRequest(
            error_message=error_message
        )

        if not request.error_message.strip():

            raise ValueError(
                "Error message cannot be blank"
            )

        response = await self._client.post(
            f"/jobs/{job_id}/fail",
            json=request.model_dump(mode="json")
        )

        return self._parse_job(
            response,
            job_id=job_id
        )

    # Close HTTP Client
    async def close(self) -> None:

        await self._client.aclose()
