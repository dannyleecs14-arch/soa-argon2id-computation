from uuid import UUID

import httpx

from pydantic import TypeAdapter

from common.config import SETUP_URL
from common.models import HealthResponse

from services.setup.models import (
    WorkflowRequest,
    WorkflowInfo,
    WorkflowStatus,
    WorkflowAccepted,
    WorkflowResult
)


# Invalid Setup API Response
class SetupResponseError(Exception):
    pass


# Setup HTTP Client
class SetupClient:

    def __init__(
        self,
        setup_url: str = SETUP_URL,
        timeout: float = 5.0,
        *,
        transport: httpx.AsyncBaseTransport | None = None
    ) -> None:

        self._client = httpx.AsyncClient(
            base_url=setup_url,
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

            raise SetupResponseError(
                f"Expected HTTP {expected_status}, "
                f"received HTTP {response.status_code}"
            )

    # Validate Workflow Identity
    @staticmethod
    def _check_workflow_id(
        expected: UUID,
        actual: UUID
    ) -> None:

        if actual != expected:

            raise SetupResponseError(
                "Response workflow ID does not match request"
            )

    # Parse Workflow Response
    @classmethod
    def _parse_workflow(
        cls,
        response: httpx.Response,
        workflow_id: UUID
    ) -> WorkflowInfo:

        cls._check_response(
            response,
            200
        )

        workflow = WorkflowInfo.model_validate(
            response.json()
        )

        cls._check_workflow_id(
            workflow_id,
            workflow.workflow_id
        )

        return workflow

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

    # Submit Complete Workflow
    async def submit_workflow(
        self,
        request: WorkflowRequest
    ) -> WorkflowAccepted:

        response = await self._client.post(
            "/workflows",
            json=request.model_dump(mode="json")
        )

        self._check_response(
            response,
            202
        )

        accepted = WorkflowAccepted.model_validate(
            response.json()
        )

        if not accepted.accepted:

            raise SetupResponseError(
                "Workflow was not accepted"
            )

        if (
            response.headers.get("Location")
            != accepted.status_url
        ):

            raise SetupResponseError(
                "Invalid workflow Location header"
            )

        return accepted

    # List Workflows
    async def list_workflows(
        self,
        status: WorkflowStatus | None = None
    ) -> list[WorkflowInfo]:

        params = {}

        if status is not None:

            params["status"] = status.value

        response = await self._client.get(
            "/workflows",
            params=params
        )

        self._check_response(
            response,
            200
        )

        workflows = TypeAdapter(
            list[WorkflowInfo]
        ).validate_python(
            response.json()
        )

        if status is not None:

            if any(
                workflow.status != status
                for workflow in workflows
            ):

                raise SetupResponseError(
                    "Unexpected workflow status in response"
                )

        workflow_ids = [
            workflow.workflow_id
            for workflow in workflows
        ]

        if len(workflow_ids) != len(set(workflow_ids)):

            raise SetupResponseError(
                "Duplicate workflow IDs in response"
            )

        return workflows

    # Get Workflow Status
    async def get_workflow(
        self,
        workflow_id: UUID
    ) -> WorkflowInfo:

        response = await self._client.get(
            f"/workflows/{workflow_id}"
        )

        return self._parse_workflow(
            response,
            workflow_id
        )

    # Get Complete Workflow Result
    async def get_result(
        self,
        workflow_id: UUID
    ) -> WorkflowResult:

        response = await self._client.get(
            f"/workflows/{workflow_id}/result"
        )

        self._check_response(
            response,
            200
        )

        payload = response.json()

        derived = {}

        # Remove only known computed fields.
        # Preserve strict validation for all other fields.

        if isinstance(payload, dict):

            job_result = payload.get("job_result")

            if isinstance(job_result, dict):

                batch_result = job_result.get("result")

                if isinstance(batch_result, dict):

                    metrics = batch_result.get("metrics")

                    if isinstance(metrics, dict):

                        for name in (
                            "throughput",
                            "average_hash_duration_seconds"
                        ):

                            if name in metrics:

                                derived[name] = metrics.pop(
                                    name
                                )

        result = WorkflowResult.model_validate(
            payload
        )

        self._check_workflow_id(
            workflow_id,
            result.workflow.workflow_id
        )

        # Verify upstream computed metrics.

        for name, received in derived.items():

            expected = getattr(
                result.job_result.result.metrics,
                name
            )

            if (
                type(received) not in (int, float)
                or received != expected
            ):

                raise SetupResponseError(
                    f"Invalid computed metric: {name}"
                )

        return result

    # Retry Workflow Compensation
    async def compensate(
        self,
        workflow_id: UUID
    ) -> WorkflowInfo:

        response = await self._client.post(
            f"/workflows/{workflow_id}/compensate"
        )

        workflow = self._parse_workflow(
            response,
            workflow_id
        )

        if workflow.status != WorkflowStatus.FAILED:

            raise SetupResponseError(
                "Compensation requires a failed workflow"
            )

        return workflow

    # Close HTTP Client
    async def close(self) -> None:

        await self._client.aclose()

    # Async Context Manager
    async def __aenter__(self):

        return self

    async def __aexit__(
        self,
        exc_type,
        exc_value,
        traceback
    ) -> None:

        await self.close()
