import asyncio
import logging

from contextlib import asynccontextmanager
from uuid import UUID

import httpx

from fastapi import (
    FastAPI,
    Request,
    Response,
    HTTPException
)

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from common.config import (
    APP_VERSION,
    HOST,
    SETUP_PORT,
    REGISTRY_URL
)

from common.models import (
    HealthResponse,
    ErrorResponse,
    ServiceInfo
)

from common.registry_client import RegistryClient

from services.setup.models import (
    WorkflowRequest,
    WorkflowInfo,
    WorkflowStatus,
    WorkflowAccepted,
    WorkflowResult
)

from services.setup.orchestrator import (
    WorkflowOrchestrator
)

from services.setup.exceptions import (
    SetupError,
    WorkflowNotFoundError,
    InvalidWorkflowStateError,
    InvalidWorkflowTransitionError,
    WorkflowIntegrityError
)


# Service Configuration
SERVICE_NAME = "Setup"

SERVICE_URL = f"http://{HOST}:{SETUP_PORT}/"

logger = logging.getLogger("uvicorn.error")


# Workflow Execution Management
class WorkflowExecutionManager:

    def __init__(
        self,
        orchestrator: WorkflowOrchestrator
    ) -> None:

        self._orchestrator = orchestrator
        self._tasks: dict[UUID, asyncio.Task] = {}
        self._compensations: set[asyncio.Task] = set()
        self._lock = asyncio.Lock()
        self._closing = False

    # Execute Accepted Workflow
    async def _run(
        self,
        workflow_id: UUID
    ) -> None:

        await self._orchestrator.execute_workflow(
            workflow_id
        )

    # Handle Completed Task
    def _finished(
        self,
        workflow_id: UUID,
        task: asyncio.Task
    ) -> None:

        if self._tasks.get(workflow_id) is task:

            self._tasks.pop(
                workflow_id,
                None
            )

        if not task.cancelled():

            error = task.exception()

            if error is not None:

                logger.error(
                    "Workflow task failed: id=%s error=%s",
                    workflow_id,
                    type(error).__name__
                )

    # Submit Complete Workflow
    async def submit(
        self,
        request: WorkflowRequest
    ) -> WorkflowAccepted:

        async with self._lock:

            if self._closing:

                raise HTTPException(
                    status_code=503,
                    detail="Setup service is closing"
                )

            workflow = (
                self._orchestrator.create_workflow(
                    request
                )
            )

            workflow_id = workflow.workflow_id

            task = asyncio.create_task(
                self._run(workflow_id),
                name=f"setup-{workflow_id}"
            )

            self._tasks[workflow_id] = task

            task.add_done_callback(
                lambda finished: self._finished(
                    workflow_id,
                    finished
                )
            )

            return WorkflowAccepted(
                workflow_id=workflow_id,
                status_url=(
                    f"/workflows/{workflow_id}"
                ),
                result_url=(
                    f"/workflows/{workflow_id}/result"
                )
            )

    # Retry Workflow Compensation
    async def compensate(
        self,
        workflow_id: UUID
    ) -> WorkflowInfo:

        async with self._lock:

            if self._closing:

                raise HTTPException(
                    status_code=503,
                    detail="Setup service is closing"
                )

            task = asyncio.current_task()

            self._compensations.add(task)

        try:

            return await (
                self._orchestrator.retry_compensation(
                    workflow_id
                )
            )

        finally:

            self._compensations.discard(task)

    # Wait for Accepted Workflows
    async def wait_for_idle(self) -> None:

        while self._tasks or self._compensations:

            tasks = (
                tuple(self._tasks.values())
                + tuple(self._compensations)
            )

            await asyncio.gather(
                *[
                    asyncio.shield(task)
                    for task in tasks
                ],
                return_exceptions=True
            )

            for workflow_id, task in tuple(
                self._tasks.items()
            ):

                if task.done():

                    self._tasks.pop(
                        workflow_id,
                        None
                    )

            self._compensations.difference_update(
                task
                for task in tuple(self._compensations)
                if task.done()
            )

    # Graceful Shutdown
    async def shutdown(self) -> None:

        async with self._lock:

            self._closing = True

        await self.wait_for_idle()


# Application Lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):

    orchestrator = WorkflowOrchestrator(
        registry_url=REGISTRY_URL
    )

    executions = WorkflowExecutionManager(
        orchestrator
    )

    registry = RegistryClient(
        REGISTRY_URL
    )

    app.state.orchestrator = orchestrator
    app.state.executions = executions

    service_id = None

    try:

        record = await registry.register(
            ServiceInfo(
                name=SERVICE_NAME,
                url=SERVICE_URL,
                version=APP_VERSION,
                description=(
                    "SOA Computation Workflow "
                    "Orchestration Service"
                )
            )
        )

        service_id = record.id

        app.state.service_id = service_id

        logger.info(
            "%s registered successfully: ID=%s",
            SERVICE_NAME,
            service_id
        )

        yield

    finally:

        try:

            await executions.shutdown()

        finally:

            try:

                if service_id is not None:

                    try:

                        await registry.unregister(
                            service_id
                        )

                        logger.info(
                            "%s unregistered: ID=%s",
                            SERVICE_NAME,
                            service_id
                        )

                    except httpx.HTTPError:

                        logger.warning(
                            "Setup unregister failed"
                        )

            finally:

                await registry.close()


# Application
app = FastAPI(
    title="Setup Service",
    version=APP_VERSION,
    description=(
        "SOA Workflow Orchestration for "
        "Argon2id Parallel Computation. "
        "Use synthetic test datasets only."
    ),
    lifespan=lifespan
)


# API Tags
TAG_SYSTEM = "System"
TAG_WORKFLOWS = "Workflows"
TAG_COMPENSATION = "Compensation"


# OpenAPI Error Responses
def error_responses(*codes):

    descriptions = {
        404: "Workflow not found",
        409: "Invalid workflow state",
        422: "Invalid request",
        500: "Internal service error",
        503: "Setup service unavailable"
    }

    return {
        code: {
            "model": ErrorResponse,
            "description": descriptions[code]
        }
        for code in codes
    }


# Common Error Response
def error_response(
    status_code: int,
    detail: str
) -> JSONResponse:

    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(
            detail=detail
        ).model_dump()
    )


# Setup Exception Handler
@app.exception_handler(SetupError)
async def handle_setup_error(
    request: Request,
    error: SetupError
) -> JSONResponse:

    if isinstance(
        error,
        WorkflowNotFoundError
    ):

        return error_response(
            404,
            "Workflow not found"
        )

    if isinstance(
        error,
        (
            InvalidWorkflowStateError,
            InvalidWorkflowTransitionError
        )
    ):

        return error_response(
            409,
            "Invalid workflow state"
        )

    logger.error(
        "Setup service error: %s",
        type(error).__name__
    )

    return error_response(
        500,
        "Internal Setup service error"
    )


# Hide Sensitive Request Data
@app.exception_handler(RequestValidationError)
async def handle_validation_error(
    request: Request,
    error: RequestValidationError
) -> JSONResponse:

    return error_response(
        422,
        "Request validation failed"
    )


# Health Check
@app.get(
    "/health",
    tags=[TAG_SYSTEM]
)
async def health_check() -> HealthResponse:

    return HealthResponse(
        service=SERVICE_NAME,
        status="UP"
    )


# Submit Complete Workflow
@app.post(
    "/workflows",
    tags=[TAG_WORKFLOWS],
    status_code=202,
    responses=error_responses(
        422, 500, 503
    )
)
async def submit_workflow(
    request: Request,
    response: Response,
    workflow: WorkflowRequest
) -> WorkflowAccepted:

    accepted = await (
        request.app.state.executions.submit(
            workflow
        )
    )

    response.headers["Location"] = (
        accepted.status_url
    )

    return accepted


# List Workflows
@app.get(
    "/workflows",
    tags=[TAG_WORKFLOWS],
    responses=error_responses(500)
)
async def list_workflows(
    request: Request,
    status: WorkflowStatus | None = None
) -> list[WorkflowInfo]:

    return (
        request.app.state.orchestrator
        .list_workflows(status)
    )


# Get Workflow Status
@app.get(
    "/workflows/{workflow_id}",
    tags=[TAG_WORKFLOWS],
    responses=error_responses(
        404, 500
    )
)
async def get_workflow(
    request: Request,
    workflow_id: UUID
) -> WorkflowInfo:

    return (
        request.app.state.orchestrator
        .get_workflow(workflow_id)
    )


# Get Workflow Result
@app.get(
    "/workflows/{workflow_id}/result",
    tags=[TAG_WORKFLOWS],
    responses=error_responses(
        404, 409, 500
    )
)
async def get_result(
    request: Request,
    workflow_id: UUID
) -> WorkflowResult:

    return (
        request.app.state.orchestrator
        .get_result(workflow_id)
    )


# Retry Failed Workflow Compensation
@app.post(
    "/workflows/{workflow_id}/compensate",
    tags=[TAG_COMPENSATION],
    responses=error_responses(
        404, 409, 500, 503
    )
)
async def compensate_workflow(
    request: Request,
    workflow_id: UUID
) -> WorkflowInfo:

    return await (
        request.app.state.executions.compensate(
            workflow_id
        )
    )
