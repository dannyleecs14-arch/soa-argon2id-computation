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
    VECTOR_PROC_PORT,
    REGISTRY_URL,
    RESOURCE_MANAGER_URL
)

from common.models import (
    HealthResponse,
    ErrorResponse,
    ServiceInfo
)

from common.registry_client import RegistryClient

from common.resource_manager_client import (
    ResourceManagerClient
)

from engines.argon2_engine import EngineError

from services.vector_proc.coordinator import JobCoordinator

from services.vector_proc.repository import JobRepository

from services.vector_proc.models import (
    JobCreateRequest,
    JobInitializeRequest,
    JobInfo,
    JobStatus,
    JobResult,
    JobFailRequest,
    ExecutionAccepted
)

from services.vector_proc.exceptions import (
    VectorProcError,
    JobNotFoundError,
    JobAlreadyExistsError,
    JobResultNotFoundError,
    JobResultAlreadyExistsError,
    JobInputNotFoundError,
    JobInputAlreadyExistsError,
    InvalidJobStateError,
    InvalidJobTransitionError,
    ConcurrentJobUpdateError,
    JobResourceError,
    RepositoryIntegrityError
)


# Service Configuration
SERVICE_NAME = "VectorProc"

SERVICE_URL = (
    f"http://{HOST}:{VECTOR_PROC_PORT}/"
)

logger = logging.getLogger("uvicorn.error")


# Asynchronous Execution Management
class ExecutionManager:

    def __init__(
        self,
        coordinator: JobCoordinator
    ) -> None:

        self._coordinator = coordinator

        self._tasks: dict[
            UUID,
            asyncio.Task
        ] = {}

        self._lock = asyncio.Lock()

        self._closing = False

    # Check Whether Execution Is Pending
    def is_active(
        self,
        job_id: UUID
    ) -> bool:

        task = self._tasks.get(job_id)

        return (
            task is not None
            and not task.done()
        )

    # Execute Accepted Job
    async def _run(
        self,
        job_id: UUID
    ) -> None:

        try:

            await self._coordinator.execute_job(
                job_id
            )

        except Exception as error:

            logger.error(
                "Job execution failed: job=%s error=%s",
                job_id,
                type(error).__name__
            )

            # Preserve Completed Results.
            # Handle Failures Before RUNNING State.
            try:

                job = await self._coordinator.get_job(
                    job_id
                )

                if job.status in {
                    JobStatus.CREATED,
                    JobStatus.ALLOCATED,
                    JobStatus.INITIALIZED
                }:

                    await self._coordinator.fail_job(
                        job_id,
                        "Job execution could not start"
                    )

            except Exception as cleanup_error:

                logger.error(
                    "Job recovery required: job=%s error=%s",
                    job_id,
                    type(cleanup_error).__name__
                )

    # Remove Finished Task
    def _finished(
        self,
        job_id: UUID,
        task: asyncio.Task
    ) -> None:

        if self._tasks.get(job_id) is task:

            self._tasks.pop(
                job_id,
                None
            )

        if not task.cancelled():

            error = task.exception()

            if error is not None:

                logger.error(
                    "Execution task failed: %s",
                    type(error).__name__
                )

    # Submit Execution
    async def submit(
        self,
        job_id: UUID
    ) -> ExecutionAccepted:

        async with self._lock:

            if self._closing:

                raise HTTPException(
                    status_code=503,
                    detail="Execution service is closing"
                )

            if self.is_active(job_id):

                raise InvalidJobStateError(
                    "Job execution has already been accepted"
                )

            job = await self._coordinator.get_job(
                job_id
            )

            if job.status != JobStatus.INITIALIZED:

                raise InvalidJobStateError(
                    "Job must be in INITIALIZED state"
                )

            task = asyncio.create_task(
                self._run(job_id),
                name=f"vector-proc-{job_id}"
            )

            self._tasks[job_id] = task

            task.add_done_callback(
                lambda finished: self._finished(
                    job_id,
                    finished
                )
            )

            return ExecutionAccepted(
                job_id=job_id,
                status_url=f"/jobs/{job_id}",
                result_url=f"/jobs/{job_id}/result"
            )

    # Fail Job Without Racing Accepted Execution
    async def fail(
        self,
        job_id: UUID,
        error_message: str
    ) -> JobInfo:

        async with self._lock:

            if self.is_active(job_id):

                raise InvalidJobStateError(
                    "Accepted computation cannot be terminated"
                )

            return await self._coordinator.fail_job(
                job_id,
                error_message
            )

    # Wait for Accepted Executions
    async def wait_for_idle(self) -> None:

        while self._tasks:

            tasks = tuple(
                self._tasks.values()
            )

            await asyncio.gather(
                *[
                    asyncio.shield(task)
                    for task in tasks
                ],
                return_exceptions=True
            )

            for job_id, task in tuple(
                self._tasks.items()
            ):

                if task.done():

                    self._tasks.pop(
                        job_id,
                        None
                    )

    # Graceful Shutdown
    async def shutdown(self) -> None:

        async with self._lock:

            self._closing = True

        await self.wait_for_idle()

        await self._coordinator.shutdown()


# Application Lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):

    repository = await asyncio.to_thread(
        JobRepository
    )

    registry = RegistryClient(
        REGISTRY_URL
    )

    resource_client = ResourceManagerClient(
        RESOURCE_MANAGER_URL
    )

    coordinator = JobCoordinator(
        repository,
        resource_client
    )

    executions = ExecutionManager(
        coordinator
    )

    app.state.repository = repository
    app.state.coordinator = coordinator
    app.state.executions = executions

    service_id = None

    try:

        record = await registry.register(
            ServiceInfo(
                name=SERVICE_NAME,
                url=SERVICE_URL,
                version=APP_VERSION,
                description=(
                    "Argon2id Parallel Computation Service"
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
                            "%s unregistered successfully: ID=%s",
                            SERVICE_NAME,
                            service_id
                        )

                    except httpx.HTTPError:

                        logger.warning(
                            "VectorProc unregister failed"
                        )

            finally:

                try:

                    await resource_client.close()

                finally:

                    await registry.close()


# Application
app = FastAPI(
    title="VectorProc Service",
    version=APP_VERSION,
    description=(
        "SOA Argon2id Parallel Computation Service. "
        "Use synthetic test datasets only."
    ),
    lifespan=lifespan
)


# API Tags
TAG_SYSTEM = "System"
TAG_JOBS = "Jobs"
TAG_EXECUTION = "Execution"
TAG_RESOURCES = "Resources"


# OpenAPI Error Responses
def error_responses(*codes):

    descriptions = {
        404: "Job or result not found",
        409: "Invalid job state or concurrent operation",
        422: "Invalid request",
        500: "Internal service error",
        502: "Invalid upstream response",
        503: "Computing resources or service unavailable",
        504: "Upstream request timed out"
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


# VectorProc Exception Handler
@app.exception_handler(VectorProcError)
async def handle_vector_proc_error(
    request: Request,
    error: VectorProcError
) -> JSONResponse:

    if isinstance(
        error,
        (
            JobNotFoundError,
            JobResultNotFoundError,
            JobInputNotFoundError
        )
    ):

        return error_response(
            404,
            "Job or associated data not found"
        )

    if isinstance(
        error,
        (
            InvalidJobStateError,
            InvalidJobTransitionError,
            ConcurrentJobUpdateError,
            JobAlreadyExistsError,
            JobInputAlreadyExistsError,
            JobResultAlreadyExistsError,
            JobResourceError
        )
    ):

        return error_response(
            409,
            "Invalid job state or resource allocation"
        )

    logger.error(
        "VectorProc internal error: %s",
        type(error).__name__
    )

    return error_response(
        500,
        "Internal VectorProc service error"
    )


# Upstream HTTP Error Handler
@app.exception_handler(httpx.HTTPError)
async def handle_upstream_error(
    request: Request,
    error: httpx.HTTPError
) -> JSONResponse:

    if isinstance(
        error,
        httpx.TimeoutException
    ):

        return error_response(
            504,
            "Upstream service timed out"
        )

    if isinstance(
        error,
        httpx.HTTPStatusError
    ):

        code = error.response.status_code

        if code == 503:

            return error_response(
                503,
                "Insufficient computing resources"
            )

        if code == 409:

            return error_response(
                409,
                "Resource allocation conflict"
            )

        if code == 404:

            return error_response(
                409,
                "Required resource allocation no longer exists"
            )

        return error_response(
            502,
            "Upstream service returned an error"
        )

    if isinstance(
        error,
        httpx.NetworkError
    ):

        return error_response(
            503,
            "Upstream service unavailable"
        )

    return error_response(
        502,
        "Upstream communication failed"
    )


# Computation Error Handler
@app.exception_handler(EngineError)
async def handle_engine_error(
    request: Request,
    error: EngineError
) -> JSONResponse:

    return error_response(
        500,
        "Computation engine failed"
    )


# Hide Input Data in Validation Errors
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


# Create Job
@app.post(
    "/jobs",
    tags=[TAG_JOBS],
    status_code=201,
    responses=error_responses(
        409, 422, 500
    )
)
async def create_job(
    request: Request,
    response: Response,
    job: JobCreateRequest
) -> JobInfo:

    created = await (
        request.app.state.coordinator.create_job(job)
    )

    response.headers["Location"] = (
        f"/jobs/{created.job_id}"
    )

    return created


# List Jobs
@app.get(
    "/jobs",
    tags=[TAG_JOBS],
    responses=error_responses(500)
)
async def list_jobs(
    request: Request,
    status: JobStatus | None = None
) -> list[JobInfo]:

    return await (
        request.app.state.coordinator.list_jobs(status)
    )


# Get Job
@app.get(
    "/jobs/{job_id}",
    tags=[TAG_JOBS],
    responses=error_responses(404, 500)
)
async def get_job(
    request: Request,
    job_id: UUID
) -> JobInfo:

    return await (
        request.app.state.coordinator.get_job(job_id)
    )


# Allocate Resources
@app.post(
    "/jobs/{job_id}/allocate",
    tags=[TAG_RESOURCES],
    responses=error_responses(
        404, 409, 500, 502, 503, 504
    )
)
async def allocate_resources(
    request: Request,
    job_id: UUID
) -> JobInfo:

    return await (
        request.app.state.coordinator.allocate_resources(
            job_id
        )
    )


# Initialize Job
@app.post(
    "/jobs/{job_id}/initialize",
    tags=[TAG_EXECUTION],
    responses=error_responses(
        404, 409, 422, 500
    )
)
async def initialize_job(
    request: Request,
    job_id: UUID,
    initialization: JobInitializeRequest
) -> JobInfo:

    coordinator = request.app.state.coordinator

    job = await coordinator.get_job(
        job_id
    )

    if job.status != JobStatus.ALLOCATED:

        raise InvalidJobStateError(
            "Job must be allocated before initialization"
        )

    if (
        initialization.batch.config != job.config
        or initialization.batch.total_records
            != job.total_records
    ):

        raise HTTPException(
            status_code=422,
            detail="Batch does not match job configuration"
        )

    return await coordinator.initialize_job(
        job_id,
        initialization
    )


# Submit Computation
@app.post(
    "/jobs/{job_id}/execute",
    tags=[TAG_EXECUTION],
    status_code=202,
    responses=error_responses(
        404, 409, 500, 503
    )
)
async def execute_job(
    request: Request,
    response: Response,
    job_id: UUID
) -> ExecutionAccepted:

    accepted = await (
        request.app.state.executions.submit(job_id)
    )

    response.headers["Location"] = (
        accepted.status_url
    )

    return accepted


# Get Computation Result
@app.get(
    "/jobs/{job_id}/result",
    tags=[TAG_EXECUTION],
    responses=error_responses(
        404, 409, 500
    )
)
async def get_result(
    request: Request,
    job_id: UUID
) -> JobResult:

    coordinator = request.app.state.coordinator

    job = await coordinator.get_job(
        job_id
    )

    if job.status != JobStatus.COMPLETED:

        raise InvalidJobStateError(
            "Computation result is not available"
        )

    return await coordinator.get_result(
        job_id
    )


# Release Resources
@app.post(
    "/jobs/{job_id}/release",
    tags=[TAG_RESOURCES],
    responses=error_responses(
        404, 409, 500, 502, 503, 504
    )
)
async def release_resources(
    request: Request,
    job_id: UUID
) -> JobInfo:

    if request.app.state.executions.is_active(
        job_id
    ):

        raise InvalidJobStateError(
            "Computation is still active"
        )

    return await (
        request.app.state.coordinator.release_resources(
            job_id
        )
    )


# Fail Job
@app.post(
    "/jobs/{job_id}/fail",
    tags=[TAG_JOBS],
    responses=error_responses(
        404, 409, 422, 500, 502, 503, 504
    )
)
async def fail_job(
    request: Request,
    job_id: UUID,
    failure: JobFailRequest
) -> JobInfo:

    if not failure.error_message.strip():

        raise HTTPException(
            status_code=422,
            detail="Error message cannot be blank"
        )

    return await (
        request.app.state.executions.fail(
            job_id,
            failure.error_message
        )
    )
