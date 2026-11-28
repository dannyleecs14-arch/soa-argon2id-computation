import logging

from contextlib import asynccontextmanager
from uuid import UUID

import httpx

from fastapi import FastAPI, Query, Request, Response, HTTPException
from fastapi.responses import JSONResponse

from common.config import (
    APP_VERSION,
    HOST,
    RESOURCE_MANAGER_PORT,
    REGISTRY_URL
)

from common.models import (
    HealthResponse,
    ErrorResponse,
    ServiceInfo
)

from common.registry_client import RegistryClient

from services.resource_manager.manager import (
    ResourceManager,
    ResourceManagerError,
    InsufficientResourcesError,
    DuplicateAllocationError,
    AllocationNotFoundError
)

from services.resource_manager.models import (
    AllocationRequest,
    AllocationRecord,
    ResourceStatus,
    AvailabilityResponse,
    SystemStatus
)

from services.resource_manager.monitor import get_system_status


# Service Configuration
SERVICE_NAME = "ResourceManager"
SERVICE_URL = f"http://{HOST}:{RESOURCE_MANAGER_PORT}/"


# Logger
logger = logging.getLogger("uvicorn.error")


# Application Lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.manager = ResourceManager()

    registry = RegistryClient(REGISTRY_URL)

    service = ServiceInfo(
        name=SERVICE_NAME,
        url=SERVICE_URL,
        version=APP_VERSION,
        description="Computing Resource Management Service"
    )

    try:

        # Register Service
        record = await registry.register(service)

        app.state.service_id = record.id

        logger.info(
            "%s registered successfully: ID=%s",
            SERVICE_NAME,
            record.id
        )

        try:

            yield

        finally:

            # Unregister Service
            try:

                await registry.unregister(record.id)

                logger.info(
                    "%s unregistered successfully: ID=%s",
                    SERVICE_NAME,
                    record.id
                )

            except httpx.HTTPError as error:

                logger.warning(
                    "Failed to unregister %s: %s",
                    SERVICE_NAME,
                    error
                )

    except httpx.HTTPError:

        logger.exception(
            "%s failed to communicate with ServiceRegistry",
            SERVICE_NAME
        )

        raise

    finally:

        # Close Registry Client
        await registry.close()


# Application
app = FastAPI(
    title="Resource Manager",
    version=APP_VERSION,
    description=(
        "SOA Computing Resource Management "
        "and Monitoring"
    ),
    lifespan=lifespan
)


# API Tags
TAG_SYSTEM = "System"
TAG_RESOURCES = "Resources"
TAG_ALLOCATIONS = "Allocations"


# Error Configuration
ERROR_MAP = {

    AllocationNotFoundError: (
        404,
        "Allocation not found"
    ),

    DuplicateAllocationError: (
        409,
        "Job already has an allocation"
    ),

    InsufficientResourcesError: (
        503,
        "Insufficient computing resources"
    )

}


# OpenAPI Error Responses
def error_responses(*exceptions):

    return {
        ERROR_MAP[exception][0]: {
            "model": ErrorResponse,
            "description": ERROR_MAP[exception][1]
        }
        for exception in exceptions
    }


# Global Exception Handler
@app.exception_handler(ResourceManagerError)
async def handle_resource_error(
    request: Request,
    error: ResourceManagerError
) -> JSONResponse:

    status_code, _ = ERROR_MAP.get(
        type(error),
        (500, "Internal resource manager error")
    )

    if status_code == 500:

        logger.error(
            "Internal resource manager error: %s",
            error
        )

    detail = (
        str(error)
        if status_code != 500
        else "Internal resource manager error"
    )

    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(
            detail=detail
        ).model_dump()
    )


# Health Check
@app.get(
    "/health",
    tags=[TAG_SYSTEM]
)
def health_check() -> HealthResponse:

    return HealthResponse(
        service=SERVICE_NAME,
        status="UP"
    )


# Physical System Status
@app.get(
    "/system",
    tags=[TAG_SYSTEM]
)
def system_status() -> SystemStatus:

    return get_system_status()


# Resource Status
@app.get(
    "/resources",
    tags=[TAG_RESOURCES]
)
def resource_status(
    request: Request
) -> ResourceStatus:

    return request.app.state.manager.get_status()


# Resource Availability
@app.get(
    "/resources/availability",
    tags=[TAG_RESOURCES]
)
def check_availability(
    request: Request,
    workers: int = Query(
        default=1,
        ge=1,
        description="Required computation workers"
    ),
    cpu_threads: int | None = Query(
        default=None,
        ge=1,
        description=(
            "Required CPU threads; "
            "defaults to the requested worker count"
        )
    ),
    memory_bytes: int | None = Query(
        default=None,
        ge=1,
        description=(
            "Required memory in bytes; "
            "defaults to 64 MiB per worker"
        )
    )
) -> AvailabilityResponse:

    if cpu_threads is not None and cpu_threads < workers:
        raise HTTPException(
            status_code=422,
            detail="Requested CPU threads cannot be less than workers"
        )

    return request.app.state.manager.check_availability(
        workers=workers,
        cpu_threads=cpu_threads,
        memory_bytes=memory_bytes
    )


# Allocate Resources
@app.post(
    "/allocations",
    tags=[TAG_ALLOCATIONS],
    status_code=201,
    responses=error_responses(
        DuplicateAllocationError,
        InsufficientResourcesError
    )
)
def allocate_resources(
    request: Request,
    allocation: AllocationRequest
) -> AllocationRecord:

    return request.app.state.manager.allocate(
        allocation
    )


# List Allocations
@app.get(
    "/allocations",
    tags=[TAG_ALLOCATIONS]
)
def list_allocations(
    request: Request
) -> list[AllocationRecord]:

    return request.app.state.manager.list_allocations()


# Get Allocation
@app.get(
    "/allocations/{allocation_id}",
    tags=[TAG_ALLOCATIONS],
    responses=error_responses(
        AllocationNotFoundError
    )
)
def get_allocation(
    request: Request,
    allocation_id: UUID
) -> AllocationRecord:

    return request.app.state.manager.get_allocation(
        allocation_id
    )


# Release Resources
@app.delete(
    "/allocations/{allocation_id}",
    tags=[TAG_ALLOCATIONS],
    status_code=204,
    response_class=Response,
    responses=error_responses(
        AllocationNotFoundError
    )
)
def release_resources(
    request: Request,
    allocation_id: UUID
) -> Response:

    request.app.state.manager.release(
        allocation_id
    )

    return Response(status_code=204)
