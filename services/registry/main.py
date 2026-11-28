import sqlite3

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response, Query

from common.config import APP_VERSION

from common.models import (
    ServiceInfo,
    ServiceRecord,
    HealthResponse,
    ErrorResponse,
    RegistrationResponse
)

from services.registry import database as db


# Application Lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_database()
    yield


# Application
app = FastAPI(
    title="Service Registry",
    version=APP_VERSION,
    description="SOA Service Registration and Discovery",
    lifespan=lifespan
)


# API Tags
TAG_SYSTEM = "System"
TAG_REGISTRY = "Service Registry"
TAG_DISCOVERY = "Service Discovery"


# Common Error Responses
NOT_FOUND = {
    404: {
        "model": ErrorResponse,
        "description": "Service not found"
    }
}

CONFLICT = {
    409: {
        "model": ErrorResponse,
        "description": "Service already exists"
    }
}


# Common Error Handling
def service_not_found(service_id: int) -> HTTPException:
    return HTTPException(
        status_code=404,
        detail=f"Service ID {service_id} not found"
    )


def handle_integrity_error(error: sqlite3.IntegrityError):
    if error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_UNIQUE:
        raise HTTPException(
            status_code=409,
            detail="Service with the same name, version and URL already exists"
        ) from error

    raise error


# Health Check
@app.get(
    "/health",
    tags=[TAG_SYSTEM]
)
def health_check() -> HealthResponse:
    return HealthResponse(
        service="ServiceRegistry",
        status="UP"
    )


# List Services
@app.get(
    "/services",
    tags=[TAG_REGISTRY]
)
def list_services() -> list[ServiceRecord]:
    return db.list_services()


# Register Service
@app.post(
    "/services",
    tags=[TAG_REGISTRY],
    status_code=201,
    responses=CONFLICT
)
def register_service(
    service: ServiceInfo
) -> RegistrationResponse:

    try:
        record = db.create_service(service)

    except sqlite3.IntegrityError as error:
        handle_integrity_error(error)

    return RegistrationResponse(
        message="Service registered successfully",
        service=record
    )


# Get Service by ID
@app.get(
    "/services/{service_id}",
    tags=[TAG_REGISTRY],
    responses=NOT_FOUND
)
def get_service(service_id: int) -> ServiceRecord:

    record = db.get_service(service_id)

    if record is None:
        raise service_not_found(service_id)

    return record


# Update Service
@app.put(
    "/services/{service_id}",
    tags=[TAG_REGISTRY],
    responses={
        **NOT_FOUND,
        **CONFLICT
    }
)
def update_service(
    service_id: int,
    service: ServiceInfo
) -> ServiceRecord:

    try:
        record = db.update_service(
            service_id,
            service
        )

    except sqlite3.IntegrityError as error:
        handle_integrity_error(error)

    if record is None:
        raise service_not_found(service_id)

    return record


# Delete Service
@app.delete(
    "/services/{service_id}",
    tags=[TAG_REGISTRY],
    status_code=204,
    response_class=Response,
    responses=NOT_FOUND
)
def delete_service(service_id: int) -> Response:

    deleted = db.delete_service(service_id)

    if not deleted:
        raise service_not_found(service_id)

    return Response(status_code=204)


# Discover Services
@app.get(
    "/discover",
    tags=[TAG_DISCOVERY]
)
def discover_services(
    name: str = Query(min_length=1),
    version: str | None = Query(
        default=None,
        min_length=1
    )
) -> list[ServiceRecord]:

    return db.discover_services(
        name=name,
        version=version
    )