from datetime import datetime

from pydantic import BaseModel, HttpUrl, Field

from common.config import APP_VERSION


# Basic Service Information
class ServiceInfo(BaseModel):
    name: str = Field(min_length=1)
    url: HttpUrl
    version: str = Field(
        default=APP_VERSION,
        min_length=1
    )
    description: str = ""


# Stored Service Information
class ServiceRecord(ServiceInfo):
    id: int
    created_at: datetime
    updated_at: datetime


# Health Check Response
class HealthResponse(BaseModel):
    service: str
    status: str
    version: str = APP_VERSION


# Error Response
class ErrorResponse(BaseModel):
    detail: str


# Registration Response
class RegistrationResponse(BaseModel):
    message: str
    service: ServiceRecord