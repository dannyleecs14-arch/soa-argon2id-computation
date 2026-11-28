from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator
)


# Engine Resource Limits
MAX_BATCH_SIZE = 10_000
MAX_PASSWORD_LENGTH = 1024
MIN_MEMORY_COST = 8 * 1024
MAX_MEMORY_COST = 256 * 1024


# Common Engine Model
class EngineModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True
    )


# Argon2 Configuration
class Argon2Config(EngineModel):

    time_cost: int = Field(
        default=3,
        ge=1,
        le=10,
        strict=True
    )

    memory_cost: int = Field(
        default=64 * 1024,
        ge=MIN_MEMORY_COST,
        le=MAX_MEMORY_COST,
        strict=True
    )

    parallelism: int = Field(
        default=1,
        ge=1,
        le=4,
        strict=True
    )

    hash_len: int = Field(
        default=32,
        ge=16,
        le=64,
        strict=True
    )

    salt_len: int = Field(
        default=16,
        ge=16,
        le=32,
        strict=True
    )

    @property
    def memory_cost_bytes(self) -> int:
        return self.memory_cost * 1024


# Single Hash Input
class HashInput(EngineModel):

    record_id: str = Field(
        min_length=1,
        max_length=128,
        strict=True
    )

    password: str = Field(
        min_length=1,
        max_length=MAX_PASSWORD_LENGTH,
        strict=True,
        repr=False
    )


# Single Hash Result
class HashResult(EngineModel):

    record_id: str

    encoded_hash: str = Field(
        pattern=r"^\$argon2id\$"
    )

    duration_seconds: float = Field(
        ge=0,
        allow_inf_nan=False
    )


# Batch Computation Request
class BatchRequest(EngineModel):

    config: Argon2Config = Field(
        default_factory=Argon2Config
    )

    records: list[HashInput] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE
    )

    # Prevent Duplicate Record IDs
    @model_validator(mode="after")
    def validate_record_ids(self) -> Self:

        record_ids = [
            record.record_id
            for record in self.records
        ]

        if len(record_ids) != len(set(record_ids)):
            raise ValueError(
                "Duplicate record IDs are not allowed"
            )

        return self

    @property
    def total_records(self) -> int:
        return len(self.records)


# Batch Computation Metrics
class BatchMetrics(EngineModel):

    workers: int = Field(
        ge=1,
        strict=True
    )

    total_records: int = Field(
        ge=1,
        le=MAX_BATCH_SIZE,
        strict=True
    )

    duration_seconds: float = Field(
        gt=0,
        allow_inf_nan=False
    )

    total_hash_duration_seconds: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    @computed_field
    @property
    def throughput(self) -> float:

        return round(
            self.total_records
            / self.duration_seconds,
            4
        )

    @computed_field
    @property
    def average_hash_duration_seconds(self) -> float:

        return round(
            self.total_hash_duration_seconds
            / self.total_records,
            6
        )


# Complete Batch Computation Result
class BatchResult(EngineModel):

    algorithm: Literal["argon2id"] = "argon2id"

    config: Argon2Config

    results: list[HashResult] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE
    )

    metrics: BatchMetrics

    # Validate Result Consistency
    @model_validator(mode="after")
    def validate_results(self) -> Self:

        if len(self.results) != self.metrics.total_records:
            raise ValueError(
                "Result count does not match metrics"
            )

        record_ids = [
            result.record_id
            for result in self.results
        ]

        if len(record_ids) != len(set(record_ids)):
            raise ValueError(
                "Duplicate result record IDs"
            )

        return self