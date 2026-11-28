import pytest

from pydantic import ValidationError

from engines.models import (
    Argon2Config,
    HashInput,
    BatchRequest,
    BatchMetrics,
    MAX_BATCH_SIZE,
    MAX_PASSWORD_LENGTH
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def config() -> Argon2Config:

    return Argon2Config(
        time_cost=3,
        memory_cost=8192,
        parallelism=1,
        hash_len=32,
        salt_len=16
    )


@pytest.fixture
def records() -> list[HashInput]:

    return [
        HashInput(
            record_id=f"record-{index:06d}",
            password=f"SyntheticPassword-{index}"
        )
        for index in range(1, 4)
    ]


# ============================================================
# Argon2Config Tests
# ============================================================

def test_default_config():

    config = Argon2Config()

    assert config.time_cost > 0
    assert config.memory_cost > 0
    assert config.parallelism > 0
    assert config.hash_len > 0
    assert config.salt_len > 0


@pytest.mark.parametrize(
    "memory_mib",
    [8, 32, 64, 128, 256]
)
def test_valid_memory_cost(memory_mib):

    config = Argon2Config(
        memory_cost=memory_mib * 1024
    )

    assert config.memory_cost == memory_mib * 1024

    assert (
        config.memory_cost_bytes
        == memory_mib * 1024 ** 2
    )


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param(
            "time_cost", 0,
            id="zero_time_cost"
        ),
        pytest.param(
            "time_cost", -1,
            id="negative_time_cost"
        ),
        pytest.param(
            "memory_cost", 0,
            id="zero_memory_cost"
        ),
        pytest.param(
            "memory_cost", -8192,
            id="negative_memory_cost"
        ),
        pytest.param(
            "parallelism", 0,
            id="zero_parallelism"
        ),
        pytest.param(
            "parallelism", -1,
            id="negative_parallelism"
        ),
        pytest.param(
            "hash_len", 0,
            id="zero_hash_length"
        ),
        pytest.param(
            "salt_len", 0,
            id="zero_salt_length"
        )
    ]
)
def test_invalid_config(config, field, value):

    data = config.model_dump()
    data[field] = value

    with pytest.raises(ValidationError):

        Argon2Config.model_validate(data)


@pytest.mark.parametrize(
    "field",
    [
        "time_cost",
        "memory_cost",
        "parallelism",
        "hash_len",
        "salt_len"
    ]
)
def test_fractional_config(config, field):

    data = config.model_dump()
    data[field] = 3.5

    with pytest.raises(ValidationError):

        Argon2Config.model_validate(data)


def test_config_json_roundtrip(config):

    restored = Argon2Config.model_validate_json(
        config.model_dump_json()
    )

    assert restored == config


# ============================================================
# HashInput Tests
# ============================================================

def test_valid_hash_input():

    record = HashInput(
        record_id="record-000001",
        password="SyntheticPassword"
    )

    assert record.record_id == "record-000001"

    assert record.password == "SyntheticPassword"


@pytest.mark.parametrize(
    "length",
    [1, 32, MAX_PASSWORD_LENGTH]
)
def test_valid_password_length(length):

    record = HashInput(
        record_id="record-000001",
        password="A" * length
    )

    assert len(record.password) == length


@pytest.mark.parametrize(
    "password",
    [
        pytest.param(
            "",
            id="empty_password"
        ),
        pytest.param(
            "A" * (MAX_PASSWORD_LENGTH + 1),
            id="password_too_long"
        ),
        pytest.param(
            None,
            id="null_password"
        )
    ]
)
def test_invalid_password(password):

    with pytest.raises(ValidationError):

        HashInput(
            record_id="record-000001",
            password=password
        )


@pytest.mark.parametrize(
    "record_id",
    [
        pytest.param(
            "",
            id="empty_record_id"
        ),
        pytest.param(
            None,
            id="null_record_id"
        )
    ]
)
def test_invalid_record_id(record_id):

    with pytest.raises(ValidationError):

        HashInput(
            record_id=record_id,
            password="SyntheticPassword"
        )


def test_unicode_password():

    password = "測試密碼-Argon2-123"

    record = HashInput(
        record_id="unicode-test",
        password=password
    )

    assert record.password == password


def test_hash_input_json_roundtrip(records):

    original = records[0]

    restored = HashInput.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


# ============================================================
# BatchRequest Tests
# ============================================================

def test_valid_batch_request(config, records):

    request = BatchRequest(
        config=config,
        records=records
    )

    assert request.total_records == 3

    assert request.config == config

    assert request.records == records


def test_single_record_batch(config, records):

    request = BatchRequest(
        config=config,
        records=records[:1]
    )

    assert request.total_records == 1


def test_empty_batch(config):

    with pytest.raises(ValidationError):

        BatchRequest(
            config=config,
            records=[]
        )


def test_duplicate_record_id(config):

    records = [
        HashInput(
            record_id="duplicate-id",
            password="Password-A"
        ),
        HashInput(
            record_id="duplicate-id",
            password="Password-B"
        )
    ]

    with pytest.raises(ValidationError):

        BatchRequest(
            config=config,
            records=records
        )


def test_duplicate_password_allowed(config):

    records = [
        HashInput(
            record_id="record-000001",
            password="SamePassword"
        ),
        HashInput(
            record_id="record-000002",
            password="SamePassword"
        )
    ]

    request = BatchRequest(
        config=config,
        records=records
    )

    assert request.total_records == 2


def test_maximum_batch_size(config):

    records = [
        HashInput(
            record_id=f"record-{index:06d}",
            password="SyntheticPassword"
        )
        for index in range(MAX_BATCH_SIZE)
    ]

    request = BatchRequest(
        config=config,
        records=records
    )

    assert request.total_records == MAX_BATCH_SIZE


def test_batch_size_exceeded(config):

    records = [
        HashInput(
            record_id=f"record-{index:06d}",
            password="SyntheticPassword"
        )
        for index in range(MAX_BATCH_SIZE + 1)
    ]

    with pytest.raises(ValidationError):

        BatchRequest(
            config=config,
            records=records
        )


def test_batch_record_order(config, records):

    request = BatchRequest(
        config=config,
        records=records
    )

    assert [
        record.record_id
        for record in request.records
    ] == [
        record.record_id
        for record in records
    ]


def test_batch_json_roundtrip(config, records):

    request = BatchRequest(
        config=config,
        records=records
    )

    restored = BatchRequest.model_validate_json(
        request.model_dump_json()
    )

    assert restored.config == request.config

    assert restored.records == request.records

    assert restored.total_records == 3


# ============================================================
# BatchMetrics Tests
# ============================================================

def test_valid_batch_metrics():

    metrics = BatchMetrics(
        workers=4,
        total_records=100,
        duration_seconds=10.0,
        total_hash_duration_seconds=38.0
    )

    assert metrics.workers == 4
    assert metrics.total_records == 100

    assert metrics.duration_seconds == 10.0

    assert metrics.total_hash_duration_seconds == 38.0


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param(
            "workers", 0,
            id="zero_workers"
        ),
        pytest.param(
            "workers", -1,
            id="negative_workers"
        ),
        pytest.param(
            "total_records", -1,
            id="negative_records"
        ),
        pytest.param(
            "duration_seconds", -1.0,
            id="negative_duration"
        ),
        pytest.param(
            "total_hash_duration_seconds", -1.0,
            id="negative_hash_duration"
        )
    ]
)
def test_invalid_batch_metrics(field, value):

    data = {
        "workers": 4,
        "total_records": 100,
        "duration_seconds": 10.0,
        "total_hash_duration_seconds": 38.0
    }

    data[field] = value

    with pytest.raises(ValidationError):

        BatchMetrics.model_validate(data)


def test_batch_metrics_json_roundtrip():

    metrics = BatchMetrics(
        workers=4,
        total_records=100,
        duration_seconds=10.0,
        total_hash_duration_seconds=38.0
    )

    restored = BatchMetrics.model_validate_json(
        metrics.model_dump_json(
            round_trip=True
        )
    )

    assert restored == metrics

    assert restored.throughput == pytest.approx(
        metrics.throughput
    )

    assert (
        restored.average_hash_duration_seconds
        == pytest.approx(
            metrics.average_hash_duration_seconds
        )
    )

def test_batch_metrics_computed_fields():

    metrics = BatchMetrics(
        workers=4,
        total_records=100,
        duration_seconds=10.0,
        total_hash_duration_seconds=38.0
    )

    data = metrics.model_dump()

    assert data["throughput"] == pytest.approx(
        10.0
    )

    assert data[
        "average_hash_duration_seconds"
    ] == pytest.approx(
        0.38
    )
def test_batch_metrics_extra_field_forbidden():

    data = {
        "workers": 4,
        "total_records": 100,
        "duration_seconds": 10.0,
        "total_hash_duration_seconds": 38.0,
        "unknown_field": 123
    }

    with pytest.raises(ValidationError) as error:

        BatchMetrics.model_validate(data)

    assert any(
        item["type"] == "extra_forbidden"
        for item in error.value.errors()
    )
