
import math

import pytest

from argon2 import PasswordHasher, extract_parameters
from argon2.low_level import Type, ARGON2_VERSION

from engines.argon2_engine import (
    Argon2Engine,
    EngineError,
    HashComputationError,
    HashVerificationError
)

from engines.models import (
    Argon2Config,
    HashInput,
    HashResult,
    MAX_PASSWORD_LENGTH
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def config() -> Argon2Config:

    return Argon2Config(
        time_cost=1,
        memory_cost=8192,
        parallelism=1,
        hash_len=32,
        salt_len=16
    )


@pytest.fixture
def engine(config) -> Argon2Engine:

    return Argon2Engine(config)


@pytest.fixture
def record() -> HashInput:

    return HashInput(
        record_id="record-000001",
        password="SyntheticPassword-123"
    )


@pytest.fixture
def result(engine, record) -> HashResult:

    return engine.hash_record(record)


# ============================================================
# Engine Configuration Tests
# ============================================================

def test_default_engine_config():

    engine = Argon2Engine()

    assert engine.config == Argon2Config()


def test_custom_engine_config(engine, config):

    assert engine.config == config


def test_constructor_config_isolation(config):

    engine = Argon2Engine(config)

    original_memory_cost = config.memory_cost

    config.memory_cost = 32768

    assert (
        engine.config.memory_cost
        == original_memory_cost
    )


def test_returned_config_isolation(engine):

    original_memory_cost = engine.config.memory_cost

    copied_config = engine.config

    copied_config.memory_cost = 32768

    assert (
        engine.config.memory_cost
        == original_memory_cost
    )


# ============================================================
# Basic Hash Tests
# ============================================================

def test_hash_result_type(result):

    assert isinstance(result, HashResult)


def test_hash_record_id(record, result):

    assert result.record_id == record.record_id


def test_hash_is_not_empty(result):

    assert isinstance(result.encoded_hash, str)

    assert result.encoded_hash


def test_hash_algorithm(result):

    assert result.encoded_hash.startswith(
        "$argon2id$"
    )

    parameters = extract_parameters(
        result.encoded_hash
    )

    assert parameters.type == Type.ID


def test_hash_version(result):

    parameters = extract_parameters(
        result.encoded_hash
    )

    assert parameters.version == ARGON2_VERSION

    assert parameters.version == 19


def test_hash_is_not_plaintext(record, result):

    assert result.encoded_hash != record.password

    assert record.password not in result.encoded_hash


def test_hash_duration(result):

    assert math.isfinite(
        result.duration_seconds
    )

    assert result.duration_seconds >= 0


# ============================================================
# Parameter Verification Tests
# ============================================================

@pytest.mark.parametrize(
    "field",
    [
        "memory_cost",
        "time_cost",
        "parallelism",
        "hash_len",
        "salt_len"
    ]
)
def test_hash_parameters(config, result, field):

    parameters = extract_parameters(
        result.encoded_hash
    )

    assert getattr(
        parameters,
        field
    ) == getattr(
        config,
        field
    )


@pytest.mark.parametrize(
    "memory_cost,time_cost,parallelism",
    [
        pytest.param(
            8192, 1, 1,
            id="8mib-t1-p1"
        ),
        pytest.param(
            8192, 2, 1,
            id="8mib-t2-p1"
        ),
        pytest.param(
            8192, 1, 2,
            id="8mib-t1-p2"
        ),
        pytest.param(
            32768, 1, 1,
            id="32mib-t1-p1"
        )
    ]
)
def test_custom_hash_configuration(
    record,
    memory_cost,
    time_cost,
    parallelism
):

    config = Argon2Config(
        memory_cost=memory_cost,
        time_cost=time_cost,
        parallelism=parallelism,
        hash_len=32,
        salt_len=16
    )

    engine = Argon2Engine(config)

    result = engine.hash_record(record)

    parameters = extract_parameters(
        result.encoded_hash
    )

    assert parameters.memory_cost == memory_cost

    assert parameters.time_cost == time_cost

    assert parameters.parallelism == parallelism

    assert engine.verify(
        record.password,
        result.encoded_hash
    ) is True


# ============================================================
# Password Verification Tests
# ============================================================

def test_verify_correct_password(
    engine,
    record,
    result
):

    assert engine.verify(
        record.password,
        result.encoded_hash
    ) is True


def test_verify_wrong_password(
    engine,
    result
):

    assert engine.verify(
        "IncorrectPassword",
        result.encoded_hash
    ) is False


def test_verify_empty_password(
    engine,
    result
):

    assert engine.verify(
        "",
        result.encoded_hash
    ) is False


@pytest.mark.parametrize(
    "invalid_hash",
    [
        pytest.param(
            "",
            id="empty_hash"
        ),
        pytest.param(
            "not-a-valid-hash",
            id="invalid_hash"
        ),
        pytest.param(
            "$argon2id$",
            id="incomplete_hash"
        ),
        pytest.param(
            "$unknown$v=19$m=8192,t=1,p=1",
            id="unknown_algorithm"
        )
    ]
)
def test_verify_invalid_hash(
    engine,
    record,
    invalid_hash
):

    with pytest.raises(
        HashVerificationError,
        match="Invalid encoded hash"
    ):

        engine.verify(
            record.password,
            invalid_hash
        )


def test_verify_tampered_hash(
    engine,
    record,
    result
):

    parts = result.encoded_hash.split("$")

    digest = parts[-1]

    replacement = (
        "B"
        if digest[0] == "A"
        else "A"
    )

    parts[-1] = replacement + digest[1:]

    tampered_hash = "$".join(parts)

    assert tampered_hash != result.encoded_hash

    assert engine.verify(
        record.password,
        tampered_hash
    ) is False


# ============================================================
# Hash Security Policy Tests
# ============================================================

def test_reject_oversized_hash(
    engine,
    record
):

    oversized_hash = "A" * 1025

    with pytest.raises(
        HashVerificationError,
        match="Encoded hash exceeds maximum length"
    ):

        engine.verify(
            record.password,
            oversized_hash
        )


@pytest.mark.parametrize(
    "argon2_type",
    [
        pytest.param(
            Type.I,
            id="argon2i"
        ),
        pytest.param(
            Type.D,
            id="argon2d"
        )
    ]
)
def test_reject_unsupported_algorithm(
    engine,
    config,
    record,
    argon2_type
):

    external_hasher = PasswordHasher(
        time_cost=config.time_cost,
        memory_cost=config.memory_cost,
        parallelism=config.parallelism,
        hash_len=config.hash_len,
        salt_len=config.salt_len,
        type=argon2_type
    )

    encoded_hash = external_hasher.hash(
        record.password
    )

    with pytest.raises(
        HashVerificationError,
        match="Only Argon2id hashes are supported"
    ):

        engine.verify(
            record.password,
            encoded_hash
        )


def test_reject_unsupported_version(
    engine,
    record,
    result
):

    modified_hash = result.encoded_hash.replace(
        "$v=19$",
        "$v=16$",
        1
    )

    assert modified_hash != result.encoded_hash

    with pytest.raises(
        HashVerificationError,
        match="Unsupported Argon2 version"
    ):

        engine.verify(
            record.password,
            modified_hash
        )


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param(
            "memory_cost", 16384,
            id="memory_cost_mismatch"
        ),
        pytest.param(
            "time_cost", 2,
            id="time_cost_mismatch"
        ),
        pytest.param(
            "parallelism", 2,
            id="parallelism_mismatch"
        ),
        pytest.param(
            "hash_len", 64,
            id="hash_length_mismatch"
        ),
        pytest.param(
            "salt_len", 32,
            id="salt_length_mismatch"
        )
    ]
)
def test_reject_mismatched_parameters(
    engine,
    config,
    record,
    field,
    value
):

    external_config = config.model_dump()

    external_config[field] = value

    external_hasher = PasswordHasher(
        **external_config,
        type=Type.ID
    )

    encoded_hash = external_hasher.hash(
        record.password
    )

    assert external_hasher.verify(
        encoded_hash,
        record.password
    ) is True

    with pytest.raises(
        HashVerificationError,
        match="Hash parameters do not match"
    ):

        engine.verify(
            record.password,
            encoded_hash
        )


# ============================================================
# Password Compatibility Tests
# ============================================================

@pytest.mark.parametrize(
    "password",
    [
        pytest.param(
            "A",
            id="single_character"
        ),
        pytest.param(
            "SyntheticPassword123",
            id="ascii_password"
        ),
        pytest.param(
            "!@#$%^&*()_+-=[]{}",
            id="special_characters"
        ),
        pytest.param(
            "測試密碼-Argon2",
            id="unicode_chinese"
        ),
        pytest.param(
            "Password-🔐-123",
            id="unicode_emoji"
        ),
        pytest.param(
            "A" * MAX_PASSWORD_LENGTH,
            id="maximum_length"
        )
    ]
)
def test_password_compatibility(
    engine,
    password
):

    record = HashInput(
        record_id="compatibility-test",
        password=password
    )

    result = engine.hash_record(record)

    assert engine.verify(
        password,
        result.encoded_hash
    ) is True


# ============================================================
# Random Salt Tests
# ============================================================

def test_same_password_different_salts(
    engine,
    record
):

    first = engine.hash_record(record)

    second = engine.hash_record(record)

    first_salt = first.encoded_hash.split("$")[-2]

    second_salt = second.encoded_hash.split("$")[-2]

    assert first_salt != second_salt

    assert first.encoded_hash != second.encoded_hash


def test_same_password_hashes_both_verify(
    engine,
    record
):

    first = engine.hash_record(record)

    second = engine.hash_record(record)

    assert engine.verify(
        record.password,
        first.encoded_hash
    ) is True

    assert engine.verify(
        record.password,
        second.encoded_hash
    ) is True


def test_different_passwords(engine):

    first_record = HashInput(
        record_id="record-000001",
        password="SyntheticPassword-A"
    )

    second_record = HashInput(
        record_id="record-000002",
        password="SyntheticPassword-B"
    )

    first = engine.hash_record(first_record)

    second = engine.hash_record(second_record)

    assert first.encoded_hash != second.encoded_hash

    assert engine.verify(
        first_record.password,
        second.encoded_hash
    ) is False

    assert engine.verify(
        second_record.password,
        first.encoded_hash
    ) is False


# ============================================================
# Independent API Verification Tests
# ============================================================

def test_independent_argon2_verification(
    record,
    result
):

    verifier = PasswordHasher()

    assert verifier.verify(
        result.encoded_hash,
        record.password
    ) is True


def test_verify_external_argon2_hash(
    engine,
    config,
    record
):

    hasher = PasswordHasher(
        **config.model_dump(),
        type=Type.ID
    )

    encoded_hash = hasher.hash(
        record.password
    )

    assert engine.verify(
        record.password,
        encoded_hash
    ) is True


# ============================================================
# Serialization Tests
# ============================================================

def test_hash_result_json_roundtrip(result):

    restored = HashResult.model_validate_json(
        result.model_dump_json(
            round_trip=True
        )
    )

    assert restored == result


def test_hash_result_json_no_plaintext(
    record,
    result
):

    data = result.model_dump()

    assert "password" not in data

    assert record.password not in (
        result.model_dump_json()
    )


# ============================================================
# Exception Hierarchy Tests
# ============================================================

@pytest.mark.parametrize(
    "exception_class",
    [
        HashComputationError,
        HashVerificationError
    ]
)
def test_engine_exception_hierarchy(
    exception_class
):

    assert issubclass(
        exception_class,
        EngineError
    )
