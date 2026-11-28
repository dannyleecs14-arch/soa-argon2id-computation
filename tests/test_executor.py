
import math
import threading

from types import SimpleNamespace

import psutil
import pytest

from argon2 import PasswordHasher, extract_parameters

from pydantic import ValidationError

from engines.argon2_engine import (
    Argon2Engine,
    EngineError,
    HashComputationError
)

from engines.executor import (
    BatchExecutor,
    BatchExecutionError,
    InsufficientComputeResourcesError
)

from engines.models import (
    Argon2Config,
    HashInput,
    HashResult,
    BatchRequest,
    BatchMetrics,
    BatchResult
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
def records() -> list[HashInput]:

    return [
        HashInput(
            record_id=f"record-{index:06d}",
            password=f"SyntheticPassword-{index:06d}"
        )
        for index in range(16)
    ]


@pytest.fixture
def request_data(config, records) -> BatchRequest:

    return BatchRequest(
        config=config,
        records=records
    )


@pytest.fixture
def executor() -> BatchExecutor:

    return BatchExecutor()


@pytest.fixture
def batch_result(
    executor,
    request_data
) -> BatchResult:

    return executor.execute(
        request_data,
        workers=2
    )


# ============================================================
# Basic Execution Tests
# ============================================================

def test_executor_creation(executor):

    assert isinstance(executor, BatchExecutor)


def test_single_record_execution(
    executor,
    config
):

    record = HashInput(
        record_id="single-record",
        password="SyntheticPassword"
    )

    request = BatchRequest(
        config=config,
        records=[record]
    )

    result = executor.execute(
        request,
        workers=1
    )

    assert isinstance(result, BatchResult)

    assert len(result.results) == 1

    assert result.results[0].record_id == (
        record.record_id
    )

    assert result.metrics.workers == 1

    assert result.metrics.total_records == 1

    engine = Argon2Engine(config)

    assert engine.verify(
        record.password,
        result.results[0].encoded_hash
    ) is True


def test_batch_result_type(batch_result):

    assert isinstance(
        batch_result,
        BatchResult
    )


def test_batch_algorithm(batch_result):

    assert batch_result.algorithm == "argon2id"


def test_batch_config(
    request_data,
    batch_result
):

    assert batch_result.config == (
        request_data.config
    )


def test_batch_result_count(
    request_data,
    batch_result
):

    assert len(batch_result.results) == (
        request_data.total_records
    )


def test_batch_hash_result_types(batch_result):

    assert all(
        isinstance(result, HashResult)
        for result in batch_result.results
    )


# ============================================================
# Parallel Execution Tests
# ============================================================

@pytest.mark.parametrize(
    "workers",
    [1, 2, 4, 8]
)
def test_parallel_execution(
    executor,
    request_data,
    workers
):

    result = executor.execute(
        request_data,
        workers=workers
    )

    assert result.metrics.workers == workers

    assert result.metrics.total_records == (
        request_data.total_records
    )

    assert len(result.results) == (
        request_data.total_records
    )

    verifier = Argon2Engine(
        request_data.config
    )

    for source, output in zip(
        request_data.records,
        result.results,
        strict=True
    ):

        assert output.record_id == (
            source.record_id
        )

        assert verifier.verify(
            source.password,
            output.encoded_hash
        ) is True


def test_worker_count_clamping(
    executor,
    config,
    records
):

    request = BatchRequest(
        config=config,
        records=records[:2]
    )

    result = executor.execute(
        request,
        workers=100
    )

    assert result.metrics.workers == 2

    assert result.metrics.total_records == 2


def test_single_record_worker_clamping(
    executor,
    config,
    records
):

    request = BatchRequest(
        config=config,
        records=records[:1]
    )

    result = executor.execute(
        request,
        workers=8
    )

    assert result.metrics.workers == 1


# ============================================================
# Result Ordering Tests
# ============================================================

def test_result_order(
    request_data,
    batch_result
):

    expected = [
        record.record_id
        for record in request_data.records
    ]

    actual = [
        result.record_id
        for result in batch_result.results
    ]

    assert actual == expected


def test_reversed_input_order(
    executor,
    config,
    records
):

    reversed_records = list(
        reversed(records)
    )

    request = BatchRequest(
        config=config,
        records=reversed_records
    )

    result = executor.execute(
        request,
        workers=4
    )

    assert [
        item.record_id
        for item in result.results
    ] == [
        item.record_id
        for item in reversed_records
    ]


def test_unique_result_ids(batch_result):

    record_ids = [
        result.record_id
        for result in batch_result.results
    ]

    assert len(record_ids) == len(
        set(record_ids)
    )


# ============================================================
# Hash Verification Tests
# ============================================================

def test_all_hashes_verify(
    request_data,
    batch_result
):

    verifier = PasswordHasher()

    for record, result in zip(
        request_data.records,
        batch_result.results,
        strict=True
    ):

        assert verifier.verify(
            result.encoded_hash,
            record.password
        ) is True


def test_all_hash_parameters(
    config,
    batch_result
):

    for result in batch_result.results:

        parameters = extract_parameters(
            result.encoded_hash
        )

        assert parameters.memory_cost == (
            config.memory_cost
        )

        assert parameters.time_cost == (
            config.time_cost
        )

        assert parameters.parallelism == (
            config.parallelism
        )

        assert parameters.hash_len == (
            config.hash_len
        )

        assert parameters.salt_len == (
            config.salt_len
        )


def test_duplicate_passwords_random_salts(
    executor,
    config
):

    records = [
        HashInput(
            record_id=f"record-{index}",
            password="SameSyntheticPassword"
        )
        for index in range(4)
    ]

    request = BatchRequest(
        config=config,
        records=records
    )

    result = executor.execute(
        request,
        workers=2
    )

    hashes = [
        item.encoded_hash
        for item in result.results
    ]

    salts = [
        item.split("$")[-2]
        for item in hashes
    ]

    assert len(set(hashes)) == 4

    assert len(set(salts)) == 4

    verifier = Argon2Engine(config)

    assert all(
        verifier.verify(
            "SameSyntheticPassword",
            encoded_hash
        )
        for encoded_hash in hashes
    )


# ============================================================
# Worker Validation Tests
# ============================================================

@pytest.mark.parametrize(
    "workers",
    [
        pytest.param(0, id="zero"),
        pytest.param(-1, id="negative"),
        pytest.param(-100, id="large_negative")
    ]
)
def test_invalid_worker_count(
    executor,
    request_data,
    workers
):

    with pytest.raises(
        ValueError,
        match="Workers must be greater than zero"
    ):

        executor.execute(
            request_data,
            workers=workers
        )


@pytest.mark.parametrize(
    "workers",
    [
        pytest.param(1.5, id="float"),
        pytest.param(2.0, id="integer_float"),
        pytest.param("4", id="string"),
        pytest.param(True, id="boolean_true"),
        pytest.param(False, id="boolean_false"),
        pytest.param(None, id="none"),
        pytest.param([], id="list")
    ]
)
def test_invalid_worker_type(
    executor,
    request_data,
    workers
):

    with pytest.raises(
        ValueError,
        match="Workers must be an integer"
    ):

        executor.execute(
            request_data,
            workers=workers
        )


# ============================================================
# Real Hardware Resource Tests
# ============================================================

def test_real_hardware_resources(
    executor,
    request_data
):

    logical_cores = (
        psutil.cpu_count(logical=True)
        or 1
    )

    available_memory = (
        psutil.virtual_memory().available
    )

    assert logical_cores >= 1

    assert available_memory >= (
        request_data.config.memory_cost_bytes * 2
    )

    result = executor.execute(
        request_data,
        workers=1
    )

    assert result.metrics.total_records == (
        request_data.total_records
    )


# ============================================================
# Controlled Resource Boundary Tests
# ============================================================

def test_insufficient_cpu_resources(
    executor,
    request_data,
    monkeypatch
):

    monkeypatch.setattr(
        psutil,
        "cpu_count",
        lambda logical=True: 2
    )

    with pytest.raises(
        InsufficientComputeResourcesError,
        match="Required CPU threads"
    ):

        executor.execute(
            request_data,
            workers=4
        )


def test_cpu_parallelism_limit(
    executor,
    request_data,
    monkeypatch
):

    request_data.config.parallelism = 2

    monkeypatch.setattr(
        psutil,
        "cpu_count",
        lambda logical=True: 4
    )

    with pytest.raises(
        InsufficientComputeResourcesError,
        match="Required CPU threads"
    ):

        executor.execute(
            request_data,
            workers=3
        )


def test_cpu_exact_boundary(
    executor,
    request_data,
    monkeypatch
):

    monkeypatch.setattr(
        psutil,
        "cpu_count",
        lambda logical=True: 2
    )

    result = executor.execute(
        request_data,
        workers=2
    )

    assert result.metrics.workers == 2


@pytest.mark.parametrize(
    "cpu_count",
    [
        pytest.param(None, id="none"),
        pytest.param(0, id="zero")
    ]
)
def test_cpu_count_fallback(
    executor,
    request_data,
    monkeypatch,
    cpu_count
):

    monkeypatch.setattr(
        psutil,
        "cpu_count",
        lambda logical=True: cpu_count
    )

    with pytest.raises(
        InsufficientComputeResourcesError,
        match="Required CPU threads"
    ):

        executor.execute(
            request_data,
            workers=2
        )


def test_insufficient_memory_resources(
    executor,
    request_data,
    monkeypatch
):

    monkeypatch.setattr(
        psutil,
        "cpu_count",
        lambda logical=True: 8
    )

    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(
            available=16 * 1024 * 1024
        )
    )

    with pytest.raises(
        InsufficientComputeResourcesError,
        match="Required memory"
    ):

        executor.execute(
            request_data,
            workers=2
        )


def test_memory_exact_boundary(
    executor,
    request_data,
    monkeypatch
):

    required_memory = (
        request_data.config.memory_cost_bytes * 2
    )

    monkeypatch.setattr(
        psutil,
        "cpu_count",
        lambda logical=True: 8
    )

    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(
            available=required_memory * 2
        )
    )

    result = executor.execute(
        request_data,
        workers=2
    )

    assert result.metrics.workers == 2


def test_memory_one_byte_below_boundary(
    executor,
    request_data,
    monkeypatch
):

    required_memory = (
        request_data.config.memory_cost_bytes * 2
    )

    monkeypatch.setattr(
        psutil,
        "cpu_count",
        lambda logical=True: 8
    )

    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(
            available=required_memory * 2 - 1
        )
    )

    with pytest.raises(
        InsufficientComputeResourcesError,
        match="Required memory"
    ):

        executor.execute(
            request_data,
            workers=2
        )


# ============================================================
# Batch Metrics Tests
# ============================================================

def test_metrics_type(batch_result):

    assert isinstance(
        batch_result.metrics,
        BatchMetrics
    )


def test_metrics_total_records(batch_result):

    assert batch_result.metrics.total_records == (
        len(batch_result.results)
    )


def test_metrics_duration(batch_result):

    assert math.isfinite(
        batch_result.metrics.duration_seconds
    )

    assert (
        batch_result.metrics.duration_seconds > 0
    )


def test_individual_hash_durations(batch_result):

    for result in batch_result.results:

        assert math.isfinite(
            result.duration_seconds
        )

        assert result.duration_seconds >= 0


def test_metrics_total_hash_duration(
    batch_result
):

    expected = sum(
        result.duration_seconds
        for result in batch_result.results
    )

    assert (
        batch_result.metrics.total_hash_duration_seconds
        == pytest.approx(expected)
    )


def test_metrics_throughput(batch_result):

    metrics = batch_result.metrics

    expected = round(
        metrics.total_records
        / metrics.duration_seconds,
        4
    )

    assert metrics.throughput == expected


def test_metrics_average_hash_duration(
    batch_result
):

    metrics = batch_result.metrics

    expected = round(
        metrics.total_hash_duration_seconds
        / metrics.total_records,
        6
    )

    assert (
        metrics.average_hash_duration_seconds
        == expected
    )


# ============================================================
# Input Snapshot Tests
# ============================================================

def test_input_not_modified(
    executor,
    request_data
):

    original = request_data.model_dump(
        round_trip=True
    )

    executor.execute(
        request_data,
        workers=2
    )

    assert request_data.model_dump(
        round_trip=True
    ) == original


def test_config_snapshot_isolation(
    executor,
    request_data
):

    result = executor.execute(
        request_data,
        workers=2
    )

    original_memory = result.config.memory_cost

    request_data.config.memory_cost = 32768

    assert result.config.memory_cost == (
        original_memory
    )


def test_revalidate_duplicate_record_ids(
    executor,
    request_data
):

    request_data.records.append(
        request_data.records[0].model_copy(
            deep=True
        )
    )

    with pytest.raises(
        ValidationError,
        match="Duplicate record IDs"
    ):

        executor.execute(
            request_data,
            workers=2
        )


def test_revalidate_empty_records(
    executor,
    request_data
):

    request_data.records.clear()

    with pytest.raises(ValidationError):

        executor.execute(
            request_data,
            workers=2
        )


# ============================================================
# Executor Resource Cleanup Tests
# ============================================================

def test_worker_threads_cleanup(
    executor,
    request_data
):

    before = {
        thread
        for thread in threading.enumerate()
        if thread.name.startswith(
            "argon2-worker"
        )
    }

    executor.execute(
        request_data,
        workers=4
    )

    after = {
        thread
        for thread in threading.enumerate()
        if thread.name.startswith(
            "argon2-worker"
        )
    }

    assert not (after - before)


def test_executor_reuse(
    executor,
    request_data
):

    first = executor.execute(
        request_data,
        workers=2
    )

    second = executor.execute(
        request_data,
        workers=4
    )

    assert first.metrics.workers == 2

    assert second.metrics.workers == 4

    assert first.metrics.total_records == (
        second.metrics.total_records
    )

    verifier = Argon2Engine(
        request_data.config
    )

    for record, first_result, second_result in zip(
        request_data.records,
        first.results,
        second.results,
        strict=True
    ):

        assert verifier.verify(
            record.password,
            first_result.encoded_hash
        ) is True

        assert verifier.verify(
            record.password,
            second_result.encoded_hash
        ) is True


def test_executor_reuse_different_config(
    executor,
    request_data
):

    first = executor.execute(
        request_data,
        workers=2
    )

    request_data.config.time_cost = 2

    second = executor.execute(
        request_data,
        workers=2
    )

    assert first.config.time_cost == 1

    assert second.config.time_cost == 2

    assert all(
        extract_parameters(
            result.encoded_hash
        ).time_cost == 1
        for result in first.results
    )

    assert all(
        extract_parameters(
            result.encoded_hash
        ).time_cost == 2
        for result in second.results
    )


# ============================================================
# Exception Handling Tests
# ============================================================

def test_batch_execution_error(
    executor,
    request_data,
    monkeypatch
):

    def failing_hash(self, record):

        raise HashComputationError(
            "Controlled calculation failure"
        )

    with monkeypatch.context() as patch:

        patch.setattr(
            Argon2Engine,
            "hash_record",
            failing_hash
        )

        with pytest.raises(
            BatchExecutionError,
            match="Batch computation failed"
        ) as error:

            executor.execute(
                request_data,
                workers=2
            )

        assert isinstance(
            error.value.__cause__,
            HashComputationError
        )


def test_executor_recovery_after_failure(
    executor,
    request_data,
    monkeypatch
):

    def failing_hash(self, record):

        raise HashComputationError(
            "Controlled calculation failure"
        )

    before = {
        thread
        for thread in threading.enumerate()
        if thread.name.startswith(
            "argon2-worker"
        )
    }

    with monkeypatch.context() as patch:

        patch.setattr(
            Argon2Engine,
            "hash_record",
            failing_hash
        )

        with pytest.raises(BatchExecutionError):

            executor.execute(
                request_data,
                workers=2
            )

    after = {
        thread
        for thread in threading.enumerate()
        if thread.name.startswith(
            "argon2-worker"
        )
    }

    assert not (after - before)

    result = executor.execute(
        request_data,
        workers=2
    )

    assert result.metrics.total_records == (
        request_data.total_records
    )

    verifier = Argon2Engine(
        request_data.config
    )

    for record, output in zip(
        request_data.records,
        result.results,
        strict=True
    ):

        assert verifier.verify(
            record.password,
            output.encoded_hash
        ) is True


@pytest.mark.parametrize(
    "exception_class",
    [
        BatchExecutionError,
        InsufficientComputeResourcesError
    ]
)
def test_exception_hierarchy(exception_class):

    assert issubclass(
        exception_class,
        EngineError
    )


# ============================================================
# Serialization Tests
# ============================================================

def test_batch_result_json_roundtrip(
    batch_result
):

    serialized = batch_result.model_dump_json(
        round_trip=True
    )

    restored = BatchResult.model_validate_json(
        serialized
    )

    assert restored == batch_result


def test_batch_result_computed_fields(
    batch_result
):

    serialized = batch_result.model_dump()

    metrics = serialized["metrics"]

    assert metrics["throughput"] == (
        batch_result.metrics.throughput
    )

    assert metrics[
        "average_hash_duration_seconds"
    ] == (
        batch_result.metrics
        .average_hash_duration_seconds
    )


def test_batch_result_no_plaintext(
    request_data,
    batch_result
):

    serialized = batch_result.model_dump_json()

    for record in request_data.records:

        assert record.password not in serialized

    for result in batch_result.model_dump()["results"]:

        assert "password" not in result
