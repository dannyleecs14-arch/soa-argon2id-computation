
import json
import random
import string
import sys

from pathlib import Path

import pytest

from engines.argon2_engine import Argon2Engine
from engines.executor import BatchExecutor

from engines.models import (
    Argon2Config,
    HashInput,
    BatchRequest,
    BatchResult,
    MAX_BATCH_SIZE,
    MAX_PASSWORD_LENGTH
)

from scripts import generate_dataset as dataset_module

from scripts.generate_dataset import (
    DATASET_PRESETS,
    DEFAULT_PASSWORD_LENGTH,
    DEFAULT_SEED,
    PASSWORD_ALPHABET,
    generate_password,
    generate_dataset,
    save_dataset,
    print_summary,
    create_parser,
    main
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def config() -> Argon2Config:

    return Argon2Config(
        memory_cost=8192,
        time_cost=1,
        parallelism=1,
        hash_len=32,
        salt_len=16
    )


@pytest.fixture
def dataset(config) -> BatchRequest:

    return generate_dataset(
        count=10,
        config=config,
        password_length=32,
        seed=42
    )


@pytest.fixture(autouse=True)
def isolated_dataset_directory(
    tmp_path,
    monkeypatch
):

    directory = tmp_path / "datasets"

    monkeypatch.setattr(
        dataset_module,
        "DATASET_DIRECTORY",
        directory
    )

    return directory


# ============================================================
# Default Configuration Tests
# ============================================================

def test_default_password_length():

    assert DEFAULT_PASSWORD_LENGTH == 32


def test_default_seed():

    assert DEFAULT_SEED == 42


def test_password_alphabet():

    expected = (
        string.ascii_letters
        + string.digits
        + string.punctuation
    )

    assert PASSWORD_ALPHABET == expected

    assert len(PASSWORD_ALPHABET) == len(
        set(PASSWORD_ALPHABET)
    )


def test_preset_names():

    assert set(DATASET_PRESETS) == {
        "small",
        "medium",
        "large",
        "stress"
    }


# ============================================================
# Dataset Preset Tests
# ============================================================

@pytest.mark.parametrize(
    "preset,count,memory_mib",
    [
        pytest.param(
            "small", 10, 8,
            id="small"
        ),
        pytest.param(
            "medium", 100, 64,
            id="medium"
        ),
        pytest.param(
            "large", 1000, 256,
            id="large"
        ),
        pytest.param(
            "stress", 3000, 256,
            id="stress"
        )
    ]
)
def test_dataset_presets(
    preset,
    count,
    memory_mib
):

    settings = DATASET_PRESETS[preset]

    assert settings["count"] == count

    assert settings["memory_mib"] == memory_mib

    config = Argon2Config(
        memory_cost=memory_mib * 1024
    )

    dataset = generate_dataset(
        count=count,
        config=config
    )

    assert dataset.total_records == count

    assert dataset.config.memory_cost == (
        memory_mib * 1024
    )

    assert dataset.config.time_cost == 3

    assert dataset.config.parallelism == 1


# ============================================================
# Password Generation Tests
# ============================================================

@pytest.mark.parametrize(
    "length",
    [1, 16, 32, 64, 128, MAX_PASSWORD_LENGTH]
)
def test_generate_password_length(length):

    generator = random.Random(42)

    password = generate_password(
        generator,
        length
    )

    assert isinstance(password, str)

    assert len(password) == length

    assert set(password).issubset(
        set(PASSWORD_ALPHABET)
    )


def test_password_same_seed():

    first = generate_password(
        random.Random(42),
        32
    )

    second = generate_password(
        random.Random(42),
        32
    )

    assert first == second


def test_password_different_seed():

    first = generate_password(
        random.Random(42),
        32
    )

    second = generate_password(
        random.Random(43),
        32
    )

    assert first != second


def test_password_generator_state():

    generator = random.Random(42)

    first = generate_password(
        generator,
        32
    )

    second = generate_password(
        generator,
        32
    )

    assert first != second


# ============================================================
# Dataset Structure Tests
# ============================================================

def test_dataset_type(dataset):

    assert isinstance(dataset, BatchRequest)


def test_record_count(dataset):

    assert dataset.total_records == 10

    assert len(dataset.records) == 10


def test_record_types(dataset):

    assert all(
        isinstance(record, HashInput)
        for record in dataset.records
    )


def test_record_id_format(dataset):

    expected = [
        f"record-{index:06d}"
        for index in range(1, 11)
    ]

    actual = [
        record.record_id
        for record in dataset.records
    ]

    assert actual == expected


def test_record_id_uniqueness(dataset):

    record_ids = [
        record.record_id
        for record in dataset.records
    ]

    assert len(record_ids) == len(
        set(record_ids)
    )


def test_dataset_password_lengths(dataset):

    assert all(
        len(record.password) == 32
        for record in dataset.records
    )


def test_dataset_password_characters(dataset):

    alphabet = set(PASSWORD_ALPHABET)

    assert all(
        set(record.password).issubset(alphabet)
        for record in dataset.records
    )


def test_dataset_configuration(
    dataset,
    config
):

    assert dataset.config == config


def test_dataset_config_isolation(config):

    dataset = generate_dataset(
        count=10,
        config=config
    )

    config.memory_cost = 32768

    assert dataset.config.memory_cost == 8192


def test_dataset_default_parameters(config):

    first = generate_dataset(
        count=10,
        config=config
    )

    second = generate_dataset(
        count=10,
        config=config,
        password_length=32,
        seed=42
    )

    assert first == second


# ============================================================
# Random Seed Reproducibility Tests
# ============================================================

def test_dataset_same_seed(config):

    first = generate_dataset(
        count=100,
        config=config,
        seed=42
    )

    second = generate_dataset(
        count=100,
        config=config,
        seed=42
    )

    assert first == second

    assert (
        first.model_dump_json()
        == second.model_dump_json()
    )


def test_dataset_different_seed(config):

    first = generate_dataset(
        count=100,
        config=config,
        seed=42
    )

    second = generate_dataset(
        count=100,
        config=config,
        seed=43
    )

    assert first.records != second.records

    assert [
        item.record_id
        for item in first.records
    ] == [
        item.record_id
        for item in second.records
    ]


def test_global_random_state_preserved(config):

    before = random.getstate()

    generate_dataset(
        count=10,
        config=config,
        seed=42
    )

    after = random.getstate()

    assert before == after


@pytest.mark.parametrize(
    "seed",
    [0, -1, 42, 2 ** 64]
)
def test_integer_seed_values(
    config,
    seed
):

    first = generate_dataset(
        count=10,
        config=config,
        seed=seed
    )

    second = generate_dataset(
        count=10,
        config=config,
        seed=seed
    )

    assert first == second


# ============================================================
# Record Count Validation Tests
# ============================================================

@pytest.mark.parametrize(
    "count",
    [
        pytest.param(0, id="zero"),
        pytest.param(-1, id="negative"),
        pytest.param(
            MAX_BATCH_SIZE + 1,
            id="exceeds_limit"
        )
    ]
)
def test_invalid_record_count(
    config,
    count
):

    with pytest.raises(
        ValueError,
        match="Record count must be between"
    ):

        generate_dataset(
            count=count,
            config=config
        )


@pytest.mark.parametrize(
    "count",
    [
        pytest.param(1.5, id="float"),
        pytest.param("10", id="string"),
        pytest.param(True, id="boolean"),
        pytest.param(None, id="none")
    ]
)
def test_invalid_record_count_type(
    config,
    count
):

    with pytest.raises(
        ValueError,
        match="Record count must be an integer"
    ):

        generate_dataset(
            count=count,
            config=config
        )


@pytest.mark.parametrize(
    "count",
    [1, MAX_BATCH_SIZE]
)
def test_record_count_boundaries(
    config,
    count
):

    dataset = generate_dataset(
        count=count,
        config=config,
        password_length=1
    )

    assert dataset.total_records == count

    assert dataset.records[0].record_id == (
        "record-000001"
    )

    assert dataset.records[-1].record_id == (
        f"record-{count:06d}"
    )


# ============================================================
# Password Length Validation Tests
# ============================================================

@pytest.mark.parametrize(
    "length",
    [
        pytest.param(0, id="zero"),
        pytest.param(-1, id="negative"),
        pytest.param(
            MAX_PASSWORD_LENGTH + 1,
            id="exceeds_limit"
        )
    ]
)
def test_invalid_password_length(
    config,
    length
):

    with pytest.raises(
        ValueError,
        match="Password length must be between"
    ):

        generate_dataset(
            count=10,
            config=config,
            password_length=length
        )


@pytest.mark.parametrize(
    "length",
    [
        pytest.param(1.5, id="float"),
        pytest.param("32", id="string"),
        pytest.param(True, id="boolean"),
        pytest.param(None, id="none")
    ]
)
def test_invalid_password_length_type(
    config,
    length
):

    with pytest.raises(
        ValueError,
        match="Password length must be an integer"
    ):

        generate_dataset(
            count=10,
            config=config,
            password_length=length
        )


@pytest.mark.parametrize(
    "length",
    [1, MAX_PASSWORD_LENGTH]
)
def test_password_length_boundaries(
    config,
    length
):

    dataset = generate_dataset(
        count=2,
        config=config,
        password_length=length
    )

    assert all(
        len(record.password) == length
        for record in dataset.records
    )


# ============================================================
# JSON Serialization Tests
# ============================================================

def test_dataset_json_roundtrip(dataset):

    serialized = dataset.model_dump_json()

    restored = BatchRequest.model_validate_json(
        serialized
    )

    assert restored == dataset


def test_dataset_json_structure(dataset):

    data = json.loads(
        dataset.model_dump_json()
    )

    assert set(data) == {
        "config",
        "records"
    }

    assert len(data["records"]) == 10

    assert set(data["records"][0]) == {
        "record_id",
        "password"
    }


# ============================================================
# File Output Tests
# ============================================================

def test_save_dataset(
    dataset,
    tmp_path
):

    output = tmp_path / "dataset.json"

    size = save_dataset(
        dataset,
        output
    )

    assert output.is_file()

    assert size == output.stat().st_size

    assert size > 0


def test_save_creates_parent_directories(
    dataset,
    tmp_path
):

    output = (
        tmp_path
        / "nested"
        / "datasets"
        / "dataset.json"
    )

    save_dataset(
        dataset,
        output
    )

    assert output.is_file()


def test_saved_dataset_roundtrip(
    dataset,
    tmp_path
):

    output = tmp_path / "dataset.json"

    save_dataset(
        dataset,
        output
    )

    restored = BatchRequest.model_validate_json(
        output.read_text(encoding="utf-8")
    )

    assert restored == dataset


def test_saved_json_format(
    dataset,
    tmp_path
):

    output = tmp_path / "dataset.json"

    save_dataset(
        dataset,
        output
    )

    content = output.read_bytes()

    assert content.endswith(b"\n")

    assert b"\r\n" not in content

    assert not content.startswith(
        b"\xef\xbb\xbf"
    )

    parsed = json.loads(
        content.decode("utf-8")
    )

    assert parsed == dataset.model_dump()


def test_save_prevents_overwrite(
    dataset,
    tmp_path
):

    output = tmp_path / "dataset.json"

    save_dataset(
        dataset,
        output
    )

    original = output.read_bytes()

    with pytest.raises(FileExistsError):

        save_dataset(
            dataset,
            output
        )

    assert output.read_bytes() == original


def test_save_allows_overwrite(
    config,
    dataset,
    tmp_path
):

    output = tmp_path / "dataset.json"

    save_dataset(
        dataset,
        output
    )

    replacement = generate_dataset(
        count=20,
        config=config,
        seed=43
    )

    size = save_dataset(
        replacement,
        output,
        overwrite=True
    )

    restored = BatchRequest.model_validate_json(
        output.read_text(encoding="utf-8")
    )

    assert restored == replacement

    assert restored.total_records == 20

    assert size == output.stat().st_size


def test_saved_dataset_reproducibility(
    config,
    tmp_path
):

    first = generate_dataset(
        count=10,
        config=config,
        seed=42
    )

    second = generate_dataset(
        count=10,
        config=config,
        seed=42
    )

    first_path = tmp_path / "first.json"

    second_path = tmp_path / "second.json"

    save_dataset(
        first,
        first_path
    )

    save_dataset(
        second,
        second_path
    )

    assert (
        first_path.read_bytes()
        == second_path.read_bytes()
    )


# ============================================================
# Summary Output Tests
# ============================================================

def test_print_summary(
    dataset,
    tmp_path,
    capsys
):

    output = tmp_path / "dataset.json"

    size = save_dataset(
        dataset,
        output
    )

    print_summary(
        dataset=dataset,
        output_path=output,
        file_size=size,
        seed=42,
        password_length=32
    )

    captured = capsys.readouterr()

    assert (
        "ARGON2ID SYNTHETIC DATASET GENERATOR"
        in captured.out
    )

    assert (
        "Records         : 10"
        in captured.out
    )

    assert (
        "Password length : 32"
        in captured.out
    )

    assert (
        "Random seed     : 42"
        in captured.out
    )

    assert (
        "Memory cost     : 8 MiB"
        in captured.out
    )

    assert (
        "DATASET GENERATED SUCCESSFULLY"
        in captured.out
    )

    assert str(output) in captured.out

    assert captured.err == ""

    for record in dataset.records:

        assert record.password not in captured.out


# ============================================================
# CLI Parser Tests
# ============================================================

def test_parser_defaults():

    parser = create_parser()

    args = parser.parse_args([])

    assert args.preset == "medium"

    assert args.count is None

    assert args.memory_mib is None

    assert args.time_cost == 3

    assert args.parallelism == 1

    assert args.password_length == 32

    assert args.seed == 42

    assert args.output is None

    assert args.overwrite is False


def test_parser_custom_arguments(tmp_path):

    output = tmp_path / "custom.json"

    parser = create_parser()

    args = parser.parse_args([
        "--preset", "large",
        "--count", "25",
        "--memory-mib", "32",
        "--time-cost", "2",
        "--parallelism", "2",
        "--password-length", "64",
        "--seed", "123",
        "--output", str(output),
        "--overwrite"
    ])

    assert args.preset == "large"

    assert args.count == 25

    assert args.memory_mib == 32

    assert args.time_cost == 2

    assert args.parallelism == 2

    assert args.password_length == 64

    assert args.seed == 123

    assert isinstance(args.output, Path)

    assert args.output == output

    assert args.overwrite is True


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(
            ["--preset", "unknown"],
            id="invalid_preset"
        ),
        pytest.param(
            ["--count", "abc"],
            id="non_integer_count"
        ),
        pytest.param(
            ["--memory-mib", "8.5"],
            id="fractional_memory"
        ),
        pytest.param(
            ["--unknown"],
            id="unknown_option"
        ),
        pytest.param(
            ["--pre", "small"],
            id="abbreviation_disabled"
        )
    ]
)
def test_parser_invalid_arguments(
    arguments,
    capsys
):

    parser = create_parser()

    with pytest.raises(SystemExit) as error:

        parser.parse_args(arguments)

    assert error.value.code == 2

    captured = capsys.readouterr()

    assert "error:" in captured.err


def test_parser_help(capsys):

    parser = create_parser()

    with pytest.raises(SystemExit) as error:

        parser.parse_args(["--help"])

    assert error.value.code == 0

    captured = capsys.readouterr()

    assert "--preset" in captured.out

    assert "--output" in captured.out

    assert "--overwrite" in captured.out


# ============================================================
# CLI Main Integration Tests
# ============================================================

@pytest.mark.parametrize(
    "preset,count,memory_mib",
    [
        ("small", 10, 8),
        ("medium", 100, 64),
        ("large", 1000, 256),
        ("stress", 3000, 256)
    ]
)
def test_main_preset_output(
    preset,
    count,
    memory_mib,
    monkeypatch,
    isolated_dataset_directory,
    capsys
):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_dataset.py",
            "--preset",
            preset
        ]
    )

    main()

    filename = (
        f"argon2_{preset}"
        f"_n{count}"
        f"_m{memory_mib}"
        "_t3_p1_l32_s42.json"
    )

    output = (
        isolated_dataset_directory
        / filename
    )

    assert output.is_file()

    dataset = BatchRequest.model_validate_json(
        output.read_text(encoding="utf-8")
    )

    assert dataset.total_records == count

    assert dataset.config.memory_cost == (
        memory_mib * 1024
    )

    captured = capsys.readouterr()

    assert (
        "DATASET GENERATED SUCCESSFULLY"
        in captured.out
    )


def test_main_default_preset(
    monkeypatch,
    isolated_dataset_directory
):

    monkeypatch.setattr(
        sys,
        "argv",
        ["generate_dataset.py"]
    )

    main()

    output = (
        isolated_dataset_directory
        / "argon2_medium_n100_m64_t3_p1_l32_s42.json"
    )

    assert output.is_file()

    dataset = BatchRequest.model_validate_json(
        output.read_text(encoding="utf-8")
    )

    assert dataset.total_records == 100


def test_main_custom_output(
    monkeypatch,
    tmp_path
):

    output = tmp_path / "custom.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_dataset.py",
            "--preset", "small",
            "--count", "12",
            "--memory-mib", "32",
            "--time-cost", "2",
            "--parallelism", "2",
            "--password-length", "64",
            "--seed", "123",
            "--output", str(output)
        ]
    )

    main()

    dataset = BatchRequest.model_validate_json(
        output.read_text(encoding="utf-8")
    )

    assert dataset.total_records == 12

    assert dataset.config.memory_cost == 32768

    assert dataset.config.time_cost == 2

    assert dataset.config.parallelism == 2

    assert all(
        len(record.password) == 64
        for record in dataset.records
    )

    expected = generate_dataset(
        count=12,
        config=dataset.config,
        password_length=64,
        seed=123
    )

    assert dataset == expected


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(
            ["--count", "0"],
            id="zero_count"
        ),
        pytest.param(
            ["--count", "10001"],
            id="excessive_count"
        ),
        pytest.param(
            ["--memory-mib", "4"],
            id="insufficient_memory_cost"
        ),
        pytest.param(
            ["--memory-mib", "257"],
            id="excessive_memory_cost"
        ),
        pytest.param(
            ["--time-cost", "0"],
            id="zero_time_cost"
        ),
        pytest.param(
            ["--time-cost", "11"],
            id="excessive_time_cost"
        ),
        pytest.param(
            ["--parallelism", "0"],
            id="zero_parallelism"
        ),
        pytest.param(
            ["--parallelism", "5"],
            id="excessive_parallelism"
        ),
        pytest.param(
            ["--password-length", "0"],
            id="zero_password_length"
        ),
        pytest.param(
            ["--password-length", "1025"],
            id="excessive_password_length"
        )
    ]
)
def test_main_invalid_configuration(
    arguments,
    monkeypatch,
    tmp_path,
    capsys
):

    output = tmp_path / "invalid.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_dataset.py",
            *arguments,
            "--output",
            str(output)
        ]
    )

    with pytest.raises(SystemExit) as error:

        main()

    assert error.value.code == 2

    assert not output.exists()

    captured = capsys.readouterr()

    assert "error:" in captured.err

    assert (
        "DATASET GENERATED SUCCESSFULLY"
        not in captured.out
    )


def test_main_existing_file(
    monkeypatch,
    tmp_path,
    capsys
):

    output = tmp_path / "existing.json"

    original = b"Existing file content"

    output.write_bytes(original)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_dataset.py",
            "--preset", "small",
            "--output", str(output)
        ]
    )

    with pytest.raises(SystemExit) as error:

        main()

    assert error.value.code == 2

    assert output.read_bytes() == original

    captured = capsys.readouterr()

    assert (
        "Output file already exists"
        in captured.err
    )

    assert "--overwrite" in captured.err


def test_main_overwrite_file(
    monkeypatch,
    tmp_path
):

    output = tmp_path / "existing.json"

    output.write_text(
        "Existing file content",
        encoding="utf-8"
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_dataset.py",
            "--preset", "small",
            "--output", str(output),
            "--overwrite"
        ]
    )

    main()

    dataset = BatchRequest.model_validate_json(
        output.read_text(encoding="utf-8")
    )

    assert dataset.total_records == 10


def test_main_output_os_error(
    monkeypatch,
    tmp_path,
    capsys
):

    parent_file = tmp_path / "parent"

    parent_file.write_text(
        "Not a directory",
        encoding="utf-8"
    )

    output = parent_file / "dataset.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_dataset.py",
            "--preset", "small",
            "--output", str(output)
        ]
    )

    with pytest.raises(SystemExit) as error:

        main()

    assert error.value.code == 2

    assert not output.exists()

    captured = capsys.readouterr()

    assert "error:" in captured.err


# ============================================================
# Real Argon2 Computation Integration Tests
# ============================================================

def test_generated_dataset_single_engine(config):

    dataset = generate_dataset(
        count=3,
        config=config
    )

    engine = Argon2Engine(
        dataset.config
    )

    for record in dataset.records:

        result = engine.hash_record(record)

        assert result.record_id == (
            record.record_id
        )

        assert engine.verify(
            record.password,
            result.encoded_hash
        ) is True


@pytest.mark.parametrize(
    "workers",
    [1, 2, 4]
)
def test_generated_dataset_batch_execution(
    dataset,
    workers
):

    executor = BatchExecutor()

    result = executor.execute(
        dataset,
        workers=workers
    )

    assert isinstance(result, BatchResult)

    assert result.metrics.workers == workers

    assert result.metrics.total_records == (
        dataset.total_records
    )

    verifier = Argon2Engine(
        dataset.config
    )

    for record, output in zip(
        dataset.records,
        result.results,
        strict=True
    ):

        assert output.record_id == (
            record.record_id
        )

        assert verifier.verify(
            record.password,
            output.encoded_hash
        ) is True


def test_saved_dataset_end_to_end(
    dataset,
    tmp_path
):

    input_path = tmp_path / "input.json"

    result_path = tmp_path / "result.json"

    save_dataset(
        dataset,
        input_path
    )

    restored = BatchRequest.model_validate_json(
        input_path.read_text(encoding="utf-8")
    )

    executor = BatchExecutor()

    result = executor.execute(
        restored,
        workers=2
    )

    result_path.write_text(
        result.model_dump_json(
            indent=2,
            round_trip=True
        ),
        encoding="utf-8"
    )

    restored_result = BatchResult.model_validate_json(
        result_path.read_text(encoding="utf-8")
    )

    assert restored_result == result

    assert restored_result.metrics.total_records == (
        dataset.total_records
    )

    verifier = Argon2Engine(
        restored.config
    )

    serialized = result_path.read_text(
        encoding="utf-8"
    )

    for record, output in zip(
        restored.records,
        restored_result.results,
        strict=True
    ):

        assert output.record_id == (
            record.record_id
        )

        assert verifier.verify(
            record.password,
            output.encoded_hash
        ) is True

        assert record.password not in serialized


def test_small_preset_complete_workflow(
    monkeypatch,
    tmp_path
):

    output = tmp_path / "small.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_dataset.py",
            "--preset", "small",
            "--output", str(output)
        ]
    )

    main()

    dataset = BatchRequest.model_validate_json(
        output.read_text(encoding="utf-8")
    )

    assert dataset.total_records == 10

    assert dataset.config.memory_cost == 8192

    assert dataset.config.time_cost == 3

    executor = BatchExecutor()

    result = executor.execute(
        dataset,
        workers=2
    )

    verifier = Argon2Engine(
        dataset.config
    )

    assert len(result.results) == 10

    for record, item in zip(
        dataset.records,
        result.results,
        strict=True
    ):

        assert record.record_id == item.record_id

        assert verifier.verify(
            record.password,
            item.encoded_hash
        ) is True
