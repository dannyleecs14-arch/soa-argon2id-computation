import argparse
import random
import string

from pathlib import Path

from pydantic import ValidationError

from engines.models import (
    Argon2Config,
    HashInput,
    BatchRequest,
    MAX_BATCH_SIZE,
    MAX_PASSWORD_LENGTH
)


# Output Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "datasets"
)


# Default Dataset Configuration
DEFAULT_PASSWORD_LENGTH = 32
DEFAULT_SEED = 42


# Synthetic Password Character Set
PASSWORD_ALPHABET = (
    string.ascii_letters
    + string.digits
    + string.punctuation
)


# Dataset Presets
DATASET_PRESETS = {
    "small": {
        "count": 10,
        "memory_mib": 8
    },
    "medium": {
        "count": 100,
        "memory_mib": 64
    },
    "large": {
        "count": 1000,
        "memory_mib": 256
    },
    "stress": {
        "count": 3000,
        "memory_mib": 256
    }
}


# Generate Synthetic Password
def generate_password(
    generator: random.Random,
    length: int
) -> str:

    return "".join(
        generator.choices(
            PASSWORD_ALPHABET,
            k=length
        )
    )


# Generate Dataset
def generate_dataset(
    count: int,
    config: Argon2Config,
    password_length: int = DEFAULT_PASSWORD_LENGTH,
    seed: int = DEFAULT_SEED
) -> BatchRequest:

    if type(count) is not int:
        raise ValueError(
            "Record count must be an integer"
        )

    if not 1 <= count <= MAX_BATCH_SIZE:
        raise ValueError(
            f"Record count must be between "
            f"1 and {MAX_BATCH_SIZE}"
        )

    if type(password_length) is not int:
        raise ValueError(
            "Password length must be an integer"
        )

    if not 1 <= password_length <= MAX_PASSWORD_LENGTH:
        raise ValueError(
            f"Password length must be between "
            f"1 and {MAX_PASSWORD_LENGTH}"
        )

    generator = random.Random(seed)

    records = [
        HashInput(
            record_id=f"record-{index:06d}",
            password=generate_password(
                generator,
                password_length
            )
        )
        for index in range(1, count + 1)
    ]

    return BatchRequest(
        config=config.model_copy(deep=True),
        records=records
    )


# Save Dataset
def save_dataset(
    dataset: BatchRequest,
    output_path: Path,
    overwrite: bool = False
) -> int:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    content = dataset.model_dump_json(
        indent=2
    )

    mode = "w" if overwrite else "x"

    with output_path.open(
        mode,
        encoding="utf-8",
        newline="\n"
    ) as file:

        file.write(content)
        file.write("\n")

    return output_path.stat().st_size


# Display Dataset Summary
def print_summary(
    dataset: BatchRequest,
    output_path: Path,
    file_size: int,
    seed: int,
    password_length: int
) -> None:

    print("=" * 70)
    print("ARGON2ID SYNTHETIC DATASET GENERATOR")
    print("=" * 70)

    print("Algorithm       : Argon2id")
    print(f"Records         : {dataset.total_records:,}")
    print(f"Password length : {password_length}")
    print(f"Random seed     : {seed}")

    print(
        f"Memory cost     : "
        f"{dataset.config.memory_cost / 1024:.0f} MiB"
    )

    print(f"Time cost       : {dataset.config.time_cost}")
    print(f"Parallelism     : {dataset.config.parallelism}")
    print(f"Hash length     : {dataset.config.hash_len}")
    print(f"Salt length     : {dataset.config.salt_len}")

    print("-" * 70)

    print(f"File size       : {file_size:,} bytes")
    print(f"File size       : {file_size / 1024:.2f} KiB")
    print(f"Output file     : {output_path}")

    print("=" * 70)
    print("DATASET GENERATED SUCCESSFULLY")
    print("=" * 70)


# Command Line Argument Parser
def create_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic Argon2id "
            "batch computation datasets"
        ),
        allow_abbrev=False
    )

    parser.add_argument(
        "--preset",
        choices=tuple(DATASET_PRESETS),
        default="medium",
        help="Dataset preset (default: medium)"
    )

    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Override dataset record count"
    )

    parser.add_argument(
        "--memory-mib",
        type=int,
        default=None,
        help="Override Argon2 memory cost in MiB"
    )

    parser.add_argument(
        "--time-cost",
        type=int,
        default=3,
        help="Argon2 time cost (default: 3)"
    )

    parser.add_argument(
        "--parallelism",
        type=int,
        default=1,
        help="Argon2 parallelism (default: 1)"
    )

    parser.add_argument(
        "--password-length",
        type=int,
        default=DEFAULT_PASSWORD_LENGTH,
        help="Synthetic password length"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducibility"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Custom JSON output path"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing dataset"
    )

    return parser


# Main Dataset Generator
def main() -> None:

    parser = create_parser()
    args = parser.parse_args()

    preset = DATASET_PRESETS[args.preset]

    count = (
        args.count
        if args.count is not None
        else preset["count"]
    )

    memory_mib = (
        args.memory_mib
        if args.memory_mib is not None
        else preset["memory_mib"]
    )

    try:

        config = Argon2Config(
            time_cost=args.time_cost,
            memory_cost=memory_mib * 1024,
            parallelism=args.parallelism,
            hash_len=32,
            salt_len=16
        )

        dataset = generate_dataset(
            count=count,
            config=config,
            password_length=args.password_length,
            seed=args.seed
        )

        output_path = args.output

        if output_path is None:

            filename = (
                f"argon2_{args.preset}"
                f"_n{count}"
                f"_m{memory_mib}"
                f"_t{config.time_cost}"
                f"_p{config.parallelism}"
                f"_l{args.password_length}"
                f"_s{args.seed}.json"
            )

            output_path = (
                DATASET_DIRECTORY
                / filename
            )

        output_path = output_path.resolve()

        file_size = save_dataset(
            dataset=dataset,
            output_path=output_path,
            overwrite=args.overwrite
        )

    except FileExistsError:

        parser.error(
            "Output file already exists. "
            "Use --overwrite to replace it."
        )

    except (ValidationError, ValueError, OSError) as error:

        parser.error(str(error))

    print_summary(
        dataset=dataset,
        output_path=output_path,
        file_size=file_size,
        seed=args.seed,
        password_length=args.password_length
    )


if __name__ == "__main__":

    main()