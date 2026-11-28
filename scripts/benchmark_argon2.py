import json
import math
import platform

from datetime import datetime, UTC
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median, stdev

import psutil

from engines.argon2_engine import Argon2Engine
from engines.models import Argon2Config, HashInput


# Benchmark Configuration
MEMORY_COSTS_MIB = (8, 32, 64, 128, 256)

TIME_COST = 3
PARALLELISM = 1

WARMUP_ROUNDS = 1
BENCHMARK_ROUNDS = 10

TARGET_DURATIONS = (10, 30, 60, 120)

MIB = 1024 ** 2
GIB = 1024 ** 3

# Output Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "benchmark_argon2.json"
)


# Hardware Information
def get_hardware_info() -> dict:

    memory = psutil.virtual_memory()

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "argon2_version": version("argon2-cffi"),
        "physical_cores": psutil.cpu_count(
            logical=False
        ),
        "logical_cores": psutil.cpu_count(
            logical=True
        ),
        "memory_total_bytes": memory.total,
        "memory_available_bytes": memory.available
    }


# Display Hardware Information
def print_hardware_info(info: dict) -> None:

    print("=" * 90)
    print("ARGON2ID COMPUTATION BENCHMARK")
    print("=" * 90)

    print(f"Platform       : {info['platform']}")
    print(f"Processor      : {info['processor']}")
    print(f"Python         : {info['python_version']}")
    print(f"Argon2-cffi    : {info['argon2_version']}")
    print(f"Physical cores : {info['physical_cores']}")
    print(f"Logical cores  : {info['logical_cores']}")

    print(
        f"Total RAM      : "
        f"{info['memory_total_bytes'] / GIB:.2f} GiB"
    )

    print(
        f"Available RAM  : "
        f"{info['memory_available_bytes'] / GIB:.2f} GiB"
    )

    print("=" * 90)


# Dataset Size Estimation
def estimate_dataset_sizes(
    average_duration: float
) -> dict:

    return {
        str(seconds): math.ceil(
            seconds / average_duration
        )
        for seconds in TARGET_DURATIONS
    }


# Single Benchmark Group
def benchmark_config(
    memory_mib: int
) -> dict:

    config = Argon2Config(
        time_cost=TIME_COST,
        memory_cost=memory_mib * 1024,
        parallelism=PARALLELISM,
        hash_len=32,
        salt_len=16
    )

    # Basic Memory Safety Check
    available_memory = (
        psutil.virtual_memory().available
    )

    required_memory = config.memory_cost_bytes

    if required_memory > available_memory // 2:

        raise RuntimeError(
            "Insufficient available memory for "
            f"{memory_mib} MiB benchmark"
        )

    engine = Argon2Engine(config)

    print()
    print("-" * 90)
    print(f"Memory cost : {memory_mib} MiB")
    print(f"Time cost   : {config.time_cost}")
    print(f"Parallelism : {config.parallelism}")
    print("-" * 90)

    # Warm-up
    for index in range(WARMUP_ROUNDS):

        record = HashInput(
            record_id=f"warmup-{index + 1}",
            password=f"Synthetic-Warmup-{index + 1}"
        )

        result = engine.hash_record(record)

        print(
            f"Warm-up {index + 1:02d}: "
            f"{result.duration_seconds * 1000:.3f} ms"
        )

    # Actual Benchmark
    durations: list[float] = []

    last_password = ""
    last_hash = ""

    for index in range(BENCHMARK_ROUNDS):

        record = HashInput(
            record_id=f"benchmark-{index + 1}",
            password=f"Synthetic-Benchmark-{index + 1}"
        )

        result = engine.hash_record(record)

        durations.append(
            result.duration_seconds
        )

        last_password = record.password
        last_hash = result.encoded_hash

        print(
            f"Round {index + 1:02d}/"
            f"{BENCHMARK_ROUNDS:02d}: "
            f"{result.duration_seconds * 1000:.3f} ms"
        )

    # Verify Computation Result
    verified = engine.verify(
        last_password,
        last_hash
    )

    if not verified:

        raise RuntimeError(
            "Benchmark hash verification failed"
        )

    # Real Performance Statistics
    average_duration = mean(durations)
    total_duration = sum(durations)

    statistics = {
        "memory_mib": memory_mib,
        "config": config.model_dump(),
        "rounds": BENCHMARK_ROUNDS,
        "durations_seconds": durations,
        "minimum_seconds": min(durations),
        "maximum_seconds": max(durations),
        "mean_seconds": average_duration,
        "median_seconds": median(durations),
        "stddev_seconds": stdev(durations),
        "total_duration_seconds": total_duration,
        "throughput": (
            BENCHMARK_ROUNDS / total_duration
        ),
        "estimated_dataset_sizes": (
            estimate_dataset_sizes(
                average_duration
            )
        ),
        "verified": verified
    }

    print()
    print(
        f"Mean        : "
        f"{average_duration * 1000:.3f} ms"
    )

    print(
        f"Throughput  : "
        f"{statistics['throughput']:.3f} records/s"
    )

    print("Verification: PASSED")

    return statistics


# Benchmark Summary
def print_summary(
    results: list[dict]
) -> None:

    print()
    print("=" * 90)
    print("BENCHMARK SUMMARY")
    print("=" * 90)

    print(
        f"{'Memory':>10}"
        f"{'Min(ms)':>12}"
        f"{'Max(ms)':>12}"
        f"{'Mean(ms)':>12}"
        f"{'Median(ms)':>12}"
        f"{'StdDev(ms)':>12}"
        f"{'Hash/s':>12}"
    )

    print("-" * 90)

    for result in results:

        print(
            f"{result['memory_mib']:>6} MiB"
            f"{result['minimum_seconds'] * 1000:>12.3f}"
            f"{result['maximum_seconds'] * 1000:>12.3f}"
            f"{result['mean_seconds'] * 1000:>12.3f}"
            f"{result['median_seconds'] * 1000:>12.3f}"
            f"{result['stddev_seconds'] * 1000:>12.3f}"
            f"{result['throughput']:>12.3f}"
        )

    print("=" * 90)


# Estimated Dataset Requirements
def print_dataset_estimates(
    results: list[dict]
) -> None:

    print()
    print("=" * 90)
    print("ESTIMATED DATASET SIZE - SINGLE WORKER")
    print("=" * 90)

    print(
        f"{'Memory':>12}"
        + "".join(
            f"{str(seconds) + 's':>15}"
            for seconds in TARGET_DURATIONS
        )
    )

    print("-" * 90)

    for result in results:

        estimates = result[
            "estimated_dataset_sizes"
        ]

        print(
            f"{result['memory_mib']:>8} MiB"
            + "".join(
                f"{estimates[str(seconds)]:>15,}"
                for seconds in TARGET_DURATIONS
            )
        )

    print("=" * 90)


# Main Benchmark
def main() -> None:

    started_at = datetime.now(UTC)

    hardware_info = get_hardware_info()

    print_hardware_info(hardware_info)

    results = []

    for memory_mib in MEMORY_COSTS_MIB:

        result = benchmark_config(memory_mib)

        results.append(result)

    print_summary(results)

    print_dataset_estimates(results)

    finished_at = datetime.now(UTC)

    output = {
        "algorithm": "argon2id",
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "hardware": hardware_info,
        "warmup_rounds": WARMUP_ROUNDS,
        "benchmark_rounds": BENCHMARK_ROUNDS,
        "results": results
    }

    # Save Benchmark Results
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print()
    print(f"Results saved to: {OUTPUT_FILE}")
    print("BENCHMARK COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()