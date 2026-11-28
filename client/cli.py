import argparse
import asyncio
import math
import sys

from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter
from uuid import UUID

import httpx

from pydantic import ValidationError

from common.config import (
    APP_VERSION,
    REGISTRY_URL,
    SETUP_URL
)

from common.registry_client import RegistryClient

from common.resource_manager_client import (
    ResourceManagerClient
)

from common.vector_proc_client import (
    VectorProcClient
)

from common.setup_client import (
    SetupClient,
    SetupResponseError
)

from services.setup.models import WorkflowStatus

from client.dataset import create_workflow_request

from client.output import (
    print_json,
    save_result
)


# Exit Codes
SUCCESS = 0
OPERATION_FAILED = 1
INVALID_INPUT = 2
WORKFLOW_FAILED = 3
WORKFLOW_TIMEOUT = 4
INTERRUPTED = 130


# Argument Validation
def positive_int(value: str) -> int:

    result = int(value)

    if result < 1:
        raise argparse.ArgumentTypeError(
            "Value must be a positive integer"
        )

    return result


def positive_float(value: str) -> float:

    result = float(value)

    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be finite and positive"
        )

    return result


# Command Line Parser
def create_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="python -m client",
        description="SOA Argon2id Computation Client",
        allow_abbrev=False
    )

    parser.add_argument(
        "--version",
        action="version",
        version=APP_VERSION
    )

    parser.add_argument(
        "--setup-url",
        default=SETUP_URL
    )

    parser.add_argument(
        "--registry-url",
        default=REGISTRY_URL
    )

    parser.add_argument(
        "--http-timeout",
        type=positive_float,
        default=5.0
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    def add_command(name, help_text):

        return commands.add_parser(
            name,
            help=help_text,
            allow_abbrev=False
        )

    add_command(
        "health",
        "Check service health"
    )

    add_command(
        "services",
        "Discover registered services"
    )

    add_command(
        "resources",
        "Display computing resource status"
    )

    for name in ("submit", "run"):

        command = add_command(
            name,
            "Submit a synthetic dataset"
        )

        command.add_argument(
            "--dataset",
            type=Path,
            required=True
        )

        command.add_argument(
            "--workers",
            type=positive_int,
            default=1
        )

        command.add_argument(
            "--timeout",
            type=positive_float,
            default=7200.0
        )

        command.add_argument(
            "--poll-interval",
            type=positive_float,
            default=1.0
        )

        if name == "run":

            command.add_argument(
                "--output",
                type=Path
            )

            command.add_argument(
                "--overwrite",
                action="store_true"
            )

    command = add_command(
        "list",
        "List workflows"
    )

    command.add_argument(
        "--status",
        type=WorkflowStatus,
        choices=list(WorkflowStatus)
    )

    for name in (
        "status",
        "watch",
        "result",
        "compensate"
    ):

        command = add_command(
            name,
            f"{name.capitalize()} a workflow"
        )

        command.add_argument(
            "workflow_id",
            type=UUID
        )

        if name == "watch":

            command.add_argument(
                "--timeout",
                type=positive_float,
                default=7200.0
            )

            command.add_argument(
                "--poll-interval",
                type=positive_float,
                default=1.0
            )

        if name == "result":

            command.add_argument(
                "--output",
                type=Path
            )

            command.add_argument(
                "--overwrite",
                action="store_true"
            )

    return parser


# Discover Service
async def discover_service(
    registry: RegistryClient,
    name: str
):

    records = await registry.discover(
        name=name,
        version=APP_VERSION
    )

    candidates = [
        record
        for record in records
        if record.name == name
        and record.version == APP_VERSION
    ]

    if len(candidates) != 1:

        raise SetupResponseError(
            f"Expected one registered {name} service"
        )

    return candidates[0]


# Monitor Workflow
async def watch_workflow(
    client: SetupClient,
    workflow_id: UUID,
    timeout: float,
    poll_interval: float
):

    started = perf_counter()
    previous = None

    async with asyncio.timeout(timeout):

        while True:

            workflow = await client.get_workflow(
                workflow_id
            )

            if workflow.status != previous:

                elapsed = perf_counter() - started

                print(
                    f"{elapsed:9.2f}s | "
                    f"{workflow.status.value}",
                    flush=True
                )

                previous = workflow.status

            if workflow.is_terminal:
                return workflow

            await asyncio.sleep(poll_interval)


# Display Or Save Result
def output_result(
    result,
    output: Path | None,
    overwrite: bool
) -> None:

    if output is not None:

        saved = save_result(
            result,
            output,
            overwrite
        )

        print(f"Result saved: {saved}")

        print_json(
            result.job_result.result.metrics
        )

    else:

        print_json(result)


# Execute Discovery Commands
async def execute_discovery_command(args) -> int:

    async with AsyncExitStack() as stack:

        registry = RegistryClient(
            args.registry_url,
            timeout=args.http_timeout
        )

        stack.push_async_callback(registry.close)

        if args.command == "services":

            records = []

            for name in (
                "Setup",
                "VectorProc",
                "ResourceManager"
            ):

                records.extend(
                    await registry.discover(
                        name=name,
                        version=APP_VERSION
                    )
                )

            print_json(records)

            return SUCCESS

        resource_record = await discover_service(
            registry,
            "ResourceManager"
        )

        resource = ResourceManagerClient(
            str(resource_record.url),
            timeout=args.http_timeout
        )

        stack.push_async_callback(resource.close)

        if args.command == "resources":

            status = await resource.get_status()
            system = await resource.get_system_status()

            print_json({
                "resources": status.model_dump(
                    mode="json"
                ),
                "system": system.model_dump(
                    mode="json"
                )
            })

            return SUCCESS

        vector_record = await discover_service(
            registry,
            "VectorProc"
        )

        setup_record = await discover_service(
            registry,
            "Setup"
        )

        vector = VectorProcClient(
            str(vector_record.url),
            timeout=args.http_timeout
        )

        stack.push_async_callback(vector.close)

        setup = SetupClient(
            str(setup_record.url),
            timeout=args.http_timeout
        )

        stack.push_async_callback(setup.close)

        checks = [
            await resource.health_check(),
            await vector.health_check(),
            await setup.health_check()
        ]

        print_json({
            "registry_discovery": "UP",
            "services": [
                item.model_dump(mode="json")
                for item in checks
            ]
        })

        expected = [
            "ResourceManager",
            "VectorProc",
            "Setup"
        ]

        healthy = all(
            item.status == "UP"
            and item.service == name
            for item, name in zip(
                checks,
                expected
            )
        )

        return SUCCESS if healthy else OPERATION_FAILED


# Execute Workflow Commands
async def execute_command(args) -> int:

    if args.command in {
        "health",
        "services",
        "resources"
    }:

        return await execute_discovery_command(args)

    async with SetupClient(
        args.setup_url,
        timeout=args.http_timeout
    ) as client:

        if args.command in {"submit", "run"}:

            request = create_workflow_request(
                args.dataset,
                args.workers,
                args.timeout,
                args.poll_interval
            )

            if (
                args.command == "run"
                and args.output is not None
                and args.output.exists()
                and not args.overwrite
            ):

                raise FileExistsError(
                    "Output file already exists"
                )

            accepted = await client.submit_workflow(
                request
            )

            print_json(accepted)

            if args.command == "submit":
                return SUCCESS

            workflow = await watch_workflow(
                client,
                accepted.workflow_id,
                args.timeout,
                args.poll_interval
            )

            if workflow.status == WorkflowStatus.FAILED:

                print_json(workflow)

                return WORKFLOW_FAILED

            result = await client.get_result(
                accepted.workflow_id
            )

            output_result(
                result,
                args.output,
                args.overwrite
            )

            return SUCCESS

        if args.command == "list":

            print_json(
                await client.list_workflows(
                    args.status
                )
            )

            return SUCCESS

        if args.command == "status":

            print_json(
                await client.get_workflow(
                    args.workflow_id
                )
            )

            return SUCCESS

        if args.command == "watch":

            workflow = await watch_workflow(
                client,
                args.workflow_id,
                args.timeout,
                args.poll_interval
            )

            print_json(workflow)

            if workflow.status == WorkflowStatus.FAILED:
                return WORKFLOW_FAILED

            return SUCCESS

        if args.command == "result":

            result = await client.get_result(
                args.workflow_id
            )

            output_result(
                result,
                args.output,
                args.overwrite
            )

            return SUCCESS

        if args.command == "compensate":

            workflow = await client.compensate(
                args.workflow_id
            )

            print_json(workflow)

            return (
                SUCCESS
                if workflow.compensation_status.value
                    == "COMPLETED"
                else OPERATION_FAILED
            )

    return OPERATION_FAILED


# CLI Entry Point
def main(argv=None) -> int:

    parser = create_parser()

    args = parser.parse_args(argv)

    try:

        return asyncio.run(
            execute_command(args)
        )

    except KeyboardInterrupt:

        print(
            "Monitoring interrupted. "
            "Remote computation may still be running.",
            file=sys.stderr
        )

        return INTERRUPTED

    except TimeoutError:

        print(
            "Monitoring timed out. "
            "Check the remote workflow status.",
            file=sys.stderr
        )

        return WORKFLOW_TIMEOUT

    except ValidationError:

        print(
            "Invalid dataset, request or response model.",
            file=sys.stderr
        )

        return INVALID_INPUT

    except httpx.HTTPStatusError as error:

        print(
            f"HTTP error: {error.response.status_code}",
            file=sys.stderr
        )

        return OPERATION_FAILED

    except (
        httpx.HTTPError,
        SetupResponseError
    ) as error:

        print(
            f"Service error: {type(error).__name__}",
            file=sys.stderr
        )

        return OPERATION_FAILED

    except (OSError, ValueError) as error:

        print(
            f"Input or output error: {type(error).__name__}",
            file=sys.stderr
        )

        return INVALID_INPUT
