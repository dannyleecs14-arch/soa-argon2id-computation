import argparse
import asyncio
import json
import os
import sys

from datetime import datetime, UTC
from pathlib import Path
from uuid import UUID

import psutil
import uvicorn


# Project Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUNTIME_DIRECTORY = PROJECT_ROOT / "data" / "runtime"

SERVICES = {
    "registry": (
        "services.registry.main:app",
        "REGISTRY_PORT",
        8001
    ),
    "resource_manager": (
        "services.resource_manager.main:app",
        "RESOURCE_MANAGER_PORT",
        8003
    ),
    "vector_proc": (
        "services.vector_proc.main:app",
        "VECTOR_PROC_PORT",
        8002
    ),
    "setup": (
        "services.setup.main:app",
        "SETUP_PORT",
        8000
    )
}


# Resolve Service Configuration
def get_service_configuration(name):

    application, variable, default_port = SERVICES[name]

    port = int(os.getenv(variable, str(default_port)))

    if not 1 <= port <= 65535:
        raise ValueError("Invalid service port")

    return application, port


# Write JSON Atomically
def write_json(path, payload):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8"
    )

    temporary.replace(path)


# Read Shutdown Request
def shutdown_requested(path, token):

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8")
        )

    except (
        FileNotFoundError,
        PermissionError,
        UnicodeError,
        json.JSONDecodeError
    ):
        return False

    return (
        isinstance(payload, dict)
        and payload.get("token") == str(token)
    )


# Monitor Shutdown Request
async def watch_shutdown(server, path, token):

    while not server.should_exit:

        if shutdown_requested(path, token):

            print(
                "Graceful shutdown requested",
                flush=True
            )

            server.should_exit = True

            return

        await asyncio.sleep(0.25)


# Execute Managed Service
async def run_service(name, token):

    application, port = get_service_configuration(name)

    host = os.getenv("SOA_HOST", "127.0.0.1")

    RUNTIME_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_path = (
        RUNTIME_DIRECTORY
        / f"{name}.{token}.json"
    )

    shutdown_path = (
        RUNTIME_DIRECTORY
        / f"{name}.{token}.stop.json"
    )

    process = psutil.Process(os.getpid())

    config = uvicorn.Config(
        application,
        host=host,
        port=port,
        workers=1,
        lifespan="on",
        log_level="info"
    )

    server = uvicorn.Server(config)

    metadata = {
        "service": name,
        "application": application,
        "host": host,
        "port": port,
        "pid": process.pid,
        "process_created_at": process.create_time(),
        "token": str(token),
        "python": sys.executable,
        "project_root": str(PROJECT_ROOT),
        "started_at": datetime.now(UTC).isoformat()
    }

    write_json(metadata_path, metadata)

    watcher = asyncio.create_task(
        watch_shutdown(
            server,
            shutdown_path,
            token
        )
    )

    try:

        print(
            f"Starting managed service: {name}",
            flush=True
        )

        await server.serve()

        if not server.started:

            raise RuntimeError(
                f"Service {name} failed to start"
            )

    finally:

        watcher.cancel()

        await asyncio.gather(
            watcher,
            return_exceptions=True
        )

        metadata_path.unlink(missing_ok=True)
        shutdown_path.unlink(missing_ok=True)


# Command Line Parser
def create_parser():

    parser = argparse.ArgumentParser(
        description="SOA Managed Service Runner",
        allow_abbrev=False
    )

    parser.add_argument(
        "service",
        choices=tuple(SERVICES)
    )

    parser.add_argument(
        "--token",
        type=UUID,
        required=True
    )

    return parser


# Main Entry Point
def main():

    args = create_parser().parse_args()

    asyncio.run(
        run_service(
            args.service,
            args.token
        )
    )


if __name__ == "__main__":

    main()
