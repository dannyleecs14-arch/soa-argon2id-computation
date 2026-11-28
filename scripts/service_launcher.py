import argparse
import json
import os
import socket
import subprocess
import sys
import time

from uuid import UUID, uuid4
from pathlib import Path

import httpx
import psutil

from scripts.service_runner import (
    PROJECT_ROOT,
    RUNTIME_DIRECTORY,
    SERVICES,
    get_service_configuration,
    write_json
)


# Service Configuration
LOG_DIRECTORY = PROJECT_ROOT / "data" / "logs"

START_ORDER = (
    "registry",
    "resource_manager",
    "vector_proc",
    "setup"
)

STOP_ORDER = tuple(reversed(START_ORDER))

SERVICE_NAMES = {
    "registry": "ServiceRegistry",
    "resource_manager": "ResourceManager",
    "vector_proc": "VectorProc",
    "setup": "Setup"
}

HOST = os.getenv("SOA_HOST", "127.0.0.1")


# Launcher Error
class LauncherError(RuntimeError):
    pass


# Runtime Directories
def ensure_directories():

    RUNTIME_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    LOG_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )


# Read JSON Object
def read_json(path):

    try:

        payload = json.loads(
            path.read_text(encoding="utf-8")
        )

        if isinstance(payload, dict):
            return payload

    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError
    ):
        pass

    return None


# Verify Managed Process Identity
def managed_process(metadata):

    try:

        name = metadata["service"]
        token = UUID(metadata["token"])

        if name not in SERVICES:
            return None

        application, port = (
            get_service_configuration(name)
        )

        if metadata["application"] != application:
            return None

        if metadata["port"] != port:
            return None

        if metadata["host"] != HOST:
            return None

        if Path(metadata["project_root"]).resolve() != PROJECT_ROOT:
            return None

        process = psutil.Process(metadata["pid"])

        if process.create_time() != metadata["process_created_at"]:
            return None

        if not process.is_running():
            return None

        if process.status() == psutil.STATUS_ZOMBIE:
            return None

        if Path(process.cwd()).resolve() != PROJECT_ROOT:
            return None

        arguments = process.cmdline()

        if arguments[1:] != [
            "-m",
            "scripts.service_runner",
            name,
            "--token",
            str(token)
        ]:
            return None

        return process

    except (
        KeyError,
        ValueError,
        TypeError,
        OSError,
        psutil.Error
    ):
        return None


# Find Managed Service
def find_managed(name):

    matches = []

    for path in RUNTIME_DIRECTORY.glob(
        f"{name}.*.json"
    ):

        if path.name.endswith(".stop.json"):
            continue

        metadata = read_json(path)

        if metadata is None:
            continue

        if metadata.get("service") != name:
            continue

        if path.name != (
            f"{name}.{metadata.get('token')}.json"
        ):
            continue

        process = managed_process(metadata)

        if process is not None:
            matches.append((metadata, process))

    if len(matches) > 1:
        raise LauncherError(
            f"Multiple managed processes found: {name}"
        )

    return matches[0] if matches else None


# Check Listening Port
def port_in_use(port):

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    ) as sock:

        sock.settimeout(0.5)

        return sock.connect_ex(
            (HOST, port)
        ) == 0


# Check Service Health
def healthy(name):

    _, port = get_service_configuration(name)

    try:

        with httpx.Client(
            timeout=2.0,
            trust_env=False
        ) as client:

            response = client.get(
                f"http://{HOST}:{port}/health"
            )

            response.raise_for_status()

            payload = response.json()

            return (
                isinstance(payload, dict)
                and payload.get("status") == "UP"
                and payload.get("service")
                    == SERVICE_NAMES[name]
            )

    except (
        httpx.HTTPError,
        ValueError
    ):
        return False


# Inspect Service Status
def inspect_service(name):

    _, port = get_service_configuration(name)

    managed = find_managed(name)

    listening = port_in_use(port)
    health = healthy(name) if listening else False

    if managed is not None:

        metadata, process = managed

        state = (
            "MANAGED_UP"
            if health
            else "MANAGED_NOT_READY"
        )

        pid = process.pid

    elif listening:

        state = (
            "EXTERNAL_UP"
            if health
            else "PORT_CONFLICT"
        )

        pid = None

    else:

        state = "STOPPED"
        pid = None

    return {
        "service": SERVICE_NAMES[name],
        "name": name,
        "host": HOST,
        "port": port,
        "pid": pid,
        "managed": managed is not None,
        "healthy": health,
        "state": state
    }


# Display Service Status
def show_status():

    states = [
        inspect_service(name)
        for name in START_ORDER
    ]

    print(
        json.dumps(states, indent=2),
        flush=True
    )

    return states


# Wait for Managed Service Startup
def wait_for_start(name, token, process, timeout):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if process.poll() is not None:

            raise LauncherError(
                f"{name} exited with code "
                f"{process.returncode}"
            )

        managed = find_managed(name)

        if managed is not None:

            metadata, identity = managed

            if (
                metadata["token"] == str(token)
                and healthy(name)
            ):

                return metadata

        time.sleep(0.25)

    raise LauncherError(
        f"Startup timed out: {name}"
    )


# Send Graceful Shutdown Request
def request_shutdown(name, token):

    token = UUID(str(token))

    path = (
        RUNTIME_DIRECTORY
        / f"{name}.{token}.stop.json"
    )

    write_json(
        path,
        {"token": str(token)}
    )


# Stop One Managed Service
def stop_service(name, timeout):

    managed = find_managed(name)

    if managed is None:

        if inspect_service(name)["state"] != "STOPPED":

            raise LauncherError(
                f"Refusing to stop external service: {name}"
            )

        print(f"[SKIP] {name} already stopped")

        return

    metadata, process = managed

    request_shutdown(
        name,
        metadata["token"]
    )

    try:

        process.wait(timeout=timeout)

    except psutil.TimeoutExpired:

        raise LauncherError(
            f"Graceful shutdown timed out: {name}. "
            "No process was forcibly terminated."
        ) from None

    print(f"[STOPPED] {name}", flush=True)


# Start One Managed Service
def start_service(name, timeout):

    state = inspect_service(name)

    if state["state"] == "MANAGED_UP":

        print(f"[SKIP] {name} already running")

        return False

    if state["state"] != "STOPPED":

        raise LauncherError(
            f"Cannot start {name}: {state['state']}"
        )

    token = uuid4()

    log_path = (
        LOG_DIRECTORY
        / f"{name}.{token}.log"
    )

    options = {}

    if os.name == "nt":

        options["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )

    else:

        options["start_new_session"] = True

    with log_path.open("ab") as log:

        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "scripts.service_runner",
                name,
                "--token",
                str(token)
            ],
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            **options
        )

    try:

        wait_for_start(
            name,
            token,
            process,
            timeout
        )

    except BaseException:

        if process.poll() is None:

            request_shutdown(name, token)

            try:
                process.wait(timeout=timeout)

            except subprocess.TimeoutExpired:

                print(
                    f"[WARNING] {name} did not stop; "
                    f"inspect {log_path}",
                    file=sys.stderr
                )

        raise

    print(
        f"[STARTED] {name} | log={log_path}",
        flush=True
    )

    return True


# Start All Services
def start_all(timeout):

    states = [
        inspect_service(name)
        for name in START_ORDER
    ]

    for state in states:

        if state["state"] not in {
            "STOPPED",
            "MANAGED_UP"
        }:

            raise LauncherError(
                f"Startup blocked: "
                f"{state['name']} "
                f"{state['state']}"
            )

    started = []

    try:

        for name in START_ORDER:

            if start_service(name, timeout):
                started.append(name)

    except BaseException:

        for name in reversed(started):

            try:
                stop_service(name, timeout)

            except LauncherError as error:

                print(
                    f"[ROLLBACK WARNING] {error}",
                    file=sys.stderr
                )

                break

        raise


# Stop All Services
def stop_all(timeout):

    states = [
        inspect_service(name)
        for name in STOP_ORDER
    ]

    for state in states:

        if state["state"] in {
            "EXTERNAL_UP",
            "PORT_CONFLICT"
        }:

            raise LauncherError(
                f"Shutdown blocked: "
                f"{state['name']} "
                f"{state['state']}"
            )

    for name in STOP_ORDER:

        stop_service(name, timeout)


# Serialize Management Operations
class ManagementLock:

    def __enter__(self):

        self.path = (
            RUNTIME_DIRECTORY / "launcher.lock"
        )

        try:

            self.file = self.path.open("x")

        except FileExistsError:

            raise LauncherError(
                "Another launcher operation is active, "
                "or a stale lock requires inspection"
            ) from None

        try:

            self.file.write(str(os.getpid()))
            self.file.flush()

        except BaseException:

            self.file.close()
            self.path.unlink(missing_ok=True)
            raise

        return self

    def __exit__(self, *args):

        self.file.close()
        self.path.unlink(missing_ok=True)


# Command Line Parser
def create_parser():

    parser = argparse.ArgumentParser(
        description="SOA Service Launcher",
        allow_abbrev=False
    )

    parser.add_argument(
        "command",
        choices=(
            "start",
            "stop",
            "status",
            "restart"
        )
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0
    )

    return parser


# Main Entry Point
def main():

    parser = create_parser()
    args = parser.parse_args()

    import math

    if (
        not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error(
            "Timeout must be positive and finite"
        )

    ensure_directories()

    try:

        if args.command == "status":

            show_status()

            return 0

        with ManagementLock():

            if args.command == "start":

                start_all(args.timeout)

            elif args.command == "stop":

                stop_all(args.timeout)

            elif args.command == "restart":

                stop_all(args.timeout)
                start_all(args.timeout)

        show_status()

        return 0

    except (LauncherError, OSError) as error:

        print(
            f"ERROR: {error}",
            file=sys.stderr
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
