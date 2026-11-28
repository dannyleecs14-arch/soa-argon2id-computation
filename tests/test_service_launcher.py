import json
import sys

from unittest.mock import Mock, call
from uuid import uuid4

import pytest

from scripts import service_launcher as launcher


# Isolated Runtime Environment
@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch, tmp_path):

    runtime = tmp_path / "runtime"
    logs = tmp_path / "logs"

    monkeypatch.setattr(
        launcher, "RUNTIME_DIRECTORY", runtime
    )

    monkeypatch.setattr(
        launcher, "LOG_DIRECTORY", logs
    )

    launcher.ensure_directories()


# Prevent Actual Process Creation and Network Access
@pytest.fixture(autouse=True)
def prevent_external_operations(monkeypatch):

    def forbidden(*args, **kwargs):

        raise AssertionError(
            "Unexpected real external operation"
        )

    monkeypatch.setattr(
        launcher.subprocess, "Popen", forbidden
    )

    monkeypatch.setattr(
        launcher.psutil, "Process", forbidden
    )

    monkeypatch.setattr(
        launcher.socket, "socket", forbidden
    )

    monkeypatch.setattr(
        launcher.httpx, "Client", forbidden
    )


# Runtime Directories
def test_runtime_directories():

    assert launcher.RUNTIME_DIRECTORY.is_dir()
    assert launcher.LOG_DIRECTORY.is_dir()

    launcher.ensure_directories()

    assert launcher.RUNTIME_DIRECTORY.is_dir()
    assert launcher.LOG_DIRECTORY.is_dir()


# JSON Metadata
def test_read_json_valid(tmp_path):

    path = tmp_path / "metadata.json"

    path.write_text(
        '{"service": "registry"}',
        encoding="utf-8"
    )

    assert launcher.read_json(path) == {
        "service": "registry"
    }


def test_read_json_missing(tmp_path):

    assert launcher.read_json(
        tmp_path / "missing.json"
    ) is None


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "invalid",
        "null",
        "[]",
        "true",
        "123",
        '"text"'
    ]
)
def test_read_json_invalid(tmp_path, content):

    path = tmp_path / "invalid.json"

    path.write_text(
        content,
        encoding="utf-8"
    )

    assert launcher.read_json(path) is None


def test_read_json_invalid_encoding(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_bytes(b"\xff\xfe\xff")

    assert launcher.read_json(path) is None


# Managed Process Identity
@pytest.fixture
def process_identity(monkeypatch):

    token = uuid4()

    monkeypatch.delenv(
        "REGISTRY_PORT",
        raising=False
    )

    metadata = {
        "service": "registry",
        "application": "services.registry.main:app",
        "port": 8001,
        "host": launcher.HOST,
        "pid": 12345,
        "token": str(token),
        "project_root": str(launcher.PROJECT_ROOT),
        "process_created_at": 1000.0
    }

    process = Mock()

    process.pid = 12345
    process.create_time.return_value = 1000.0
    process.is_running.return_value = True
    process.status.return_value = "running"
    process.cwd.return_value = str(
        launcher.PROJECT_ROOT
    )

    process.cmdline.return_value = [
        sys.executable,
        "-m",
        "scripts.service_runner",
        "registry",
        "--token",
        str(token)
    ]

    factory = Mock(return_value=process)

    monkeypatch.setattr(
        launcher.psutil,
        "Process",
        factory
    )

    return metadata, process, factory


def test_managed_process_valid(process_identity):

    metadata, process, factory = process_identity

    assert launcher.managed_process(
        metadata
    ) is process

    factory.assert_called_once_with(12345)


@pytest.mark.parametrize(
    "field, value",
    [
        ("service", "unknown"),
        ("token", "invalid"),
        ("application", "incorrect:app"),
        ("port", 9999),
        ("host", "incorrect-host"),
        ("project_root", "incorrect-directory"),
        ("process_created_at", 2000.0)
    ]
)
def test_invalid_process_metadata(
    process_identity,
    field,
    value
):

    metadata, _, _ = process_identity

    metadata[field] = value

    assert launcher.managed_process(
        metadata
    ) is None


@pytest.mark.parametrize(
    "field",
    [
        "service",
        "token",
        "application",
        "port",
        "host",
        "pid",
        "project_root",
        "process_created_at"
    ]
)
def test_missing_process_metadata(
    process_identity,
    field
):

    metadata, _, _ = process_identity

    metadata.pop(field)

    assert launcher.managed_process(
        metadata
    ) is None


def test_process_not_running(process_identity):

    metadata, process, _ = process_identity

    process.is_running.return_value = False

    assert launcher.managed_process(
        metadata
    ) is None


def test_zombie_process(process_identity):

    metadata, process, _ = process_identity

    process.status.return_value = (
        launcher.psutil.STATUS_ZOMBIE
    )

    assert launcher.managed_process(
        metadata
    ) is None


def test_wrong_process_directory(process_identity):

    metadata, process, _ = process_identity

    process.cwd.return_value = "wrong-directory"

    assert launcher.managed_process(
        metadata
    ) is None


def test_wrong_command_line(process_identity):

    metadata, process, _ = process_identity

    process.cmdline.return_value = [
        sys.executable,
        "-m",
        "uvicorn"
    ]

    assert launcher.managed_process(
        metadata
    ) is None


def test_process_disappeared(process_identity):

    metadata, _, factory = process_identity

    factory.side_effect = (
        launcher.psutil.NoSuchProcess(12345)
    )

    assert launcher.managed_process(
        metadata
    ) is None


def test_process_access_denied(process_identity):

    metadata, _, factory = process_identity

    factory.side_effect = (
        launcher.psutil.AccessDenied(12345)
    )

    assert launcher.managed_process(
        metadata
    ) is None


# Managed Service Discovery
def test_find_managed_empty():

    assert launcher.find_managed("registry") is None


def test_find_managed_valid(process_identity):

    metadata, process, _ = process_identity

    path = launcher.RUNTIME_DIRECTORY / (
        f"registry.{metadata['token']}.json"
    )

    launcher.write_json(path, metadata)

    found = launcher.find_managed("registry")

    assert found is not None
    assert found[0] == metadata
    assert found[1] is process


def test_ignore_shutdown_metadata(monkeypatch):

    token = uuid4()

    path = launcher.RUNTIME_DIRECTORY / (
        f"registry.{token}.stop.json"
    )

    launcher.write_json(
        path,
        {"token": str(token)}
    )

    identify = Mock()

    monkeypatch.setattr(
        launcher,
        "managed_process",
        identify
    )

    assert launcher.find_managed("registry") is None

    identify.assert_not_called()


def test_ignore_mismatched_filename(
    monkeypatch,
    process_identity
):

    metadata, _, _ = process_identity

    path = launcher.RUNTIME_DIRECTORY / (
        f"registry.{uuid4()}.json"
    )

    launcher.write_json(path, metadata)

    identify = Mock()

    monkeypatch.setattr(
        launcher,
        "managed_process",
        identify
    )

    assert launcher.find_managed("registry") is None

    identify.assert_not_called()


def test_multiple_managed_processes(monkeypatch):

    for _ in range(2):

        token = uuid4()

        launcher.write_json(
            launcher.RUNTIME_DIRECTORY
            / f"registry.{token}.json",
            {
                "service": "registry",
                "token": str(token)
            }
        )

    monkeypatch.setattr(
        launcher,
        "managed_process",
        Mock(return_value=Mock())
    )

    with pytest.raises(
        launcher.LauncherError,
        match="Multiple managed processes"
    ):

        launcher.find_managed("registry")


# Service Status Classification
@pytest.mark.parametrize(
    "managed, listening, healthy, expected",
    [
        (True, True, True, "MANAGED_UP"),
        (True, True, False, "MANAGED_NOT_READY"),
        (True, False, False, "MANAGED_NOT_READY"),
        (False, True, True, "EXTERNAL_UP"),
        (False, True, False, "PORT_CONFLICT"),
        (False, False, False, "STOPPED")
    ]
)
def test_service_status(
    monkeypatch,
    managed,
    listening,
    healthy,
    expected
):

    process = Mock()
    process.pid = 12345

    monkeypatch.setattr(
        launcher,
        "find_managed",
        Mock(
            return_value=(
                ({}, process) if managed else None
            )
        )
    )

    monkeypatch.setattr(
        launcher,
        "port_in_use",
        Mock(return_value=listening)
    )

    check_health = Mock(return_value=healthy)

    monkeypatch.setattr(
        launcher,
        "healthy",
        check_health
    )

    status = launcher.inspect_service("registry")

    assert status["state"] == expected
    assert status["managed"] == managed
    assert status["healthy"] == healthy

    assert status["pid"] == (
        12345 if managed else None
    )

    if not listening:

        check_health.assert_not_called()


def test_show_status(monkeypatch, capsys):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        lambda name: {"name": name}
    )

    states = launcher.show_status()

    assert [
        state["name"] for state in states
    ] == list(launcher.START_ORDER)

    assert json.loads(
        capsys.readouterr().out
    ) == states


# Graceful Shutdown Request
def test_request_shutdown():

    token = uuid4()

    launcher.request_shutdown("registry", token)

    path = launcher.RUNTIME_DIRECTORY / (
        f"registry.{token}.stop.json"
    )

    assert launcher.read_json(path) == {
        "token": str(token)
    }


def test_invalid_shutdown_token():

    with pytest.raises(ValueError):

        launcher.request_shutdown(
            "registry",
            "invalid"
        )


# Stop Managed Service
def test_stop_managed_service(monkeypatch):

    token = uuid4()
    process = Mock()

    monkeypatch.setattr(
        launcher,
        "find_managed",
        Mock(
            return_value=(
                {"token": str(token)},
                process
            )
        )
    )

    shutdown = Mock()

    monkeypatch.setattr(
        launcher,
        "request_shutdown",
        shutdown
    )

    launcher.stop_service("registry", 10.0)

    shutdown.assert_called_once_with(
        "registry",
        str(token)
    )

    process.wait.assert_called_once_with(
        timeout=10.0
    )

    process.kill.assert_not_called()
    process.terminate.assert_not_called()


def test_stop_timeout_no_force(monkeypatch):

    process = Mock()

    process.wait.side_effect = (
        launcher.psutil.TimeoutExpired(10)
    )

    monkeypatch.setattr(
        launcher,
        "find_managed",
        Mock(
            return_value=(
                {"token": str(uuid4())},
                process
            )
        )
    )

    monkeypatch.setattr(
        launcher,
        "request_shutdown",
        Mock()
    )

    with pytest.raises(
        launcher.LauncherError,
        match="Graceful shutdown timed out"
    ):

        launcher.stop_service("registry", 10.0)

    process.kill.assert_not_called()
    process.terminate.assert_not_called()


@pytest.mark.parametrize(
    "state",
    ["EXTERNAL_UP", "PORT_CONFLICT"]
)
def test_stop_external_service(monkeypatch, state):

    monkeypatch.setattr(
        launcher,
        "find_managed",
        Mock(return_value=None)
    )

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        Mock(return_value={"state": state})
    )

    shutdown = Mock()

    monkeypatch.setattr(
        launcher,
        "request_shutdown",
        shutdown
    )

    with pytest.raises(
        launcher.LauncherError,
        match="Refusing to stop external service"
    ):

        launcher.stop_service("registry", 10.0)

    shutdown.assert_not_called()


def test_stop_already_stopped(monkeypatch):

    monkeypatch.setattr(
        launcher,
        "find_managed",
        Mock(return_value=None)
    )

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        Mock(return_value={"state": "STOPPED"})
    )

    shutdown = Mock()

    monkeypatch.setattr(
        launcher,
        "request_shutdown",
        shutdown
    )

    launcher.stop_service("registry", 10.0)

    shutdown.assert_not_called()


# Start Managed Service
def test_start_already_running(monkeypatch):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        Mock(return_value={"state": "MANAGED_UP"})
    )

    assert launcher.start_service(
        "registry",
        10.0
    ) is False


@pytest.mark.parametrize(
    "state",
    [
        "EXTERNAL_UP",
        "PORT_CONFLICT",
        "MANAGED_NOT_READY"
    ]
)
def test_start_blocked(monkeypatch, state):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        Mock(return_value={"state": state})
    )

    with pytest.raises(
        launcher.LauncherError,
        match="Cannot start"
    ):

        launcher.start_service("registry", 10.0)


def test_start_managed_service(monkeypatch):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        Mock(return_value={"state": "STOPPED"})
    )

    token = uuid4()

    monkeypatch.setattr(
        launcher,
        "uuid4",
        lambda: token
    )

    process = Mock()
    popen = Mock(return_value=process)
    wait = Mock()

    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        popen
    )

    monkeypatch.setattr(
        launcher,
        "wait_for_start",
        wait
    )

    assert launcher.start_service(
        "registry",
        10.0
    ) is True

    popen.assert_called_once()

    assert popen.call_args.args[0] == [
        sys.executable,
        "-m",
        "scripts.service_runner",
        "registry",
        "--token",
        str(token)
    ]

    assert popen.call_args.kwargs["cwd"] == (
        launcher.PROJECT_ROOT
    )

    wait.assert_called_once_with(
        "registry",
        token,
        process,
        10.0
    )

    assert (
        launcher.LOG_DIRECTORY
        / f"registry.{token}.log"
    ).is_file()


def test_start_failure_cleanup(monkeypatch):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        Mock(return_value={"state": "STOPPED"})
    )

    token = uuid4()

    monkeypatch.setattr(
        launcher,
        "uuid4",
        lambda: token
    )

    process = Mock()
    process.poll.return_value = None

    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        Mock(return_value=process)
    )

    monkeypatch.setattr(
        launcher,
        "wait_for_start",
        Mock(
            side_effect=launcher.LauncherError(
                "Startup timed out"
            )
        )
    )

    shutdown = Mock()

    monkeypatch.setattr(
        launcher,
        "request_shutdown",
        shutdown
    )

    with pytest.raises(
        launcher.LauncherError,
        match="Startup timed out"
    ):

        launcher.start_service("registry", 10.0)

    shutdown.assert_called_once_with(
        "registry",
        token
    )

    process.wait.assert_called_once_with(
        timeout=10.0
    )

    process.kill.assert_not_called()
    process.terminate.assert_not_called()


# Startup Readiness
def test_wait_for_start_ready(monkeypatch):

    token = uuid4()

    process = Mock()
    process.poll.return_value = None

    metadata = {"token": str(token)}

    monkeypatch.setattr(
        launcher,
        "find_managed",
        Mock(return_value=(metadata, process))
    )

    monkeypatch.setattr(
        launcher,
        "healthy",
        Mock(return_value=True)
    )

    assert launcher.wait_for_start(
        "registry",
        token,
        process,
        10.0
    ) == metadata


def test_wait_for_start_process_exited():

    process = Mock()
    process.poll.return_value = 1
    process.returncode = 1

    with pytest.raises(
        launcher.LauncherError,
        match="exited with code 1"
    ):

        launcher.wait_for_start(
            "registry",
            uuid4(),
            process,
            10.0
        )


def test_wait_for_start_timeout(monkeypatch):

    process = Mock()
    process.poll.return_value = None

    monkeypatch.setattr(
        launcher,
        "find_managed",
        Mock(return_value=None)
    )

    monkeypatch.setattr(
        launcher.time,
        "monotonic",
        Mock(side_effect=[0.0, 11.0])
    )

    with pytest.raises(
        launcher.LauncherError,
        match="Startup timed out"
    ):

        launcher.wait_for_start(
            "registry",
            uuid4(),
            process,
            10.0
        )


# Start and Stop Ordering
def test_service_order():

    assert launcher.START_ORDER == (
        "registry",
        "resource_manager",
        "vector_proc",
        "setup"
    )

    assert launcher.STOP_ORDER == tuple(
        reversed(launcher.START_ORDER)
    )


def test_start_all_order(monkeypatch):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        lambda name: {
            "name": name,
            "state": "STOPPED"
        }
    )

    start = Mock(return_value=True)

    monkeypatch.setattr(
        launcher,
        "start_service",
        start
    )

    launcher.start_all(10.0)

    assert start.call_args_list == [
        call(name, 10.0)
        for name in launcher.START_ORDER
    ]


def test_stop_all_order(monkeypatch):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        lambda name: {
            "name": name,
            "state": "MANAGED_UP"
        }
    )

    stop = Mock()

    monkeypatch.setattr(
        launcher,
        "stop_service",
        stop
    )

    launcher.stop_all(10.0)

    assert stop.call_args_list == [
        call(name, 10.0)
        for name in launcher.STOP_ORDER
    ]


@pytest.mark.parametrize(
    "state",
    ["EXTERNAL_UP", "PORT_CONFLICT"]
)
def test_start_all_preflight(monkeypatch, state):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        lambda name: {
            "name": name,
            "state": (
                state if name == "setup"
                else "STOPPED"
            )
        }
    )

    start = Mock()

    monkeypatch.setattr(
        launcher,
        "start_service",
        start
    )

    with pytest.raises(
        launcher.LauncherError,
        match="Startup blocked"
    ):

        launcher.start_all(10.0)

    start.assert_not_called()


@pytest.mark.parametrize(
    "state",
    ["EXTERNAL_UP", "PORT_CONFLICT"]
)
def test_stop_all_preflight(monkeypatch, state):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        lambda name: {
            "name": name,
            "state": (
                state if name == "registry"
                else "MANAGED_UP"
            )
        }
    )

    stop = Mock()

    monkeypatch.setattr(
        launcher,
        "stop_service",
        stop
    )

    with pytest.raises(
        launcher.LauncherError,
        match="Shutdown blocked"
    ):

        launcher.stop_all(10.0)

    stop.assert_not_called()


# Startup Rollback
def test_startup_rollback(monkeypatch):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        lambda name: {
            "name": name,
            "state": "STOPPED"
        }
    )

    start = Mock(
        side_effect=[
            True,
            True,
            launcher.LauncherError(
                "Synthetic startup failure"
            )
        ]
    )

    stop = Mock()

    monkeypatch.setattr(
        launcher,
        "start_service",
        start
    )

    monkeypatch.setattr(
        launcher,
        "stop_service",
        stop
    )

    with pytest.raises(
        launcher.LauncherError,
        match="Synthetic startup failure"
    ):

        launcher.start_all(10.0)

    assert stop.call_args_list == [
        call("resource_manager", 10.0),
        call("registry", 10.0)
    ]


def test_rollback_preserves_existing_service(
    monkeypatch
):

    monkeypatch.setattr(
        launcher,
        "inspect_service",
        lambda name: {
            "name": name,
            "state": (
                "MANAGED_UP"
                if name == "registry"
                else "STOPPED"
            )
        }
    )

    start = Mock(
        side_effect=[
            False,
            True,
            launcher.LauncherError("Failure")
        ]
    )

    stop = Mock()

    monkeypatch.setattr(
        launcher,
        "start_service",
        start
    )

    monkeypatch.setattr(
        launcher,
        "stop_service",
        stop
    )

    with pytest.raises(launcher.LauncherError):

        launcher.start_all(10.0)

    stop.assert_called_once_with(
        "resource_manager",
        10.0
    )


# Management Lock
def test_management_lock():

    path = (
        launcher.RUNTIME_DIRECTORY
        / "launcher.lock"
    )

    with launcher.ManagementLock():

        assert path.is_file()
        assert int(path.read_text()) > 0

    assert not path.exists()


def test_duplicate_management_lock():

    with launcher.ManagementLock():

        with pytest.raises(
            launcher.LauncherError,
            match="Another launcher operation"
        ):

            with launcher.ManagementLock():
                pytest.fail("Duplicate lock acquired")


def test_lock_exception_cleanup():

    path = (
        launcher.RUNTIME_DIRECTORY
        / "launcher.lock"
    )

    with pytest.raises(RuntimeError):

        with launcher.ManagementLock():

            raise RuntimeError("Synthetic error")

    assert not path.exists()


# CLI Parser
@pytest.mark.parametrize(
    "command",
    ["start", "stop", "status", "restart"]
)
def test_parser_valid(command):

    args = launcher.create_parser().parse_args([
        command
    ])

    assert args.command == command
    assert args.timeout == 120.0


def test_parser_custom_timeout():

    args = launcher.create_parser().parse_args([
        "start",
        "--timeout",
        "30"
    ])

    assert args.timeout == 30.0


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["unknown"],
        ["start", "--timeout", "invalid"]
    ]
)
def test_parser_invalid(arguments):

    with pytest.raises(SystemExit) as error:

        launcher.create_parser().parse_args(
            arguments
        )

    assert error.value.code == 2


@pytest.mark.parametrize(
    "timeout",
    ["0", "-1", "nan", "inf", "-inf"]
)
def test_main_invalid_timeout(monkeypatch, timeout):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "service_launcher",
            "start",
            f"--timeout={timeout}"
        ]
    )

    with pytest.raises(SystemExit) as error:

        launcher.main()

    assert error.value.code == 2


@pytest.mark.parametrize(
    "command",
    ["start", "stop", "status", "restart"]
)
def test_main_dispatch(monkeypatch, command):

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "service_launcher",
            command,
            "--timeout",
            "10"
        ]
    )

    operations = Mock()

    monkeypatch.setattr(
        launcher,
        "start_all",
        operations.start
    )

    monkeypatch.setattr(
        launcher,
        "stop_all",
        operations.stop
    )

    monkeypatch.setattr(
        launcher,
        "show_status",
        operations.status
    )

    assert launcher.main() == 0

    expected = {
        "start": [
            call.start(10.0),
            call.status()
        ],
        "stop": [
            call.stop(10.0),
            call.status()
        ],
        "status": [
            call.status()
        ],
        "restart": [
            call.stop(10.0),
            call.start(10.0),
            call.status()
        ]
    }

    assert operations.mock_calls == expected[command]


def test_main_failure(monkeypatch, capsys):

    monkeypatch.setattr(
        sys,
        "argv",
        ["service_launcher", "start"]
    )

    monkeypatch.setattr(
        launcher,
        "start_all",
        Mock(
            side_effect=launcher.LauncherError(
                "Synthetic failure"
            )
        )
    )

    assert launcher.main() == 1

    assert "ERROR: Synthetic failure" in (
        capsys.readouterr().err
    )
