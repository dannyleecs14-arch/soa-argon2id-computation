import asyncio
import json

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from scripts import service_runner as runner


# Service Configuration
@pytest.mark.parametrize(
    "name, application, variable, port",
    [
        (
            "registry",
            "services.registry.main:app",
            "REGISTRY_PORT",
            8001
        ),
        (
            "resource_manager",
            "services.resource_manager.main:app",
            "RESOURCE_MANAGER_PORT",
            8003
        ),
        (
            "vector_proc",
            "services.vector_proc.main:app",
            "VECTOR_PROC_PORT",
            8002
        ),
        (
            "setup",
            "services.setup.main:app",
            "SETUP_PORT",
            8000
        )
    ]
)
def test_default_configuration(
    monkeypatch,
    name,
    application,
    variable,
    port
):

    monkeypatch.delenv(variable, raising=False)

    assert runner.get_service_configuration(name) == (
        application,
        port
    )


@pytest.mark.parametrize(
    "name, variable",
    [
        ("registry", "REGISTRY_PORT"),
        ("resource_manager", "RESOURCE_MANAGER_PORT"),
        ("vector_proc", "VECTOR_PROC_PORT"),
        ("setup", "SETUP_PORT")
    ]
)
def test_custom_port(monkeypatch, name, variable):

    monkeypatch.setenv(variable, "18080")

    _, port = runner.get_service_configuration(name)

    assert port == 18080


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "65536", "abc", "1.5", ""]
)
def test_invalid_port(monkeypatch, value):

    monkeypatch.setenv("REGISTRY_PORT", value)

    with pytest.raises(ValueError):
        runner.get_service_configuration("registry")


@pytest.mark.parametrize("value", ["1", "65535"])
def test_port_boundaries(monkeypatch, value):

    monkeypatch.setenv("REGISTRY_PORT", value)

    _, port = runner.get_service_configuration(
        "registry"
    )

    assert port == int(value)


def test_unknown_service():

    with pytest.raises(KeyError):
        runner.get_service_configuration("unknown")


# Atomic JSON
def test_write_json(tmp_path):

    path = tmp_path / "metadata.json"

    payload = {
        "service": "registry",
        "pid": 1234,
        "token": str(uuid4())
    }

    runner.write_json(path, payload)

    assert path.is_file()

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == payload

    assert not path.with_suffix(".tmp").exists()


def test_write_json_replace(tmp_path):

    path = tmp_path / "metadata.json"

    runner.write_json(path, {"version": 1})
    runner.write_json(path, {"version": 2})

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == {"version": 2}

    assert not path.with_suffix(".tmp").exists()


def test_write_json_unicode(tmp_path):

    path = tmp_path / "unicode.json"

    payload = {
        "message": "\u6e2c\u8a66"
    }

    runner.write_json(path, payload)

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == payload


# Shutdown Request Validation
def test_missing_shutdown_request(tmp_path):

    path = tmp_path / "missing.json"

    assert not runner.shutdown_requested(
        path,
        uuid4()
    )


def test_valid_shutdown_request(tmp_path):

    token = uuid4()

    path = tmp_path / "shutdown.json"

    runner.write_json(
        path,
        {"token": str(token)}
    )

    assert runner.shutdown_requested(
        path,
        token
    )


def test_wrong_shutdown_token(tmp_path):

    path = tmp_path / "shutdown.json"

    runner.write_json(
        path,
        {"token": str(uuid4())}
    )

    assert not runner.shutdown_requested(
        path,
        uuid4()
    )


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "invalid-json",
        "null",
        "[]",
        "true",
        "123",
        '"text"',
        "{}",
        '{"token": null}',
        '{"token": 123}'
    ]
)
def test_invalid_shutdown_request(
    tmp_path,
    content
):

    path = tmp_path / "shutdown.json"

    path.write_text(
        content,
        encoding="utf-8"
    )

    assert not runner.shutdown_requested(
        path,
        uuid4()
    )


def test_invalid_shutdown_encoding(tmp_path):

    path = tmp_path / "shutdown.json"

    path.write_bytes(b"\xff\xfe\xff")

    assert not runner.shutdown_requested(
        path,
        uuid4()
    )


# Shutdown Watcher
def test_watch_shutdown_valid(tmp_path):

    token = uuid4()
    path = tmp_path / "shutdown.json"

    runner.write_json(
        path,
        {"token": str(token)}
    )

    server = SimpleNamespace(
        should_exit=False
    )

    asyncio.run(
        runner.watch_shutdown(
            server,
            path,
            token
        )
    )

    assert server.should_exit is True


def test_watch_already_stopping(tmp_path):

    server = SimpleNamespace(
        should_exit=True
    )

    asyncio.run(
        runner.watch_shutdown(
            server,
            tmp_path / "missing.json",
            uuid4()
        )
    )

    assert server.should_exit is True


def test_watch_delayed_request(
    monkeypatch,
    tmp_path
):

    token = uuid4()

    path = tmp_path / "shutdown.json"

    server = SimpleNamespace(
        should_exit=False
    )

    async def publish_request(delay):

        assert delay == 0.25

        runner.write_json(
            path,
            {"token": str(token)}
        )

    mocked_sleep = AsyncMock(
        side_effect=publish_request
    )

    monkeypatch.setattr(
        runner.asyncio,
        "sleep",
        mocked_sleep
    )

    asyncio.run(
        runner.watch_shutdown(
            server,
            path,
            token
        )
    )

    assert server.should_exit is True

    mocked_sleep.assert_awaited_once_with(0.25)


# Managed Service Lifecycle
@pytest.mark.parametrize(
    "name",
    tuple(runner.SERVICES)
)
def test_service_lifecycle(
    monkeypatch,
    tmp_path,
    name
):

    token = uuid4()

    monkeypatch.setattr(
        runner,
        "RUNTIME_DIRECTORY",
        tmp_path
    )

    monkeypatch.setenv(
        "SOA_HOST",
        "127.0.0.1"
    )

    application, variable, port = (
        runner.SERVICES[name]
    )

    monkeypatch.delenv(
        variable,
        raising=False
    )

    metadata_path = (
        tmp_path / f"{name}.{token}.json"
    )

    shutdown_path = (
        tmp_path / f"{name}.{token}.stop.json"
    )

    class FakeServer:

        def __init__(self, config):

            assert config.app == application
            assert config.port == port
            assert config.host == "127.0.0.1"
            assert config.workers == 1
            assert config.lifespan == "on"

            self.should_exit = False
            self.started = False

        async def serve(self):

            assert metadata_path.is_file()

            metadata = json.loads(
                metadata_path.read_text(
                    encoding="utf-8"
                )
            )

            assert metadata["service"] == name
            assert metadata["token"] == str(token)
            assert metadata["port"] == port
            assert metadata["application"] == application
            assert metadata["pid"] > 0
            assert metadata["process_created_at"] > 0

            runner.write_json(
                shutdown_path,
                {"token": str(token)}
            )

            self.started = True

            async with asyncio.timeout(3):

                while not self.should_exit:
                    await asyncio.sleep(0.01)

    monkeypatch.setattr(
        runner.uvicorn,
        "Server",
        FakeServer
    )

    asyncio.run(
        runner.run_service(name, token)
    )

    assert not metadata_path.exists()
    assert not shutdown_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_service_startup_failure(
    monkeypatch,
    tmp_path
):

    monkeypatch.setattr(
        runner,
        "RUNTIME_DIRECTORY",
        tmp_path
    )

    class FakeServer:

        def __init__(self, config):
            self.should_exit = False
            self.started = False

        async def serve(self):
            return

    monkeypatch.setattr(
        runner.uvicorn,
        "Server",
        FakeServer
    )

    with pytest.raises(
        RuntimeError,
        match="failed to start"
    ):

        asyncio.run(
            runner.run_service(
                "registry",
                uuid4()
            )
        )

    assert list(tmp_path.iterdir()) == []


def test_service_exception_cleanup(
    monkeypatch,
    tmp_path
):

    monkeypatch.setattr(
        runner,
        "RUNTIME_DIRECTORY",
        tmp_path
    )

    class FakeServer:

        def __init__(self, config):
            self.should_exit = False
            self.started = False

        async def serve(self):
            raise RuntimeError("Synthetic startup failure")

    monkeypatch.setattr(
        runner.uvicorn,
        "Server",
        FakeServer
    )

    with pytest.raises(
        RuntimeError,
        match="Synthetic startup failure"
    ):

        asyncio.run(
            runner.run_service(
                "registry",
                uuid4()
            )
        )

    assert list(tmp_path.iterdir()) == []


# Argument Parser
@pytest.mark.parametrize(
    "name",
    tuple(runner.SERVICES)
)
def test_parser_valid(name):

    token = uuid4()

    args = runner.create_parser().parse_args([
        name,
        "--token",
        str(token)
    ])

    assert args.service == name
    assert args.token == token


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["registry"],
        ["registry", "--token", "invalid"],
        ["unknown", "--token", str(uuid4())]
    ]
)
def test_parser_invalid(arguments):

    with pytest.raises(SystemExit) as error:

        runner.create_parser().parse_args(
            arguments
        )

    assert error.value.code == 2
