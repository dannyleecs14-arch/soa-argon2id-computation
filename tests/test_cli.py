import asyncio
import json

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from pydantic import ValidationError

from client import cli

from client.dataset import (
    load_dataset,
    create_workflow_request
)

from client.output import print_json, save_result

from common.models import HealthResponse
from common.setup_client import SetupResponseError

from engines.models import (
    Argon2Config,
    BatchRequest,
    HashInput
)

from services.setup.models import (
    WorkflowInfo,
    WorkflowStatus,
    WorkflowAccepted
)


@pytest.fixture
def batch():

    return BatchRequest(
        config=Argon2Config(
            memory_cost=8192,
            time_cost=1,
            parallelism=1
        ),
        records=[
            HashInput(
                record_id=f"record-{i}",
                password=f"synthetic-{i}"
            )
            for i in range(3)
        ]
    )


@pytest.fixture
def dataset_path(tmp_path, batch):

    path = tmp_path / "dataset.json"

    path.write_text(
        batch.model_dump_json(),
        encoding="utf-8"
    )

    return path


@pytest.fixture
def workflow(dataset_path):

    return WorkflowInfo.from_request(
        create_workflow_request(dataset_path)
    )


@pytest.fixture
def mock_setup(monkeypatch):

    client = AsyncMock()

    client.__aenter__.return_value = client
    client.__aexit__.return_value = False

    monkeypatch.setattr(
        cli,
        "SetupClient",
        lambda *args, **kwargs: client
    )

    return client


# ============================================================
# Argument Parser
# ============================================================

@pytest.mark.parametrize(
    "command",
    [
        "health",
        "services",
        "resources",
        "submit",
        "run",
        "list",
        "status",
        "watch",
        "result",
        "compensate"
    ]
)
def test_command_help(command):

    with pytest.raises(SystemExit) as error:

        cli.create_parser().parse_args(
            [command, "--help"]
        )

    assert error.value.code == 0


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "1.5", "abc"]
)
def test_invalid_worker_count(value):

    with pytest.raises(SystemExit) as error:

        cli.create_parser().parse_args([
            "submit",
            "--dataset", "dataset.json",
            "--workers", value
        ])

    assert error.value.code == 2


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "nan", "inf", "-inf", "abc"]
)
def test_invalid_timeout(value):

    with pytest.raises(SystemExit) as error:

        cli.create_parser().parse_args([
            "run",
            "--dataset", "dataset.json",
            "--timeout", value
        ])

    assert error.value.code == 2


def test_missing_command():

    with pytest.raises(SystemExit) as error:
        cli.create_parser().parse_args([])

    assert error.value.code == 2


def test_invalid_uuid():

    with pytest.raises(SystemExit) as error:

        cli.create_parser().parse_args([
            "status",
            "invalid-uuid"
        ])

    assert error.value.code == 2


def test_status_filter():

    args = cli.create_parser().parse_args([
        "list",
        "--status",
        "COMPLETED"
    ])

    assert args.status == WorkflowStatus.COMPLETED


def test_invalid_status_filter():

    with pytest.raises(SystemExit):

        cli.create_parser().parse_args([
            "list",
            "--status",
            "INVALID"
        ])


# ============================================================
# Dataset Loading
# ============================================================

def test_load_dataset(dataset_path, batch):

    assert load_dataset(dataset_path) == batch


def test_load_utf8_bom(tmp_path, batch):

    path = tmp_path / "bom.json"

    path.write_text(
        batch.model_dump_json(),
        encoding="utf-8-sig"
    )

    assert load_dataset(path) == batch


def test_missing_dataset(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_dataset(tmp_path / "missing.json")


def test_invalid_dataset_json(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text(
        "invalid-json",
        encoding="utf-8"
    )

    with pytest.raises(ValidationError):

        load_dataset(path)


def test_invalid_dataset_structure(tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text(
        "{}",
        encoding="utf-8"
    )

    with pytest.raises(ValidationError):

        load_dataset(path)


def test_create_workflow_request(dataset_path):

    request = create_workflow_request(
        dataset_path,
        workers=2,
        timeout_seconds=100.0,
        poll_interval_seconds=0.5
    )

    assert request.workers == 2
    assert request.total_records == 3
    assert request.timeout_seconds == 100.0
    assert request.poll_interval_seconds == 0.5
    assert request.required_memory_bytes == 16 * 1024**2


def test_excessive_workers(dataset_path):

    with pytest.raises(ValidationError):

        create_workflow_request(
            dataset_path,
            workers=4
        )


# ============================================================
# JSON Output
# ============================================================

def test_print_dictionary(capsys):

    print_json({"status": "UP"})

    assert json.loads(
        capsys.readouterr().out
    ) == {"status": "UP"}


def test_print_model(capsys):

    model = HealthResponse(
        service="Setup",
        status="UP"
    )

    print_json(model)

    assert json.loads(
        capsys.readouterr().out
    ) == model.model_dump(mode="json")


def test_print_model_list(capsys):

    models = [
        HealthResponse(
            service=name,
            status="UP"
        )
        for name in ("Setup", "VectorProc")
    ]

    print_json(models)

    assert json.loads(
        capsys.readouterr().out
    ) == [
        model.model_dump(mode="json")
        for model in models
    ]


def test_save_result(tmp_path, workflow):

    path = tmp_path / "nested" / "result.json"

    saved = save_result(workflow, path)

    assert saved == path.resolve()

    assert WorkflowInfo.model_validate_json(
        path.read_text(encoding="utf-8")
    ) == workflow

    assert path.read_bytes().endswith(b"\n")


def test_save_without_overwrite(tmp_path, workflow):

    path = tmp_path / "result.json"

    save_result(workflow, path)

    original = path.read_bytes()

    with pytest.raises(FileExistsError):

        save_result(workflow, path)

    assert path.read_bytes() == original


def test_save_with_overwrite(tmp_path, workflow):

    path = tmp_path / "result.json"

    path.write_text("old content")

    save_result(
        workflow,
        path,
        overwrite=True
    )

    assert WorkflowInfo.model_validate_json(
        path.read_text(encoding="utf-8")
    ) == workflow


# ============================================================
# Workflow Commands
# ============================================================

def test_submit(
    mock_setup,
    dataset_path,
    capsys
):

    workflow_id = uuid4()

    accepted = WorkflowAccepted(
        workflow_id=workflow_id,
        status_url=f"/workflows/{workflow_id}",
        result_url=f"/workflows/{workflow_id}/result"
    )

    mock_setup.submit_workflow.return_value = accepted

    result = cli.main([
        "submit",
        "--dataset", str(dataset_path),
        "--workers", "2"
    ])

    assert result == cli.SUCCESS

    mock_setup.submit_workflow.assert_awaited_once()

    submitted = (
        mock_setup.submit_workflow.call_args.args[0]
    )

    assert submitted.workers == 2
    assert submitted.total_records == 3

    mock_setup.get_workflow.assert_not_awaited()

    assert json.loads(
        capsys.readouterr().out
    )["workflow_id"] == str(workflow_id)


def test_list(mock_setup, workflow, capsys):

    mock_setup.list_workflows.return_value = [
        workflow
    ]

    assert cli.main(["list"]) == cli.SUCCESS

    mock_setup.list_workflows.assert_awaited_once_with(
        None
    )

    assert len(json.loads(
        capsys.readouterr().out
    )) == 1


def test_list_filtered(mock_setup):

    mock_setup.list_workflows.return_value = []

    assert cli.main([
        "list",
        "--status", "FAILED"
    ]) == cli.SUCCESS

    mock_setup.list_workflows.assert_awaited_once_with(
        WorkflowStatus.FAILED
    )


def test_status(mock_setup, workflow, capsys):

    mock_setup.get_workflow.return_value = workflow

    assert cli.main([
        "status",
        str(workflow.workflow_id)
    ]) == cli.SUCCESS

    assert json.loads(
        capsys.readouterr().out
    )["status"] == "CREATED"


def test_missing_dataset_exit_code(
    mock_setup,
    tmp_path
):

    assert cli.main([
        "submit",
        "--dataset",
        str(tmp_path / "missing.json")
    ]) == cli.INVALID_INPUT

    mock_setup.submit_workflow.assert_not_awaited()


def test_existing_output_prevents_submission(
    mock_setup,
    dataset_path,
    tmp_path
):

    output = tmp_path / "existing.json"

    output.write_text("existing")

    assert cli.main([
        "run",
        "--dataset", str(dataset_path),
        "--output", str(output)
    ]) == cli.INVALID_INPUT

    mock_setup.submit_workflow.assert_not_awaited()

    assert output.read_text() == "existing"


# ============================================================
# Monitoring
# ============================================================

def test_watch_completed(mock_setup, capsys):

    workflow_id = uuid4()

    terminal = SimpleNamespace(
        status=WorkflowStatus.COMPLETED,
        is_terminal=True
    )

    mock_setup.get_workflow.return_value = terminal

    result = asyncio.run(
        cli.watch_workflow(
            mock_setup,
            workflow_id,
            timeout=1.0,
            poll_interval=0.1
        )
    )

    assert result is terminal

    assert "COMPLETED" in (
        capsys.readouterr().out
    )


def test_watch_state_changes(mock_setup, capsys):

    workflow_id = uuid4()

    active = SimpleNamespace(
        status=WorkflowStatus.MONITORING,
        is_terminal=False
    )

    terminal = SimpleNamespace(
        status=WorkflowStatus.COMPLETED,
        is_terminal=True
    )

    mock_setup.get_workflow.side_effect = [
        active,
        active,
        terminal
    ]

    result = asyncio.run(
        cli.watch_workflow(
            mock_setup,
            workflow_id,
            timeout=1.0,
            poll_interval=0.001
        )
    )

    assert result is terminal

    output = capsys.readouterr().out

    assert output.count("MONITORING") == 1
    assert output.count("COMPLETED") == 1


def test_watch_timeout(mock_setup):

    mock_setup.get_workflow.return_value = (
        SimpleNamespace(
            status=WorkflowStatus.MONITORING,
            is_terminal=False
        )
    )

    with pytest.raises(TimeoutError):

        asyncio.run(
            cli.watch_workflow(
                mock_setup,
                uuid4(),
                timeout=0.01,
                poll_interval=0.002
            )
        )


# ============================================================
# Error Handling
# ============================================================

@pytest.mark.parametrize(
    "status_code",
    [404, 409, 422, 500, 503, 504]
)
def test_http_error(
    mock_setup,
    capsys,
    status_code
):

    request = httpx.Request(
        "GET",
        "http://setup.test/workflows"
    )

    response = httpx.Response(
        status_code,
        request=request
    )

    mock_setup.list_workflows.side_effect = (
        httpx.HTTPStatusError(
            "Synthetic error",
            request=request,
            response=response
        )
    )

    assert cli.main(["list"]) == cli.OPERATION_FAILED

    assert str(status_code) in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("Connection failed"),
        httpx.ReadTimeout("Read timeout"),
        SetupResponseError("Invalid response")
    ]
)
def test_service_error(mock_setup, error):

    mock_setup.list_workflows.side_effect = error

    assert cli.main(["list"]) == cli.OPERATION_FAILED


def test_monitoring_timeout_exit_code(mock_setup):

    mock_setup.get_workflow.side_effect = TimeoutError

    assert cli.main([
        "watch",
        str(uuid4())
    ]) == cli.WORKFLOW_TIMEOUT


def test_client_context_cleanup(mock_setup):

    mock_setup.list_workflows.return_value = []

    assert cli.main(["list"]) == cli.SUCCESS

    mock_setup.__aenter__.assert_awaited_once()
    mock_setup.__aexit__.assert_awaited_once()


def test_client_cleanup_after_error(mock_setup):

    mock_setup.list_workflows.side_effect = (
        httpx.ConnectError("Synthetic error")
    )

    assert cli.main(["list"]) == cli.OPERATION_FAILED

    mock_setup.__aexit__.assert_awaited_once()



# Final CLI Coverage Tests

from datetime import datetime, UTC
from common.config import APP_VERSION
from common.models import ServiceRecord


@pytest.fixture
def final_discovery_clients(monkeypatch):

    registry = AsyncMock()
    resource = AsyncMock()
    vector = AsyncMock()
    setup = AsyncMock()

    clients = {
        "ResourceManager": resource,
        "VectorProc": vector,
        "Setup": setup
    }

    async def discover(name, version=None):

        now = datetime.now(UTC)

        return [
            ServiceRecord(
                id=1,
                name=name,
                url=f"http://{name.lower()}.test/",
                version=APP_VERSION,
                created_at=now,
                updated_at=now
            )
        ]

    registry.discover.side_effect = discover

    for name, client in clients.items():

        client.health_check.return_value = HealthResponse(
            service=name,
            status="UP"
        )

    resource.get_status.return_value = HealthResponse(
        service="ResourceManager",
        status="UP"
    )

    resource.get_system_status.return_value = HealthResponse(
        service="System",
        status="UP"
    )

    for name, instance in (
        ("RegistryClient", registry),
        ("ResourceManagerClient", resource),
        ("VectorProcClient", vector),
        ("SetupClient", setup)
    ):

        monkeypatch.setattr(
            cli,
            name,
            lambda *args, instance=instance, **kwargs: instance
        )

    return registry, resource, vector, setup


@pytest.mark.parametrize(
    "command",
    ["health", "services", "resources"]
)
def test_final_discovery_commands(
    final_discovery_clients,
    command,
    capsys
):

    registry, resource, vector, setup = (
        final_discovery_clients
    )

    assert cli.main([command]) == cli.SUCCESS

    payload = json.loads(capsys.readouterr().out)

    registry.close.assert_awaited_once()

    if command == "services":
        assert len(payload) == 3

    elif command == "resources":
        assert "resources" in payload
        assert "system" in payload
        resource.close.assert_awaited_once()

    else:
        assert payload["registry_discovery"] == "UP"
        assert len(payload["services"]) == 3
        resource.close.assert_awaited_once()
        vector.close.assert_awaited_once()
        setup.close.assert_awaited_once()


def test_final_unhealthy_service(
    final_discovery_clients
):

    registry, resource, vector, setup = (
        final_discovery_clients
    )

    setup.health_check.return_value = HealthResponse(
        service="Setup",
        status="DOWN"
    )

    assert cli.main(["health"]) == cli.OPERATION_FAILED

    registry.close.assert_awaited_once()
    resource.close.assert_awaited_once()
    vector.close.assert_awaited_once()
    setup.close.assert_awaited_once()


def test_final_missing_discovery(
    final_discovery_clients
):

    registry = final_discovery_clients[0]

    registry.discover.side_effect = None
    registry.discover.return_value = []

    assert cli.main(["resources"]) == cli.OPERATION_FAILED

    registry.close.assert_awaited_once()


@pytest.mark.parametrize("failed", [False, True])
def test_final_run(
    mock_setup,
    dataset_path,
    monkeypatch,
    failed
):

    workflow_id = uuid4()

    mock_setup.submit_workflow.return_value = (
        WorkflowAccepted(
            workflow_id=workflow_id,
            status_url=f"/workflows/{workflow_id}",
            result_url=f"/workflows/{workflow_id}/result"
        )
    )

    status = (
        WorkflowStatus.FAILED
        if failed
        else WorkflowStatus.COMPLETED
    )

    terminal = SimpleNamespace(
        status=status,
        is_terminal=True
    )

    mock_setup.get_workflow.return_value = terminal

    mock_setup.get_result.return_value = {
        "result": "synthetic"
    }

    monkeypatch.setattr(
        cli,
        "print_json",
        lambda value: None
    )

    result = cli.main([
        "run",
        "--dataset", str(dataset_path)
    ])

    if failed:

        assert result == cli.WORKFLOW_FAILED
        mock_setup.get_result.assert_not_awaited()

    else:

        assert result == cli.SUCCESS
        mock_setup.get_result.assert_awaited_once_with(
            workflow_id
        )

    mock_setup.__aexit__.assert_awaited_once()


@pytest.mark.parametrize(
    "status, expected",
    [
        (WorkflowStatus.COMPLETED, cli.SUCCESS),
        (WorkflowStatus.FAILED, cli.WORKFLOW_FAILED)
    ]
)
def test_final_watch(
    mock_setup,
    monkeypatch,
    status,
    expected
):

    workflow_id = uuid4()

    mock_setup.get_workflow.return_value = (
        SimpleNamespace(
            status=status,
            is_terminal=True
        )
    )

    monkeypatch.setattr(
        cli,
        "print_json",
        lambda value: None
    )

    assert cli.main([
        "watch", str(workflow_id)
    ]) == expected


@pytest.mark.parametrize("save", [False, True])
def test_final_result(
    mock_setup,
    workflow,
    tmp_path,
    monkeypatch,
    save
):

    metrics = HealthResponse(
        service="Metrics",
        status="UP"
    )

    result = SimpleNamespace(
        job_result=SimpleNamespace(
            result=SimpleNamespace(
                metrics=metrics
            )
        )
    )

    mock_setup.get_result.return_value = result

    saved = []

    def save_result(value, path, overwrite):

        saved.append((value, path, overwrite))

        return path

    monkeypatch.setattr(
        cli,
        "save_result",
        save_result
    )

    monkeypatch.setattr(
        cli,
        "print_json",
        lambda value: None
    )

    args = [
        "result",
        str(workflow.workflow_id)
    ]

    output = tmp_path / "result.json"

    if save:
        args.extend(["--output", str(output)])

    assert cli.main(args) == cli.SUCCESS

    mock_setup.get_result.assert_awaited_once_with(
        workflow.workflow_id
    )

    if save:
        assert saved == [(result, output, False)]
    else:
        assert saved == []


@pytest.mark.parametrize(
    "status, expected",
    [
        ("COMPLETED", cli.SUCCESS),
        ("DEFERRED", cli.OPERATION_FAILED)
    ]
)
def test_final_compensation(
    mock_setup,
    monkeypatch,
    status,
    expected
):

    workflow_id = uuid4()

    mock_setup.compensate.return_value = (
        SimpleNamespace(
            compensation_status=SimpleNamespace(
                value=status
            )
        )
    )

    monkeypatch.setattr(
        cli,
        "print_json",
        lambda value: None
    )

    assert cli.main([
        "compensate",
        str(workflow_id)
    ]) == expected

    mock_setup.compensate.assert_awaited_once_with(
        workflow_id
    )


def test_final_positive_float():

    assert cli.positive_float("2.5") == 2.5

