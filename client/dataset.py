from pathlib import Path

from engines.models import BatchRequest

from services.setup.models import WorkflowRequest


def load_dataset(path: Path) -> BatchRequest:

    return BatchRequest.model_validate_json(
        path.read_text(encoding="utf-8-sig")
    )


def create_workflow_request(
    path: Path,
    workers: int = 1,
    timeout_seconds: float = 7200.0,
    poll_interval_seconds: float = 1.0
) -> WorkflowRequest:

    return WorkflowRequest(
        batch=load_dataset(path),
        workers=workers,
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds
    )
