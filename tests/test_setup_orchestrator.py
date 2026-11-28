import asyncio

from datetime import datetime, UTC
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from common.config import APP_VERSION
from common.models import ServiceRecord

from engines.models import (
    Argon2Config,
    BatchRequest,
    HashInput
)

from engines.executor import BatchExecutor

from services.resource_manager.models import (
    AvailabilityResponse
)

from services.vector_proc.models import (
    JobInfo,
    JobStatus,
    JobResult,
    ExecutionAccepted
)

from services.vector_proc.state_machine import (
    JobStateMachine
)

from services.setup.models import (
    WorkflowRequest,
    WorkflowStatus,
    CompensationStatus
)

from services.setup.orchestrator import (
    WorkflowOrchestrator
)


# Test Complete Workflow with Real Computation
def test_complete_workflow():

    async def operation():

        batch = BatchRequest(
            config=Argon2Config(
                memory_cost=8 * 1024,
                time_cost=1,
                parallelism=1
            ),
            records=[
                HashInput(
                    record_id=f"record-{i}",
                    password=f"synthetic-password-{i}"
                )
                for i in range(3)
            ]
        )

        request = WorkflowRequest(
            batch=batch,
            workers=1,
            timeout_seconds=10.0,
            poll_interval_seconds=0.1
        )

        registry = AsyncMock()
        resource = AsyncMock()
        vector = AsyncMock()

        remote = {}

        # Dynamic Service Discovery
        async def discover(name, version=None):

            endpoints = {
                "VectorProc": (
                    1,
                    "http://vector-proc.test/"
                ),
                "ResourceManager": (
                    2,
                    "http://resource-manager.test/"
                )
            }

            service_id, url = endpoints[name]

            now = datetime.now(UTC)

            return [
                ServiceRecord(
                    id=service_id,
                    name=name,
                    url=url,
                    version=APP_VERSION,
                    created_at=now,
                    updated_at=now
                )
            ]

        registry.discover.side_effect = discover

        # Available Computing Resources
        async def availability(
            workers,
            cpu_threads,
            memory_bytes
        ):

            return AvailabilityResponse(
                total_workers=2,
                allocated_workers=0,
                total_cpu_threads=8,
                allocated_cpu_threads=0,
                total_memory_bytes=2048 * 1024**2,
                allocated_memory_bytes=0,
                requested_workers=workers,
                requested_cpu_threads=cpu_threads,
                requested_memory_bytes=memory_bytes
            )

        resource.check_availability.side_effect = (
            availability
        )

        # Create Job at Actual Invocation Time
        async def create_job(job_request):

            remote["job"] = JobInfo.from_request(
                job_request
            )

            return remote["job"].model_copy(
                deep=True
            )

        vector.create_job.side_effect = create_job

        # Allocate Resources
        async def allocate(job_id):

            assert remote["job"].job_id == job_id

            remote["job"] = JobStateMachine.transition(
                remote["job"],
                JobStatus.ALLOCATED,
                allocation_id=uuid4()
            )

            return remote["job"].model_copy(
                deep=True
            )

        vector.allocate.side_effect = allocate

        # Initialize Job
        async def initialize(job_id, initialization):

            assert remote["job"].job_id == job_id

            remote["batch"] = (
                initialization.batch.model_copy(
                    deep=True
                )
            )

            remote["job"] = JobStateMachine.transition(
                remote["job"],
                JobStatus.INITIALIZED
            )

            return remote["job"].model_copy(
                deep=True
            )

        vector.initialize.side_effect = initialize

        # Execute Real Argon2id Computation
        async def execute(job_id):

            assert remote["job"].job_id == job_id

            remote["job"] = JobStateMachine.transition(
                remote["job"],
                JobStatus.RUNNING
            )

            result = await asyncio.to_thread(
                BatchExecutor().execute,
                remote["batch"],
                workers=request.workers
            )

            remote["job"] = JobStateMachine.transition(
                remote["job"],
                JobStatus.COMPLETED
            )

            remote["result"] = JobResult(
                job_id=job_id,
                result=result,
                completed_at=remote["job"].finished_at
            )

            remote["job"] = (
                JobStateMachine.release_resources(
                    remote["job"]
                )
            )

            return ExecutionAccepted(
                job_id=job_id,
                status_url=f"/jobs/{job_id}",
                result_url=f"/jobs/{job_id}/result"
            )

        vector.execute.side_effect = execute

        # Retrieve Current Job
        async def get_job(job_id):

            assert remote["job"].job_id == job_id

            return remote["job"].model_copy(
                deep=True
            )

        vector.get_job.side_effect = get_job

        # Retrieve Computation Result
        async def get_result(job_id):

            assert remote["result"].job_id == job_id

            return remote["result"].model_copy(
                deep=True
            )

        vector.get_result.side_effect = get_result

        # Replace HTTP Clients
        with (
            patch(
                "services.setup.orchestrator.RegistryClient",
                return_value=registry
            ),
            patch(
                "services.setup.orchestrator.ResourceManagerClient",
                return_value=resource
            ),
            patch(
                "services.setup.orchestrator.VectorProcClient",
                return_value=vector
            )
        ):

            orchestrator = WorkflowOrchestrator()

            created = orchestrator.create_workflow(
                request
            )

            completed = await (
                orchestrator.execute_workflow(
                    created.workflow_id
                )
            )

            print("\nWORKFLOW EVENTS")

            for event in completed.events:

                print(
                    event.timestamp.isoformat(),
                    event.status.value,
                    event.message
                )

            assert (
                completed.status
                == WorkflowStatus.COMPLETED
            ), completed.error_message

            assert (
                completed.compensation_status
                == CompensationStatus.NOT_REQUIRED
            )

            result = orchestrator.get_result(
                created.workflow_id
            )

            assert result.resources_released

            assert result.job_result.result.algorithm == (
                "argon2id"
            )

            assert result.job_result.result.metrics.total_records == 3

            assert len(
                result.job_result.result.results
            ) == 3

            assert (
                completed.started_at
                <= result.job_result.completed_at
                <= completed.finished_at
            )

            for item in result.job_result.result.results:

                assert item.encoded_hash.startswith(
                    "$argon2id$"
                )

            assert created.workflow_id not in (
                orchestrator._requests
            )

            assert created.workflow_id not in (
                orchestrator._active
            )

            registry.close.assert_awaited_once()
            resource.close.assert_awaited_once()
            vector.close.assert_awaited_once()

            print("\nREAL COMPUTATION METRICS")

            print(
                result.job_result.result.metrics
                .model_dump_json(indent=2)
            )

            print("\nCOMPLETE WORKFLOW TEST PASSED")

    asyncio.run(operation())

# EXTENDED ORCHESTRATOR TESTS

import httpx
import pytest

from services.setup.exceptions import (
    WorkflowNotFoundError,
    InvalidWorkflowStateError
)

S = WorkflowStatus
C = CompensationStatus
J = JobStatus

MIB = 1024 ** 2


# Reusable Workflow Request
@pytest.fixture
def workflow_request():

    return WorkflowRequest(
        batch=BatchRequest(
            config=Argon2Config(
                memory_cost=8 * 1024,
                time_cost=1,
                parallelism=1
            ),
            records=[
                HashInput(
                    record_id=f"record-{i}",
                    password=f"synthetic-password-{i}"
                )
                for i in range(3)
            ]
        ),
        workers=1,
        timeout_seconds=10.0,
        poll_interval_seconds=0.1
    )


# Stateful Remote Service Simulation
class RemoteServices:

    def __init__(self):

        self.registry = AsyncMock()
        self.resource = AsyncMock()
        self.vector = AsyncMock()

        self.job = None
        self.batch = None
        self.result = None

        self.discovery_count = 1
        self.version = APP_VERSION

        self.total_workers = 2
        self.total_cpu_threads = 8
        self.total_memory_bytes = 2048 * MIB

        self.running_polls = 0
        self.release_polls = 0
        self.pending_completion = False

        self.registry.discover.side_effect = self.discover

        self.resource.check_availability.side_effect = (
            self.availability
        )

        self.vector.create_job.side_effect = self.create_job
        self.vector.allocate.side_effect = self.allocate
        self.vector.initialize.side_effect = self.initialize
        self.vector.execute.side_effect = self.execute
        self.vector.get_job.side_effect = self.get_job
        self.vector.get_result.side_effect = self.get_result
        self.vector.release.side_effect = self.release
        self.vector.fail.side_effect = self.fail

    async def discover(self, name, version=None):

        endpoints = {
            "VectorProc": "http://vector-proc.test/",
            "ResourceManager": "http://resource-manager.test/"
        }

        now = datetime.now(UTC)

        return [
            ServiceRecord(
                id=i + 1,
                name=name,
                url=endpoints[name],
                version=self.version,
                created_at=now,
                updated_at=now
            )
            for i in range(self.discovery_count)
        ]

    async def availability(
        self,
        workers,
        cpu_threads,
        memory_bytes
    ):

        return AvailabilityResponse(
            total_workers=self.total_workers,
            allocated_workers=0,
            total_cpu_threads=self.total_cpu_threads,
            allocated_cpu_threads=0,
            total_memory_bytes=self.total_memory_bytes,
            allocated_memory_bytes=0,
            requested_workers=workers,
            requested_cpu_threads=cpu_threads,
            requested_memory_bytes=memory_bytes
        )

    def snapshot(self):
        return self.job.model_copy(deep=True)

    async def create_job(self, request):

        self.job = JobInfo.from_request(request)

        return self.snapshot()

    async def allocate(self, job_id):

        assert job_id == self.job.job_id

        self.job = JobStateMachine.transition(
            self.job,
            J.ALLOCATED,
            allocation_id=uuid4()
        )

        return self.snapshot()

    async def initialize(self, job_id, request):

        assert job_id == self.job.job_id

        self.batch = request.batch.model_copy(
            deep=True
        )

        self.job = JobStateMachine.transition(
            self.job,
            J.INITIALIZED
        )

        return self.snapshot()

    async def execute(self, job_id):

        assert job_id == self.job.job_id

        self.job = JobStateMachine.transition(
            self.job,
            J.RUNNING
        )

        result = await asyncio.to_thread(
            BatchExecutor().execute,
            self.batch,
            workers=self.job.workers
        )

        self.pending_result = result
        self.pending_completion = True

        return ExecutionAccepted(
            job_id=job_id,
            status_url=f"/jobs/{job_id}",
            result_url=f"/jobs/{job_id}/result"
        )

    def complete(self):

        self.job = JobStateMachine.transition(
            self.job,
            J.COMPLETED
        )

        self.result = JobResult(
            job_id=self.job.job_id,
            result=self.pending_result,
            completed_at=self.job.finished_at
        )

        self.pending_completion = False

        if self.release_polls == 0:

            self.job = (
                JobStateMachine.release_resources(
                    self.job
                )
            )

    async def get_job(self, job_id):

        assert job_id == self.job.job_id

        if self.job.status == J.RUNNING:

            if self.running_polls > 0:

                self.running_polls -= 1

                return self.snapshot()

            if self.pending_completion:

                self.complete()

                return self.snapshot()

        if (
            self.job.status == J.COMPLETED
            and self.job.resources_allocated
        ):

            if self.release_polls > 0:

                self.release_polls -= 1

            else:

                self.job = (
                    JobStateMachine.release_resources(
                        self.job
                    )
                )

        return self.snapshot()

    async def get_result(self, job_id):

        assert self.result.job_id == job_id

        return self.result.model_copy(
            deep=True
        )

    async def release(self, job_id):

        assert job_id == self.job.job_id

        self.job = (
            JobStateMachine.release_resources(
                self.job
            )
        )

        return self.snapshot()

    async def fail(self, job_id, error_message):

        assert job_id == self.job.job_id

        self.job = JobStateMachine.transition(
            self.job,
            J.FAILED,
            error_message=error_message
        )

        if self.job.resources_allocated:

            self.job = (
                JobStateMachine.release_resources(
                    self.job
                )
            )

        self.pending_completion = False

        return self.snapshot()


@pytest.fixture
def remote(monkeypatch):

    services = RemoteServices()

    module = "services.setup.orchestrator"

    monkeypatch.setattr(
        f"{module}.RegistryClient",
        lambda *a, **k: services.registry
    )

    monkeypatch.setattr(
        f"{module}.ResourceManagerClient",
        lambda *a, **k: services.resource
    )

    monkeypatch.setattr(
        f"{module}.VectorProcClient",
        lambda *a, **k: services.vector
    )

    return services


@pytest.fixture
def orchestrator():
    return WorkflowOrchestrator()


def run_workflow(orchestrator, request):

    created = orchestrator.create_workflow(
        request
    )

    return asyncio.run(
        orchestrator.execute_workflow(
            created.workflow_id
        )
    )


# SO-001
def test_workflow_creation_extended(
    orchestrator,
    workflow_request
):

    workflow = orchestrator.create_workflow(
        workflow_request
    )

    assert workflow.status == S.CREATED
    assert workflow.job_id is None
    assert workflow.total_records == 3


# SO-002
def test_workflow_lookup_extended(
    orchestrator,
    workflow_request
):

    workflow = orchestrator.create_workflow(
        workflow_request
    )

    assert orchestrator.get_workflow(
        workflow.workflow_id
    ) == workflow


# SO-003
def test_workflow_not_found_extended(
    orchestrator
):

    with pytest.raises(WorkflowNotFoundError):

        orchestrator.get_workflow(uuid4())


# SO-004
def test_workflow_list_extended(
    orchestrator,
    workflow_request
):

    for _ in range(3):

        orchestrator.create_workflow(
            workflow_request
        )

    assert len(
        orchestrator.list_workflows()
    ) == 3

    assert len(
        orchestrator.list_workflows(S.CREATED)
    ) == 3

    assert orchestrator.list_workflows(
        S.COMPLETED
    ) == []


# SO-005
def test_workflow_copy_isolation(
    orchestrator,
    workflow_request
):

    workflow = orchestrator.create_workflow(
        workflow_request
    )

    workflow.events.clear()

    stored = orchestrator.get_workflow(
        workflow.workflow_id
    )

    assert len(stored.events) == 1


# SO-006
def test_result_unavailable_extended(
    orchestrator,
    workflow_request
):

    workflow = orchestrator.create_workflow(
        workflow_request
    )

    with pytest.raises(
        InvalidWorkflowStateError
    ):

        orchestrator.get_result(
            workflow.workflow_id
        )


# SO-007
def test_dynamic_remote_success(
    orchestrator,
    workflow_request,
    remote
):

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.COMPLETED, (
        workflow.error_message
    )

    assert workflow.compensation_status == C.NOT_REQUIRED

    assert remote.job.status == J.COMPLETED
    assert not remote.job.resources_allocated

    result = orchestrator.get_result(
        workflow.workflow_id
    )

    assert result.resources_released
    assert result.job_result.job_id == workflow.job_id

    assert [
        event.status for event in workflow.events
    ] == [
        S.CREATED,
        S.DISCOVERING,
        S.CHECKING_RESOURCES,
        S.CREATING_JOB,
        S.ALLOCATING,
        S.INITIALIZING,
        S.EXECUTING,
        S.MONITORING,
        S.COLLECTING,
        S.RELEASING,
        S.COMPLETED
    ]


# SO-008
def test_discovered_services_extended(
    orchestrator,
    workflow_request,
    remote
):

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.COMPLETED, (
        workflow.error_message
    )

    assert str(
        workflow.services.vector_proc_url
    ) == "http://vector-proc.test/"

    assert str(
        workflow.services.resource_manager_url
    ) == "http://resource-manager.test/"


# SO-009
def test_exact_resource_requirements(
    orchestrator,
    workflow_request,
    remote
):

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.COMPLETED, (
        workflow.error_message
    )

    remote.resource.check_availability.assert_awaited_once_with(
        workers=1,
        cpu_threads=1,
        memory_bytes=8 * MIB
    )


# SO-010
@pytest.mark.parametrize("count", [0, 2])
def test_discovery_failure_extended(
    orchestrator,
    workflow_request,
    remote,
    count
):

    remote.discovery_count = count

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.FAILED
    assert workflow.compensation_status == C.NOT_REQUIRED

    remote.vector.create_job.assert_not_awaited()


# SO-011
def test_discovery_wrong_version(
    orchestrator,
    workflow_request,
    remote
):

    remote.version = "99.0.0"

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.FAILED

    remote.vector.create_job.assert_not_awaited()


# SO-012
def test_discovery_network_failure(
    orchestrator,
    workflow_request,
    remote
):

    remote.registry.discover.side_effect = (
        httpx.ConnectError("Synthetic failure")
    )

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.FAILED

    assert workflow.compensation_status == C.NOT_REQUIRED

    remote.registry.close.assert_awaited_once()


# SO-013
@pytest.mark.parametrize(
    "resource_name",
    ["workers", "cpu", "memory"]
)
def test_capacity_failure_extended(
    orchestrator,
    workflow_request,
    remote,
    resource_name
):

    request = workflow_request.model_copy(
        deep=True
    )

    if resource_name == "workers":

        request.workers = 3

    elif resource_name == "cpu":

        request.batch.config.parallelism = 4
        remote.total_cpu_threads = 2

    else:

        remote.total_memory_bytes = MIB

    workflow = run_workflow(
        orchestrator,
        request
    )

    assert workflow.status == S.FAILED
    assert workflow.compensation_status == C.NOT_REQUIRED

    remote.vector.create_job.assert_not_awaited()


# SO-014
def test_create_response_lost_extended(
    orchestrator,
    workflow_request,
    remote
):

    async def lost_response(request):

        await remote.create_job(request)

        raise httpx.ReadTimeout(
            "Synthetic response loss"
        )

    remote.vector.create_job.side_effect = (
        lost_response
    )

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.FAILED
    assert workflow.job_id is None
    assert workflow.compensation_status == C.DEFERRED

    assert remote.job is not None


# SO-015
@pytest.mark.parametrize(
    "operation",
    ["allocate", "initialize"]
)
def test_remote_failure_compensation(
    orchestrator,
    workflow_request,
    remote,
    operation
):

    getattr(
        remote.vector,
        operation
    ).side_effect = httpx.ConnectError(
        "Synthetic remote failure"
    )

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.FAILED

    assert workflow.compensation_status == C.COMPLETED

    assert remote.job.status == J.FAILED
    assert not remote.job.resources_allocated

    remote.vector.fail.assert_awaited_once()


# SO-016
def test_running_state_monitoring(
    orchestrator,
    workflow_request,
    remote
):

    remote.running_polls = 2

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.COMPLETED, (
        workflow.error_message
    )

    assert remote.vector.get_job.await_count >= 3


# SO-017
def test_resource_release_monitoring(
    orchestrator,
    workflow_request,
    remote
):

    remote.release_polls = 2

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.COMPLETED, (
        workflow.error_message
    )

    assert not remote.job.resources_allocated

    assert remote.vector.get_job.await_count >= 4


# SO-018
def test_completed_workflow_rerun_rejected(
    orchestrator,
    workflow_request,
    remote
):

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.COMPLETED, (
        workflow.error_message
    )

    with pytest.raises(
        InvalidWorkflowStateError
    ):

        asyncio.run(
            orchestrator.execute_workflow(
                workflow.workflow_id
            )
        )


# SO-019
def test_completed_compensation_rejected(
    orchestrator,
    workflow_request,
    remote
):

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.COMPLETED, (
        workflow.error_message
    )

    with pytest.raises(
        InvalidWorkflowStateError
    ):

        asyncio.run(
            orchestrator.retry_compensation(
                workflow.workflow_id
            )
        )


# SO-020
@pytest.mark.parametrize("fail", [False, True])
def test_workflow_cleanup_extended(
    orchestrator,
    workflow_request,
    remote,
    fail
):

    if fail:

        remote.discovery_count = 0

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    expected = S.FAILED if fail else S.COMPLETED

    assert workflow.status == expected, (
        workflow.error_message
    )

    assert workflow.workflow_id not in (
        orchestrator._requests
    )

    assert workflow.workflow_id not in (
        orchestrator._active
    )

    remote.registry.close.assert_awaited_once()

    if not fail:

        remote.resource.close.assert_awaited_once()
        remote.vector.close.assert_awaited_once()


# SO-021
def test_workflow_timeout_extended(
    orchestrator,
    workflow_request,
    remote
):

    request = workflow_request.model_copy(
        deep=True
    )

    request.timeout_seconds = 0.2

    remote.running_polls = 10000

    workflow = run_workflow(
        orchestrator,
        request
    )

    assert workflow.status == S.FAILED

    assert workflow.error_message == (
        "Workflow deadline exceeded"
    )

    assert workflow.compensation_status == C.DEFERRED

    remote.vector.fail.assert_not_awaited()

    assert remote.job.resources_allocated


# SO-022
def test_retry_deferred_compensation_extended(
    orchestrator,
    workflow_request,
    remote
):

    request = workflow_request.model_copy(
        deep=True
    )

    request.timeout_seconds = 0.2

    remote.running_polls = 10000

    workflow = run_workflow(
        orchestrator,
        request
    )

    assert workflow.status == S.FAILED
    assert workflow.compensation_status == C.DEFERRED

    remote.running_polls = 0

    reconciled = asyncio.run(
        orchestrator.retry_compensation(
            workflow.workflow_id
        )
    )

    assert reconciled.status == S.FAILED
    assert reconciled.compensation_status == C.COMPLETED

    assert not remote.job.resources_allocated


# SO-023
def test_result_copy_isolation_extended(
    orchestrator,
    workflow_request,
    remote
):

    workflow = run_workflow(
        orchestrator,
        workflow_request
    )

    assert workflow.status == S.COMPLETED, (
        workflow.error_message
    )

    result = orchestrator.get_result(
        workflow.workflow_id
    )

    result.job_result.result.results.clear()

    stored = orchestrator.get_result(
        workflow.workflow_id
    )

    assert len(
        stored.job_result.result.results
    ) == 3


# SO-024
def test_duplicate_execution_extended(
    orchestrator,
    workflow_request,
    remote
):

    async def operation():

        entered = asyncio.Event()
        proceed = asyncio.Event()

        original_discover = remote.discover

        async def discover(name, version=None):

            entered.set()
            await proceed.wait()

            return await original_discover(
                name,
                version
            )

        remote.registry.discover.side_effect = discover

        created = orchestrator.create_workflow(
            workflow_request
        )

        task = asyncio.create_task(
            orchestrator.execute_workflow(
                created.workflow_id
            )
        )

        try:

            await asyncio.wait_for(
                entered.wait(),
                timeout=2.0
            )

            with pytest.raises(
                InvalidWorkflowStateError
            ):

                await orchestrator.execute_workflow(
                    created.workflow_id
                )

        finally:

            proceed.set()

            result = await task

        assert result.status == S.COMPLETED, (
            result.error_message
        )

        remote.vector.execute.assert_awaited_once()

    asyncio.run(operation())
