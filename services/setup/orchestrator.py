import asyncio
import logging

from contextlib import AsyncExitStack
from time import perf_counter
from uuid import UUID

from pydantic import ValidationError

from common.config import APP_VERSION, REGISTRY_URL
from common.registry_client import RegistryClient
from common.resource_manager_client import ResourceManagerClient
from common.vector_proc_client import VectorProcClient

from services.vector_proc.models import (
    JobInitializeRequest,
    JobStatus
)

from services.setup.models import (
    WorkflowRequest,
    WorkflowInfo,
    WorkflowServices,
    WorkflowStatus,
    WorkflowResult,
    CompensationStatus
)

from services.setup.state_machine import WorkflowStateMachine

from services.setup.exceptions import (
    WorkflowNotFoundError,
    InvalidWorkflowStateError,
    ServiceDiscoveryError,
    WorkflowResourceError,
    WorkflowExecutionError,
    WorkflowTimeoutError,
    WorkflowIntegrityError
)


logger = logging.getLogger(__name__)

S = WorkflowStatus
C = CompensationStatus


# Workflow Orchestrator
class WorkflowOrchestrator:

    def __init__(
        self,
        registry_url: str = REGISTRY_URL
    ) -> None:

        self._registry_url = registry_url

        self._workflows: dict[UUID, WorkflowInfo] = {}
        self._requests: dict[UUID, WorkflowRequest] = {}
        self._results: dict[UUID, WorkflowResult] = {}
        self._active: set[UUID] = set()


    # Create Workflow
    def create_workflow(
        self,
        request: WorkflowRequest
    ) -> WorkflowInfo:

        request = WorkflowRequest.model_validate(
            request.model_dump()
        )

        workflow = WorkflowInfo.from_request(request)

        self._workflows[workflow.workflow_id] = workflow
        self._requests[workflow.workflow_id] = request

        return workflow.model_copy(deep=True)


    # Get Workflow
    def get_workflow(
        self,
        workflow_id: UUID
    ) -> WorkflowInfo:

        workflow = self._workflows.get(workflow_id)

        if workflow is None:
            raise WorkflowNotFoundError(
                f"Workflow {workflow_id} not found"
            )

        return workflow.model_copy(deep=True)


    # List Workflows
    def list_workflows(
        self,
        status: WorkflowStatus | None = None
    ) -> list[WorkflowInfo]:

        return [
            workflow.model_copy(deep=True)
            for workflow in self._workflows.values()
            if status is None or workflow.status == status
        ]


    # Get Workflow Result
    def get_result(
        self,
        workflow_id: UUID
    ) -> WorkflowResult:

        workflow = self.get_workflow(workflow_id)

        if workflow.status != S.COMPLETED:
            raise InvalidWorkflowStateError(
                "Workflow result is not available"
            )

        result = self._results.get(workflow_id)

        if result is None:
            raise WorkflowIntegrityError(
                "Completed workflow result is missing"
            )

        return result.model_copy(deep=True)


    # Update Workflow State
    def _transition(
        self,
        workflow_id: UUID,
        status: WorkflowStatus,
        **kwargs
    ) -> WorkflowInfo:

        workflow = WorkflowStateMachine.transition(
            self.get_workflow(workflow_id),
            status,
            **kwargs
        )

        self._workflows[workflow_id] = workflow

        return workflow.model_copy(deep=True)


    # Update Compensation State
    def _compensation(
        self,
        workflow_id: UUID,
        status: CompensationStatus,
        message: str
    ) -> WorkflowInfo:

        workflow = WorkflowStateMachine.update_compensation(
            self.get_workflow(workflow_id),
            status,
            message=message
        )

        self._workflows[workflow_id] = workflow

        return workflow.model_copy(deep=True)


    # Discover Required Services
    async def _discover(
        self,
        registry: RegistryClient
    ) -> WorkflowServices:

        endpoints = {}

        for name in ("VectorProc", "ResourceManager"):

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
                raise ServiceDiscoveryError(
                    f"Expected one registered {name} service"
                )

            endpoints[name] = candidates[0].url

        return WorkflowServices(
            registry_url=self._registry_url,
            vector_proc_url=endpoints["VectorProc"],
            resource_manager_url=endpoints["ResourceManager"]
        )


    # Validate Remote Job Configuration
    @staticmethod
    def _validate_job(
        workflow: WorkflowInfo,
        job,
        expected_status: JobStatus | None = None
    ) -> None:

        if (
            workflow.job_id is not None
            and workflow.job_id != job.job_id
        ):
            raise WorkflowIntegrityError(
                "Remote job identity does not match workflow"
            )

        if (
            job.workers != workflow.workers
            or job.total_records != workflow.total_records
            or job.config != workflow.config
        ):
            raise WorkflowIntegrityError(
                "Remote job configuration does not match workflow"
            )

        if (
            expected_status is not None
            and job.status != expected_status
        ):
            raise WorkflowIntegrityError(
                "Unexpected remote job status"
            )


    # Monitor Real Computation
    async def _monitor(
        self,
        client: VectorProcClient,
        workflow_id: UUID,
        poll_interval: float
    ):

        workflow = self.get_workflow(workflow_id)

        while True:

            job = await client.get_job(workflow.job_id)

            self._validate_job(workflow, job)

            if job.status == JobStatus.COMPLETED:
                return job

            if job.status == JobStatus.FAILED:
                raise WorkflowExecutionError(
                    "Remote computation failed"
                )

            if job.status not in {
                JobStatus.INITIALIZED,
                JobStatus.RUNNING
            }:
                raise WorkflowIntegrityError(
                    "Unexpected computation state"
                )

            await asyncio.sleep(poll_interval)


    # Compensate Failed Workflow
    async def _compensate(
        self,
        workflow_id: UUID,
        client: VectorProcClient | None
    ) -> WorkflowInfo:

        workflow = self.get_workflow(workflow_id)

        if workflow.compensation_status != C.PENDING:
            return workflow

        if client is None or workflow.job_id is None:

            return self._compensation(
                workflow_id,
                C.DEFERRED,
                "Remote job identity could not be confirmed"
            )

        try:

            job = await client.get_job(workflow.job_id)

            self._validate_job(workflow, job)

            if job.status == JobStatus.RUNNING:

                return self._compensation(
                    workflow_id,
                    C.DEFERRED,
                    "Remote computation is still running"
                )

            if job.status in {
                JobStatus.CREATED,
                JobStatus.ALLOCATED,
                JobStatus.INITIALIZED
            }:

                job = await client.fail(
                    workflow.job_id,
                    "Workflow execution failed"
                )

                self._validate_job(
                    workflow,
                    job,
                    JobStatus.FAILED
                )

            if job.status not in {
                JobStatus.FAILED,
                JobStatus.COMPLETED
            }:
                raise WorkflowIntegrityError(
                    "Remote job is not terminal"
                )

            if job.resources_allocated:

                job = await client.release(workflow.job_id)

                self._validate_job(workflow, job)

            if job.resources_allocated:

                return self._compensation(
                    workflow_id,
                    C.DEFERRED,
                    "Remote resources remain allocated"
                )

            return self._compensation(
                workflow_id,
                C.COMPLETED,
                "Remote job reconciled and resources released"
            )

        except Exception as error:

            logger.warning(
                "Compensation failed: workflow=%s error=%s",
                workflow_id,
                type(error).__name__
            )

            return self._compensation(
                workflow_id,
                C.FAILED,
                "Remote resource cleanup could not be confirmed"
            )


    # Execute Complete Workflow
    async def execute_workflow(
        self,
        workflow_id: UUID
    ) -> WorkflowInfo:

        workflow = self.get_workflow(workflow_id)

        if (
            workflow.status != S.CREATED
            or workflow_id in self._active
        ):
            raise InvalidWorkflowStateError(
                "Workflow cannot be executed again"
            )

        self._active.add(workflow_id)

        request = self._requests[workflow_id]

        started = perf_counter()

        vector = None

        try:

            async with AsyncExitStack() as stack:

                try:

                    async with asyncio.timeout(
                        request.timeout_seconds
                    ):

                        self._transition(
                            workflow_id,
                            S.DISCOVERING
                        )

                        registry = RegistryClient(
                            self._registry_url
                        )

                        stack.push_async_callback(
                            registry.close
                        )

                        services = await self._discover(
                            registry
                        )

                        vector = VectorProcClient(
                            str(services.vector_proc_url)
                        )

                        stack.push_async_callback(
                            vector.close
                        )

                        resource = ResourceManagerClient(
                            str(services.resource_manager_url)
                        )

                        stack.push_async_callback(
                            resource.close
                        )

                        self._transition(
                            workflow_id,
                            S.CHECKING_RESOURCES,
                            services=services
                        )

                        availability = await (
                            resource.check_availability(
                                workers=request.workers,
                                cpu_threads=(
                                    request.required_cpu_threads
                                ),
                                memory_bytes=(
                                    request.required_memory_bytes
                                )
                            )
                        )

                        if (
                            availability.requested_workers
                                != request.workers
                            or availability.requested_cpu_threads
                                != request.required_cpu_threads
                            or availability.requested_memory_bytes
                                != request.required_memory_bytes
                        ):
                            raise WorkflowIntegrityError(
                                "Resource response does not match request"
                            )

                        if not availability.available:

                            raise WorkflowResourceError(
                                "Insufficient computing resources"
                            )

                        self._transition(
                            workflow_id,
                            S.CREATING_JOB
                        )

                        job = await vector.create_job(
                            request.to_job_request()
                        )

                        workflow = self._transition(
                            workflow_id,
                            S.ALLOCATING,
                            job_id=job.job_id
                        )

                        self._validate_job(
                            workflow,
                            job,
                            JobStatus.CREATED
                        )

                        job = await vector.allocate(
                            workflow.job_id
                        )

                        self._validate_job(
                            workflow,
                            job,
                            JobStatus.ALLOCATED
                        )

                        self._transition(
                            workflow_id,
                            S.INITIALIZING
                        )

                        job = await vector.initialize(
                            workflow.job_id,
                            JobInitializeRequest(
                                batch=request.batch
                            )
                        )

                        self._validate_job(
                            workflow,
                            job,
                            JobStatus.INITIALIZED
                        )

                        self._transition(
                            workflow_id,
                            S.EXECUTING
                        )

                        await vector.execute(
                            workflow.job_id
                        )

                        self._transition(
                            workflow_id,
                            S.MONITORING
                        )

                        job = await self._monitor(
                            vector,
                            workflow_id,
                            request.poll_interval_seconds
                        )

                        self._transition(
                            workflow_id,
                            S.COLLECTING
                        )

                        result = await vector.get_result(
                            workflow.job_id
                        )

                        expected_ids = [
                            record.record_id
                            for record in request.batch.records
                        ]

                        actual_ids = [
                            record.record_id
                            for record in result.result.results
                        ]

                        if actual_ids != expected_ids:
                            raise WorkflowIntegrityError(
                                "Result record IDs do not match input"
                            )

                        self._transition(
                            workflow_id,
                            S.RELEASING
                        )

                        while job.resources_allocated:

                            await asyncio.sleep(
                                request.poll_interval_seconds
                            )

                            job = await vector.get_job(
                                workflow.job_id
                            )

                            self._validate_job(
                                workflow,
                                job,
                                JobStatus.COMPLETED
                            )

                        completed = (
                            WorkflowStateMachine.transition(
                                self.get_workflow(workflow_id),
                                S.COMPLETED
                            )
                        )

                        workflow_result = WorkflowResult(
                            workflow=completed,
                            job_result=result,
                            duration_seconds=(
                                perf_counter() - started
                            ),
                            resources_released=True
                        )

                        self._results[workflow_id] = (
                            workflow_result
                        )

                        self._workflows[workflow_id] = (
                            completed
                        )

                except asyncio.CancelledError:

                    self._transition(
                        workflow_id,
                        S.FAILED,
                        error_message="Workflow cancelled"
                    )

                    if (
                        self.get_workflow(workflow_id)
                        .compensation_status == C.PENDING
                    ):
                        self._compensation(
                            workflow_id,
                            C.DEFERRED,
                            "Cancelled workflow requires reconciliation"
                        )

                    raise

                except Exception as error:

                    if isinstance(error, TimeoutError):
                        message = "Workflow deadline exceeded"
                    else:
                        message = (
                            f"Workflow failed: "
                            f"{type(error).__name__}"
                        )

                    logger.warning(
                        "Workflow failed: id=%s error=%s",
                        workflow_id,
                        type(error).__name__
                    )

                    if isinstance(error, ValidationError):

                        details = error.errors(
                            include_input=False,
                            include_context=False,
                            include_url=False
                        )

                        logger.warning(
                            "Validation diagnostics: "
                            "workflow=%s state=%s model=%s errors=%s",
                            workflow_id,
                            self.get_workflow(workflow_id).status.value,
                            error.title,
                            [
                                {
                                    "location": item["loc"],
                                    "type": item["type"]
                                }
                                for item in details
                            ]
                        )

                    self._transition(
                        workflow_id,
                        S.FAILED,
                        error_message=message
                    )

                    await self._compensate(
                        workflow_id,
                        vector
                    )

            return self.get_workflow(workflow_id)

        finally:

            self._requests.pop(
                workflow_id,
                None
            )

            self._active.discard(workflow_id)


    # Retry Deferred Compensation
    async def retry_compensation(
        self,
        workflow_id: UUID
    ) -> WorkflowInfo:

        workflow = self.get_workflow(workflow_id)

        if workflow_id in self._active:
            raise InvalidWorkflowStateError(
                "Workflow is still active"
            )

        if workflow.status != S.FAILED:
            raise InvalidWorkflowStateError(
                "Only failed workflows support compensation"
            )

        if workflow.compensation_status not in {
            C.FAILED,
            C.DEFERRED,
            C.PENDING
        }:
            raise InvalidWorkflowStateError(
                "Compensation retry is not required"
            )

        self._active.add(workflow_id)

        try:

            self._compensation(
                workflow_id,
                C.PENDING,
                "Retrying resource reconciliation"
            )

            if workflow.services is None:
                return await self._compensate(
                    workflow_id,
                    None
                )

            client = VectorProcClient(
                str(workflow.services.vector_proc_url)
            )

            try:

                return await self._compensate(
                    workflow_id,
                    client
                )

            finally:

                await client.close()

        finally:

            self._active.discard(workflow_id)
