# Base Setup Service Exception
class SetupError(Exception):
    pass


# Workflow Exception
class WorkflowError(SetupError):
    pass


# Workflow Not Found
class WorkflowNotFoundError(WorkflowError):
    pass


# Invalid Workflow State
class InvalidWorkflowStateError(WorkflowError):
    pass


# Invalid Workflow Transition
class InvalidWorkflowTransitionError(WorkflowError):
    pass


# Service Discovery Failure
class ServiceDiscoveryError(WorkflowError):
    pass


# Insufficient Computing Resources
class WorkflowResourceError(WorkflowError):
    pass


# Remote Job Execution Failure
class WorkflowExecutionError(WorkflowError):
    pass


# Workflow Timeout
class WorkflowTimeoutError(WorkflowError):
    pass


# Invalid Remote Response
class WorkflowIntegrityError(WorkflowError):
    pass


# Compensation Failure
class WorkflowCompensationError(WorkflowError):
    pass
