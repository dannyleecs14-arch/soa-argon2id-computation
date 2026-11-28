# Base VectorProcService Exception
class VectorProcError(Exception):
    pass


# Job Exception
class JobError(VectorProcError):
    pass


# Invalid Job State Transition
class InvalidJobTransitionError(JobError):
    pass


# Invalid Job State
class InvalidJobStateError(JobError):
    pass


# Job Not Found
class JobNotFoundError(JobError):
    pass


# Job Already Exists
class JobAlreadyExistsError(JobError):
    pass


# Job Resource Exception
class JobResourceError(JobError):
    pass


# Job Result Not Found
class JobResultNotFoundError(JobError):
    pass


# Job Result Already Exists
class JobResultAlreadyExistsError(JobError):
    pass


# Concurrent Job Update
class ConcurrentJobUpdateError(JobError):
    pass


# Repository Exception
class RepositoryError(VectorProcError):
    pass


# Repository Data Integrity Exception
class RepositoryIntegrityError(RepositoryError):
    pass


# Job Input Not Found
class JobInputNotFoundError(JobError):
    pass


# Job Input Already Exists
class JobInputAlreadyExistsError(JobError):
    pass
