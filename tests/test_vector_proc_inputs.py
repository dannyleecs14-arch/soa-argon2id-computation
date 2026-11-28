import sqlite3

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from uuid import uuid4

import pytest

from engines.models import (
    Argon2Config,
    BatchRequest,
    HashInput
)

from engines.executor import BatchExecutor

from services.vector_proc.models import (
    JobCreateRequest,
    JobInfo,
    JobStatus,
    JobResult
)

from services.vector_proc.repository import JobRepository
from services.vector_proc.state_machine import JobStateMachine

from services.vector_proc.exceptions import (
    JobInputNotFoundError,
    JobInputAlreadyExistsError,
    JobNotFoundError,
    InvalidJobStateError,
    ConcurrentJobUpdateError,
    RepositoryError,
    RepositoryIntegrityError
)


@pytest.fixture
def repository(tmp_path):

    return JobRepository(
        tmp_path / "inputs_test.db"
    )


@pytest.fixture
def batch():

    return BatchRequest(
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


@pytest.fixture
def job(repository, batch):

    job = JobInfo.from_request(
        JobCreateRequest(
            workers=1,
            total_records=batch.total_records,
            config=batch.config
        )
    )

    repository.create_job(job)

    allocated = JobStateMachine.transition(
        job,
        JobStatus.ALLOCATED,
        allocation_id=uuid4()
    )

    repository.update_job(
        allocated,
        expected_revision=0
    )

    return allocated


def initialize(repository, job, batch):

    return repository.initialize_job(
        job.job_id,
        batch,
        expected_revision=1
    )


def start(repository, job, batch):

    initialize(
        repository,
        job,
        batch
    )

    current, revision = (
        repository.get_job_with_revision(
            job.job_id
        )
    )

    running = JobStateMachine.transition(
        current,
        JobStatus.RUNNING
    )

    repository.update_job(
        running,
        expected_revision=revision
    )

    return running


# VPI-001
def test_input_table_exists(repository):

    with closing(
        sqlite3.connect(repository.database_path)
    ) as connection:

        row = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' "
            "AND name = 'job_inputs'"
        ).fetchone()

    assert row is not None


# VPI-002
def test_initialize_job(repository, job, batch):

    assert initialize(
        repository,
        job,
        batch
    ) == 2

    stored, revision = (
        repository.get_job_with_revision(
            job.job_id
        )
    )

    assert stored.status == JobStatus.INITIALIZED
    assert stored.resources_allocated
    assert stored.allocation_id == job.allocation_id
    assert revision == 2

    assert repository.has_input(job.job_id)
    assert repository.get_input(job.job_id) == batch


# VPI-003
def test_input_persistence(repository, job, batch):

    initialize(repository, job, batch)

    reopened = JobRepository(
        repository.database_path
    )

    assert reopened.has_input(job.job_id)

    assert reopened.get_input(
        job.job_id
    ) == batch


# VPI-004
def test_missing_input(repository, job):

    assert not repository.has_input(job.job_id)

    with pytest.raises(JobInputNotFoundError):

        repository.get_input(job.job_id)


# VPI-005
def test_missing_job(repository, batch):

    with pytest.raises(JobNotFoundError):

        repository.initialize_job(
            uuid4(),
            batch,
            expected_revision=0
        )


# VPI-006
def test_duplicate_input(repository, job, batch):

    initialize(repository, job, batch)

    with pytest.raises(JobInputAlreadyExistsError):

        repository.initialize_job(
            job.job_id,
            batch,
            expected_revision=2
        )

    assert repository.get_input(job.job_id) == batch


# VPI-007
def test_stale_revision(repository, job, batch):

    with pytest.raises(ConcurrentJobUpdateError):

        repository.initialize_job(
            job.job_id,
            batch,
            expected_revision=0
        )

    assert not repository.has_input(job.job_id)

    assert repository.get_job(job.job_id) == job


# VPI-008
def test_configuration_mismatch(repository, job, batch):

    wrong = batch.model_copy(deep=True)

    wrong.config.time_cost = 2

    with pytest.raises(RepositoryIntegrityError):

        initialize(repository, job, wrong)

    assert repository.get_job(job.job_id) == job

    assert not repository.has_input(job.job_id)


# VPI-009
def test_record_count_mismatch(repository, job, batch):

    wrong = BatchRequest(
        config=batch.config,
        records=batch.records[:1]
    )

    with pytest.raises(RepositoryIntegrityError):

        initialize(repository, job, wrong)

    assert repository.get_job(job.job_id) == job

    assert not repository.has_input(job.job_id)


# VPI-010
def test_created_job_cannot_initialize(
    repository,
    batch
):

    job = JobInfo.from_request(
        JobCreateRequest(
            workers=1,
            total_records=batch.total_records,
            config=batch.config
        )
    )

    repository.create_job(job)

    with pytest.raises(InvalidJobStateError):

        repository.initialize_job(
            job.job_id,
            batch,
            expected_revision=0
        )

    assert not repository.has_input(job.job_id)


# VPI-011
def test_active_input_cannot_be_deleted(
    repository,
    job,
    batch
):

    initialize(repository, job, batch)

    with pytest.raises(InvalidJobStateError):

        repository.delete_input(job.job_id)

    assert repository.has_input(job.job_id)


# VPI-012
def test_input_cleanup_on_failure(
    repository,
    job,
    batch
):

    initialize(repository, job, batch)

    current, revision = (
        repository.get_job_with_revision(
            job.job_id
        )
    )

    failed = JobStateMachine.transition(
        current,
        JobStatus.FAILED,
        error_message="Synthetic failure"
    )

    repository.update_job(
        failed,
        expected_revision=revision
    )

    assert not repository.has_input(job.job_id)

    assert repository.get_job(
        job.job_id
    ).status == JobStatus.FAILED

    with pytest.raises(JobInputNotFoundError):

        repository.get_input(job.job_id)


# VPI-013
def test_input_cleanup_on_completion(
    repository,
    job,
    batch
):

    running = start(
        repository,
        job,
        batch
    )

    stored_batch = repository.get_input(
        job.job_id
    )

    result = BatchExecutor().execute(
        stored_batch,
        workers=job.workers
    )

    completed = JobStateMachine.transition(
        running,
        JobStatus.COMPLETED
    )

    job_result = JobResult(
        job_id=job.job_id,
        result=result,
        completed_at=completed.finished_at
    )

    repository.complete_job(
        completed,
        job_result,
        expected_revision=3
    )

    assert not repository.has_input(job.job_id)

    assert repository.get_result(
        job.job_id
    ) == job_result

    assert repository.get_job(
        job.job_id
    ).status == JobStatus.COMPLETED


# VPI-014
def test_initialize_rollback(repository, job, batch):

    with closing(
        sqlite3.connect(repository.database_path)
    ) as connection:

        connection.execute("""
            CREATE TRIGGER reject_input
            BEFORE INSERT ON job_inputs
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Injected input failure'
                );
            END
        """)

        connection.commit()

    with pytest.raises(RepositoryError):

        initialize(repository, job, batch)

    stored, revision = (
        repository.get_job_with_revision(
            job.job_id
        )
    )

    assert stored == job
    assert revision == 1
    assert not repository.has_input(job.job_id)


# VPI-015
def test_failure_cleanup_rollback(
    repository,
    job,
    batch
):

    initialize(repository, job, batch)

    current, revision = (
        repository.get_job_with_revision(
            job.job_id
        )
    )

    with closing(
        sqlite3.connect(repository.database_path)
    ) as connection:

        connection.execute("""
            CREATE TRIGGER reject_input_delete
            BEFORE DELETE ON job_inputs
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Injected cleanup failure'
                );
            END
        """)

        connection.commit()

    failed = JobStateMachine.transition(
        current,
        JobStatus.FAILED,
        error_message="Synthetic failure"
    )

    with pytest.raises(RepositoryError):

        repository.update_job(
            failed,
            expected_revision=revision
        )

    assert repository.get_job_with_revision(
        job.job_id
    ) == (current, revision)

    assert repository.get_input(job.job_id) == batch


# VPI-016
def test_corrupted_input(repository, job, batch):

    initialize(repository, job, batch)

    with closing(
        sqlite3.connect(repository.database_path)
    ) as connection:

        connection.execute(
            "UPDATE job_inputs SET batch_json = ? "
            "WHERE job_id = ?",
            ("invalid-json", str(job.job_id))
        )

        connection.commit()

    with pytest.raises(RepositoryIntegrityError):

        repository.get_input(job.job_id)


# VPI-017
def test_delete_input_idempotency(
    repository,
    job,
    batch
):

    initialize(repository, job, batch)

    current, revision = (
        repository.get_job_with_revision(
            job.job_id
        )
    )

    failed = JobStateMachine.transition(
        current,
        JobStatus.FAILED,
        error_message="Synthetic failure"
    )

    repository.update_job(
        failed,
        expected_revision=revision
    )

    assert repository.delete_input(job.job_id) is False

    assert repository.delete_input(job.job_id) is False


# VPI-018
@pytest.mark.parametrize("attempt", range(5))
def test_concurrent_initialization(
    repository,
    job,
    batch,
    attempt
):

    count = 8
    barrier = Barrier(count, timeout=10)

    def operation(index):

        current, revision = (
            repository.get_job_with_revision(
                job.job_id
            )
        )

        barrier.wait()

        try:

            return repository.initialize_job(
                current.job_id,
                batch,
                expected_revision=revision
            )

        except ConcurrentJobUpdateError:

            return None

    with ThreadPoolExecutor(
        max_workers=count
    ) as executor:

        results = list(
            executor.map(
                operation,
                range(count)
            )
        )

    assert results.count(2) == 1

    assert results.count(None) == count - 1

    assert repository.get_input(job.job_id) == batch

    stored, revision = (
        repository.get_job_with_revision(
            job.job_id
        )
    )

    assert stored.status == JobStatus.INITIALIZED
    assert revision == 2


# VPI-019
def test_completion_rollback_preserves_input(
    repository,
    job,
    batch
):

    running = start(repository, job, batch)

    result = BatchExecutor().execute(
        batch,
        workers=job.workers
    )

    completed = JobStateMachine.transition(
        running,
        JobStatus.COMPLETED
    )

    job_result = JobResult(
        job_id=job.job_id,
        result=result,
        completed_at=completed.finished_at
    )

    with closing(
        sqlite3.connect(repository.database_path)
    ) as connection:

        connection.execute("""
            CREATE TRIGGER reject_result
            BEFORE INSERT ON job_results
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Injected result failure'
                );
            END
        """)

        connection.commit()

    with pytest.raises(RepositoryError):

        repository.complete_job(
            completed,
            job_result,
            expected_revision=3
        )

    assert repository.get_job(job.job_id) == running

    assert repository.get_input(job.job_id) == batch
