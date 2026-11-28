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

from services.vector_proc.state_machine import (
    JobStateMachine
)

from services.vector_proc.repository import (
    JobRepository
)

from services.vector_proc.exceptions import (
    JobNotFoundError,
    JobAlreadyExistsError,
    JobResultNotFoundError,
    JobResultAlreadyExistsError,
    InvalidJobStateError,
    ConcurrentJobUpdateError,
    RepositoryError,
    RepositoryIntegrityError
)


@pytest.fixture
def repository(tmp_path):

    return JobRepository(
        tmp_path / "vector_proc_test.db"
    )


@pytest.fixture
def job():

    return JobInfo.from_request(
        JobCreateRequest(
            workers=1,
            total_records=2,
            config=Argon2Config(
                memory_cost=8 * 1024,
                time_cost=1,
                parallelism=1
            )
        )
    )


def transition(
    repository,
    job_id,
    status,
    **kwargs
):

    current, revision = (
        repository.get_job_with_revision(
            job_id
        )
    )

    target = JobStateMachine.transition(
        current,
        status,
        **kwargs
    )

    new_revision = repository.update_job(
        target,
        expected_revision=revision
    )

    assert new_revision == revision + 1

    return target


def prepare_running(repository, job):

    repository.create_job(job)

    transition(
        repository,
        job.job_id,
        JobStatus.ALLOCATED,
        allocation_id=uuid4()
    )

    transition(
        repository,
        job.job_id,
        JobStatus.INITIALIZED
    )

    return transition(
        repository,
        job.job_id,
        JobStatus.RUNNING
    )


def make_result(job):

    batch = BatchRequest(
        config=job.config,
        records=[
            HashInput(
                record_id=f"record-{i}",
                password=f"synthetic-password-{i}"
            )
            for i in range(job.total_records)
        ]
    )

    batch_result = BatchExecutor().execute(
        batch,
        workers=job.workers
    )

    completed = JobStateMachine.transition(
        job,
        JobStatus.COMPLETED
    )

    result = JobResult(
        job_id=job.job_id,
        result=batch_result,
        completed_at=completed.finished_at
    )

    return completed, result


# VPR-001
def test_database_creation(repository):

    assert repository.database_path.exists()

    with closing(
        sqlite3.connect(repository.database_path)
    ) as connection:

        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table'"
            )
        }

        mode = connection.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0]

    assert "jobs" in tables
    assert "job_results" in tables
    assert mode.lower() == "wal"


# VPR-002
def test_create_job(repository, job):

    created = repository.create_job(job)

    assert created == job
    assert repository.get_job(job.job_id) == job

    stored, revision = (
        repository.get_job_with_revision(job.job_id)
    )

    assert stored == job
    assert revision == 0


# VPR-003
def test_duplicate_job(repository, job):

    repository.create_job(job)

    with pytest.raises(JobAlreadyExistsError):

        repository.create_job(job)

    assert len(repository.list_jobs()) == 1


# VPR-004
def test_missing_job(repository):

    with pytest.raises(JobNotFoundError):

        repository.get_job(uuid4())


# VPR-005
def test_missing_job_revision(repository):

    with pytest.raises(JobNotFoundError):

        repository.get_job_with_revision(uuid4())


# VPR-006
def test_empty_repository(repository):

    assert repository.list_jobs() == []

    for status in JobStatus:

        assert repository.list_jobs(status) == []


# VPR-007
def test_job_persistence(repository, job):

    repository.create_job(job)

    reopened = JobRepository(
        repository.database_path
    )

    assert reopened.get_job(job.job_id) == job


# VPR-008
def test_job_status_filter(repository, job):

    repository.create_job(job)

    other = JobInfo.from_request(
        JobCreateRequest(
            total_records=10
        )
    )

    repository.create_job(other)

    allocated = transition(
        repository,
        job.job_id,
        JobStatus.ALLOCATED,
        allocation_id=uuid4()
    )

    assert repository.list_jobs(
        JobStatus.ALLOCATED
    ) == [allocated]

    assert repository.list_jobs(
        JobStatus.CREATED
    ) == [other]


# VPR-009
def test_revision_progression(repository, job):

    prepare_running(repository, job)

    stored, revision = (
        repository.get_job_with_revision(job.job_id)
    )

    assert stored.status == JobStatus.RUNNING
    assert revision == 3


# VPR-010
def test_stale_revision(repository, job):

    repository.create_job(job)

    target = JobStateMachine.transition(
        job,
        JobStatus.ALLOCATED,
        allocation_id=uuid4()
    )

    assert repository.update_job(
        target,
        expected_revision=0
    ) == 1

    with pytest.raises(ConcurrentJobUpdateError):

        repository.update_job(
            target,
            expected_revision=0
        )

    stored, revision = (
        repository.get_job_with_revision(job.job_id)
    )

    assert stored == target
    assert revision == 1


# VPR-011
@pytest.mark.parametrize(
    "field, value",
    [
        ("workers", 2),
        ("total_records", 3),
        (
            "config",
            Argon2Config(
                memory_cost=32 * 1024
            )
        )
    ]
)
def test_immutable_job_fields(
    repository,
    job,
    field,
    value
):

    repository.create_job(job)

    target = job.model_copy(
        deep=True,
        update={field: value}
    )

    with pytest.raises(InvalidJobStateError):

        repository.update_job(
            target,
            expected_revision=0
        )

    assert repository.get_job(job.job_id) == job


# VPR-012
def test_allocation_id_immutable(repository, job):

    repository.create_job(job)

    allocated = transition(
        repository,
        job.job_id,
        JobStatus.ALLOCATED,
        allocation_id=uuid4()
    )

    target = allocated.model_copy(
        update={"allocation_id": uuid4()}
    )

    with pytest.raises(InvalidJobStateError):

        repository.update_job(
            target,
            expected_revision=1
        )

    assert repository.get_job(job.job_id) == allocated


# VPR-013
def test_completion_requires_result(repository, job):

    running = prepare_running(repository, job)

    completed = JobStateMachine.transition(
        running,
        JobStatus.COMPLETED
    )

    with pytest.raises(InvalidJobStateError):

        repository.update_job(
            completed,
            expected_revision=3
        )

    assert repository.get_job(job.job_id) == running


# VPR-014
def test_atomic_completion(repository, job):

    running = prepare_running(repository, job)

    completed, result = make_result(running)

    revision = repository.complete_job(
        completed,
        result,
        expected_revision=3
    )

    assert revision == 4

    assert repository.get_job(job.job_id) == completed

    assert repository.get_result(job.job_id) == result


# VPR-015
def test_result_persistence(repository, job):

    running = prepare_running(repository, job)

    completed, result = make_result(running)

    repository.complete_job(
        completed,
        result,
        expected_revision=3
    )

    reopened = JobRepository(
        repository.database_path
    )

    assert reopened.get_result(job.job_id) == result

    assert reopened.get_job(job.job_id) == completed


# VPR-016
def test_missing_result(repository, job):

    repository.create_job(job)

    with pytest.raises(JobResultNotFoundError):

        repository.get_result(job.job_id)


# VPR-017
def test_duplicate_result(repository, job):

    running = prepare_running(repository, job)

    completed, result = make_result(running)

    repository.complete_job(
        completed,
        result,
        expected_revision=3
    )

    with pytest.raises(JobResultAlreadyExistsError):

        repository.complete_job(
            completed,
            result,
            expected_revision=4
        )

    assert repository.get_result(job.job_id) == result


# VPR-018
def test_mismatched_result_job_id(repository, job):

    running = prepare_running(repository, job)

    completed, result = make_result(running)

    wrong = result.model_copy(
        update={"job_id": uuid4()}
    )

    with pytest.raises(RepositoryIntegrityError):

        repository.complete_job(
            completed,
            wrong,
            expected_revision=3
        )

    assert repository.get_job(job.job_id) == running

    with pytest.raises(JobResultNotFoundError):

        repository.get_result(job.job_id)


# VPR-019
def test_release_after_completion(repository, job):

    running = prepare_running(repository, job)

    completed, result = make_result(running)

    repository.complete_job(
        completed,
        result,
        expected_revision=3
    )

    released = JobStateMachine.release_resources(
        completed
    )

    assert repository.update_job(
        released,
        expected_revision=4
    ) == 5

    stored = repository.get_job(job.job_id)

    assert stored.status == JobStatus.COMPLETED
    assert not stored.resources_allocated

    assert stored.allocation_id == running.allocation_id

    assert repository.get_result(job.job_id) == result


# VPR-020
def test_failure_persistence(repository, job):

    repository.create_job(job)

    failed = transition(
        repository,
        job.job_id,
        JobStatus.FAILED,
        error_message="Test computation failure"
    )

    reopened = JobRepository(
        repository.database_path
    )

    assert reopened.get_job(job.job_id) == failed


# VPR-021
def test_completion_rollback(repository, job):

    running = prepare_running(repository, job)

    completed, result = make_result(running)

    with closing(
        sqlite3.connect(repository.database_path)
    ) as connection:

        connection.execute("""
            CREATE TRIGGER reject_result_insert
            BEFORE INSERT ON job_results
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'Injected result write failure'
                );
            END
        """)

        connection.commit()

    with pytest.raises(RepositoryError):

        repository.complete_job(
            completed,
            result,
            expected_revision=3
        )

    stored, revision = (
        repository.get_job_with_revision(job.job_id)
    )

    assert stored == running
    assert revision == 3

    with pytest.raises(JobResultNotFoundError):

        repository.get_result(job.job_id)


# VPR-022
@pytest.mark.parametrize("attempt", range(5))
def test_concurrent_revision_conflict(
    repository,
    job,
    attempt
):

    repository.create_job(job)

    count = 8
    barrier = Barrier(count, timeout=10)

    def operation(index):

        current, revision = (
            repository.get_job_with_revision(
                job.job_id
            )
        )

        target = JobStateMachine.transition(
            current,
            JobStatus.ALLOCATED,
            allocation_id=uuid4()
        )

        barrier.wait()

        try:

            repository.update_job(
                target,
                expected_revision=revision
            )

            return target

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

    winners = [
        result
        for result in results
        if result is not None
    ]

    assert len(winners) == 1
    assert results.count(None) == count - 1

    stored, revision = (
        repository.get_job_with_revision(job.job_id)
    )

    assert revision == 1
    assert stored == winners[0]


# VPR-023
def test_corrupted_job_json(repository, job):

    repository.create_job(job)

    with closing(
        sqlite3.connect(repository.database_path)
    ) as connection:

        connection.execute(
            "UPDATE jobs SET job_json = ? "
            "WHERE job_id = ?",
            ("invalid-json", str(job.job_id))
        )

        connection.commit()

    with pytest.raises(RepositoryIntegrityError):

        repository.get_job(job.job_id)


# VPR-024
def test_memory_database_rejected():

    with pytest.raises(ValueError):

        JobRepository(":memory:")


# VPR-025
def test_result_contains_no_plaintext(repository, job):

    running = prepare_running(repository, job)

    completed, result = make_result(running)

    repository.complete_job(
        completed,
        result,
        expected_revision=3
    )

    with closing(
        sqlite3.connect(repository.database_path)
    ) as connection:

        stored = connection.execute(
            "SELECT result_json FROM job_results "
            "WHERE job_id = ?",
            (str(job.job_id),)
        ).fetchone()[0]

    assert "synthetic-password-" not in stored
    assert "$argon2id$" in stored
