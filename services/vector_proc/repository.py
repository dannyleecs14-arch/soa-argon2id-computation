import sqlite3

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from uuid import UUID

from pydantic import ValidationError

from engines.models import BatchRequest

from services.vector_proc.models import (
    JobInfo,
    JobStatus,
    JobResult
)

from services.vector_proc.state_machine import (
    JobStateMachine
)

from services.vector_proc.exceptions import (
    JobNotFoundError,
    JobAlreadyExistsError,
    JobInputNotFoundError,
    JobInputAlreadyExistsError,
    JobResultNotFoundError,
    JobResultAlreadyExistsError,
    InvalidJobStateError,
    ConcurrentJobUpdateError,
    RepositoryError,
    RepositoryIntegrityError
)


# Database Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "vector_proc.db"
)

DATABASE_TIMEOUT = 5.0


# Job Repository
class JobRepository:

    def __init__(
        self,
        database_path: str | Path = DEFAULT_DATABASE_PATH
    ) -> None:

        if str(database_path) == ":memory:":

            raise ValueError(
                "File-based SQLite database is required"
            )

        self._database_path = (
            Path(database_path).resolve()
        )

        self._database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self._initialize_database()

    # Database Path
    @property
    def database_path(self) -> Path:

        return self._database_path

    # Independent Database Connection
    @contextmanager
    def _connection(
        self,
        write: bool = False
    ) -> Iterator[sqlite3.Connection]:

        connection = None

        try:

            connection = sqlite3.connect(
                self._database_path,
                timeout=DATABASE_TIMEOUT,
                autocommit=True
            )

            connection.row_factory = sqlite3.Row

            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            if write:

                connection.execute(
                    "BEGIN IMMEDIATE"
                )

            yield connection

            if write:

                connection.execute("COMMIT")

        except BaseException as error:

            if (
                connection is not None
                and connection.in_transaction
            ):

                connection.execute("ROLLBACK")

            if isinstance(error, sqlite3.Error):

                raise RepositoryError(
                    "SQLite database operation failed"
                ) from error

            raise

        finally:

            if connection is not None:

                connection.close()

    # Initialize Database Schema
    def _initialize_database(self) -> None:

        with self._connection() as connection:

            connection.execute(
                "PRAGMA journal_mode = WAL"
            )

        with self._connection(
            write=True
        ) as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS jobs (

                    job_id TEXT PRIMARY KEY,

                    status TEXT NOT NULL,

                    created_at TEXT NOT NULL,

                    updated_at TEXT NOT NULL,

                    revision INTEGER NOT NULL
                        DEFAULT 0
                        CHECK (revision >= 0),

                    job_json TEXT NOT NULL

                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS job_results (

                    job_id TEXT PRIMARY KEY,

                    result_json TEXT NOT NULL,

                    completed_at TEXT NOT NULL,

                    FOREIGN KEY (job_id)
                        REFERENCES jobs(job_id)
                        ON DELETE CASCADE

                )
            """)


            connection.execute("""
                CREATE TABLE IF NOT EXISTS job_inputs (

                    job_id TEXT PRIMARY KEY,

                    batch_json TEXT NOT NULL,

                    initialized_at TEXT NOT NULL,

                    FOREIGN KEY (job_id)
                        REFERENCES jobs(job_id)
                        ON DELETE CASCADE

                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                    idx_jobs_status
                ON jobs(status)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                    idx_jobs_created_at
                ON jobs(created_at)
            """)

    # Deserialize Job Information
    @staticmethod
    def _deserialize_job(
        content: str
    ) -> JobInfo:

        try:

            return JobInfo.model_validate_json(
                content
            )

        except ValidationError as error:

            raise RepositoryIntegrityError(
                "Stored job information is invalid"
            ) from error

    # Deserialize Job Result
    @staticmethod
    def _deserialize_result(
        content: str
    ) -> JobResult:

        try:

            return JobResult.model_validate_json(
                content
            )

        except ValidationError as error:

            raise RepositoryIntegrityError(
                "Stored job result is invalid"
            ) from error

    # Get Internal Job Record
    @staticmethod
    def _get_job_row(
        connection: sqlite3.Connection,
        job_id: UUID
    ) -> sqlite3.Row:

        row = connection.execute(
            """
            SELECT *
            FROM jobs
            WHERE job_id = ?
            """,
            (str(job_id),)
        ).fetchone()

        if row is None:

            raise JobNotFoundError(
                f"Job '{job_id}' not found"
            )

        return row

    # Create Job
    def create_job(
        self,
        job: JobInfo
    ) -> JobInfo:

        job = JobInfo.model_validate(
            job.model_dump()
        )

        if (
            job.status != JobStatus.CREATED
            or job.resources_allocated
            or job.started_at is not None
            or job.finished_at is not None
            or job.error_message is not None
        ):

            raise InvalidJobStateError(
                "New jobs must be in CREATED state"
            )

        with self._connection(
            write=True
        ) as connection:

            existing = connection.execute(
                """
                SELECT job_id
                FROM jobs
                WHERE job_id = ?
                """,
                (str(job.job_id),)
            ).fetchone()

            if existing is not None:

                raise JobAlreadyExistsError(
                    f"Job '{job.job_id}' already exists"
                )

            connection.execute(
                """
                INSERT INTO jobs (
                    job_id,
                    status,
                    created_at,
                    updated_at,
                    revision,
                    job_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    str(job.job_id),
                    job.status.value,
                    job.created_at.isoformat(),
                    job.updated_at.isoformat(),
                    0,
                    job.model_dump_json()
                )
            )

        return job

    # Get Job
    def get_job(
        self,
        job_id: UUID
    ) -> JobInfo:

        with self._connection() as connection:

            row = self._get_job_row(
                connection,
                job_id
            )

            return self._deserialize_job(
                row["job_json"]
            )

    # Get Job and Revision Together
    def get_job_with_revision(
        self,
        job_id: UUID
    ) -> tuple[JobInfo, int]:

        with self._connection() as connection:

            row = self._get_job_row(
                connection,
                job_id
            )

            return (
                self._deserialize_job(
                    row["job_json"]
                ),
                row["revision"]
            )

    # List Jobs
    def list_jobs(
        self,
        status: JobStatus | None = None
    ) -> list[JobInfo]:

        with self._connection() as connection:

            if status is None:

                rows = connection.execute("""
                    SELECT job_json
                    FROM jobs
                    ORDER BY created_at DESC,
                             job_id ASC
                """).fetchall()

            else:

                rows = connection.execute(
                    """
                    SELECT job_json
                    FROM jobs
                    WHERE status = ?
                    ORDER BY created_at DESC,
                             job_id ASC
                    """,
                    (status.value,)
                ).fetchall()

            return [
                self._deserialize_job(
                    row["job_json"]
                )
                for row in rows
            ]

    # Validate Job Update
    @staticmethod
    def _validate_update(
        current: JobInfo,
        target: JobInfo,
        allow_completion: bool = False
    ) -> None:

        # Prevent Modification of Job Identity
        if (
            current.job_id != target.job_id
            or current.created_at != target.created_at
            or current.workers != target.workers
            or current.total_records != target.total_records
            or current.config != target.config
        ):

            raise InvalidJobStateError(
                "Immutable job information cannot be modified"
            )

        if target.updated_at < current.updated_at:

            raise InvalidJobStateError(
                "Job update time cannot move backwards"
            )

        # Completion Requires an Atomic Result Write
        if (
            current.status != JobStatus.COMPLETED
            and target.status == JobStatus.COMPLETED
            and not allow_completion
        ):

            raise InvalidJobStateError(
                "Use complete_job to save computation results"
            )

        # Validate Normal State Transition
        if current.status != target.status:

            expected = JobStateMachine.transition(
                current,
                target.status,
                target.error_message,
                allocation_id=(
                    target.allocation_id
                    if target.status == JobStatus.ALLOCATED
                    else None
                )
            )

        # Validate Resource Release
        elif (
            current.resources_allocated
            and not target.resources_allocated
        ):

            expected = JobStateMachine.release_resources(
                current
            )

        # No State Change
        else:

            expected = current

        # State Machine Owns Lifecycle Fields
        if (
            expected.status != target.status
            or expected.resources_allocated
                != target.resources_allocated
            or expected.error_message
                != target.error_message
            or expected.allocation_id
                != target.allocation_id
        ):

            raise InvalidJobStateError(
                "Invalid job lifecycle information"
            )

        expected_started_at = current.started_at

        if (
            current.status != target.status
            and target.status == JobStatus.RUNNING
        ):

            expected_started_at = target.updated_at

        expected_finished_at = current.finished_at

        if (
            current.status != target.status
            and target.status in {
                JobStatus.COMPLETED,
                JobStatus.FAILED
            }
        ):

            expected_finished_at = target.updated_at

        if (
            target.started_at != expected_started_at
            or target.finished_at != expected_finished_at
        ):

            raise InvalidJobStateError(
                "Invalid job lifecycle timestamps"
            )

    # Internal Atomic Job Update
    @staticmethod
    def _write_job(
        connection: sqlite3.Connection,
        job: JobInfo,
        expected_revision: int
    ) -> int:

        cursor = connection.execute(
            """
            UPDATE jobs
            SET
                status = ?,
                updated_at = ?,
                job_json = ?,
                revision = revision + 1
            WHERE job_id = ?
              AND revision = ?
            """,
            (
                job.status.value,
                job.updated_at.isoformat(),
                job.model_dump_json(),
                str(job.job_id),
                expected_revision
            )
        )

        if cursor.rowcount != 1:

            raise ConcurrentJobUpdateError(
                f"Job '{job.job_id}' was modified"
            )

        return expected_revision + 1

    # Update Existing Job
    def update_job(
        self,
        job: JobInfo,
        expected_revision: int
    ) -> int:

        job = JobInfo.model_validate(
            job.model_dump()
        )

        with self._connection(
            write=True
        ) as connection:

            row = self._get_job_row(
                connection,
                job.job_id
            )

            if row["revision"] != expected_revision:

                raise ConcurrentJobUpdateError(
                    f"Job '{job.job_id}' was modified"
                )

            current = self._deserialize_job(
                row["job_json"]
            )

            self._validate_update(
                current,
                job
            )

            new_revision = self._write_job(
                connection,
                job,
                expected_revision
            )

            if job.status == JobStatus.FAILED:

                self._delete_input(
                    connection,
                    job.job_id
                )

            return new_revision

    # Complete Job and Save Result Atomically
    def complete_job(
        self,
        job: JobInfo,
        result: JobResult,
        expected_revision: int
    ) -> int:

        job = JobInfo.model_validate(
            job.model_dump()
        )

        # Exclude Derived Fields from Persistence
        result = JobResult.model_validate(
            result.model_dump(
                exclude_computed_fields=True
            )
        )

        if job.status != JobStatus.COMPLETED:

            raise InvalidJobStateError(
                "Job must be in COMPLETED state"
            )

        if (
            result.job_id != job.job_id
            or result.result.config != job.config
            or result.result.metrics.total_records
                != job.total_records
            or result.result.metrics.workers
                != job.workers
            or result.completed_at != job.finished_at
        ):

            raise RepositoryIntegrityError(
                "Computation result does not match job"
            )

        with self._connection(
            write=True
        ) as connection:

            row = self._get_job_row(
                connection,
                job.job_id
            )

            if row["revision"] != expected_revision:

                raise ConcurrentJobUpdateError(
                    f"Job '{job.job_id}' was modified"
                )

            existing = connection.execute(
                """
                SELECT job_id
                FROM job_results
                WHERE job_id = ?
                """,
                (str(job.job_id),)
            ).fetchone()

            if existing is not None:

                raise JobResultAlreadyExistsError(
                    f"Result for '{job.job_id}' already exists"
                )

            current = self._deserialize_job(
                row["job_json"]
            )

            self._validate_update(
                current,
                job,
                allow_completion=True
            )

            new_revision = self._write_job(
                connection,
                job,
                expected_revision
            )

            connection.execute(
                """
                INSERT INTO job_results (
                    job_id,
                    result_json,
                    completed_at
                )
                VALUES (?, ?, ?)
                """,
                (
                    str(result.job_id),
                    result.model_dump_json(
                        exclude_computed_fields=True
                    ),
                    result.completed_at.isoformat()
                )
            )

            self._delete_input(
                connection,
                job.job_id
            )

            return new_revision


    # Initialize Job and Save Input Atomically
    def initialize_job(
        self,
        job_id: UUID,
        batch: BatchRequest,
        expected_revision: int
    ) -> int:

        batch = BatchRequest.model_validate(
            batch.model_dump()
        )

        with self._connection(
            write=True
        ) as connection:

            row = self._get_job_row(
                connection,
                job_id
            )

            if row["revision"] != expected_revision:

                raise ConcurrentJobUpdateError(
                    f"Job '{job_id}' was modified"
                )

            current = self._deserialize_job(
                row["job_json"]
            )

            existing = connection.execute(
                """
                SELECT job_id
                FROM job_inputs
                WHERE job_id = ?
                """,
                (str(job_id),)
            ).fetchone()

            if existing is not None:

                raise JobInputAlreadyExistsError(
                    f"Input for '{job_id}' already exists"
                )

            if current.status != JobStatus.ALLOCATED:

                raise InvalidJobStateError(
                    "Job must be in ALLOCATED state"
                )

            if batch.config != current.config:

                raise RepositoryIntegrityError(
                    "Batch configuration does not match job"
                )

            if batch.total_records != current.total_records:

                raise RepositoryIntegrityError(
                    "Batch record count does not match job"
                )

            target = JobStateMachine.transition(
                current,
                JobStatus.INITIALIZED
            )

            new_revision = self._write_job(
                connection,
                target,
                expected_revision
            )

            connection.execute(
                """
                INSERT INTO job_inputs (
                    job_id,
                    batch_json,
                    initialized_at
                )
                VALUES (?, ?, ?)
                """,
                (
                    str(job_id),
                    batch.model_dump_json(),
                    target.updated_at.isoformat()
                )
            )

            return new_revision

    # Get Job Input
    def get_input(
        self,
        job_id: UUID
    ) -> BatchRequest:

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT
                    job_inputs.batch_json,
                    jobs.job_json
                FROM job_inputs
                JOIN jobs
                    ON jobs.job_id = job_inputs.job_id
                WHERE job_inputs.job_id = ?
                """,
                (str(job_id),)
            ).fetchone()

            if row is None:

                raise JobInputNotFoundError(
                    f"Input for '{job_id}' not found"
                )

            try:

                batch = BatchRequest.model_validate_json(
                    row["batch_json"]
                )

            except ValidationError:

                raise RepositoryIntegrityError(
                    "Stored job input is invalid"
                ) from None

            job = self._deserialize_job(
                row["job_json"]
            )

            if (
                batch.config != job.config
                or batch.total_records != job.total_records
            ):

                raise RepositoryIntegrityError(
                    "Stored input does not match job"
                )

            return batch

    # Check Whether Job Input Exists
    def has_input(
        self,
        job_id: UUID
    ) -> bool:

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT 1
                FROM job_inputs
                WHERE job_id = ?
                """,
                (str(job_id),)
            ).fetchone()

            return row is not None

    # Internal Input Cleanup
    @staticmethod
    def _delete_input(
        connection: sqlite3.Connection,
        job_id: UUID
    ) -> bool:

        cursor = connection.execute(
            """
            DELETE FROM job_inputs
            WHERE job_id = ?
            """,
            (str(job_id),)
        )

        return cursor.rowcount > 0

    # Delete Input from Terminal Job
    def delete_input(
        self,
        job_id: UUID
    ) -> bool:

        with self._connection(
            write=True
        ) as connection:

            row = self._get_job_row(
                connection,
                job_id
            )

            job = self._deserialize_job(
                row["job_json"]
            )

            if not JobStateMachine.is_terminal(
                job.status
            ):

                raise InvalidJobStateError(
                    "Input can only be deleted from terminal jobs"
                )

            return self._delete_input(
                connection,
                job_id
            )


    # Get Computation Result
    def get_result(
        self,
        job_id: UUID
    ) -> JobResult:

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT result_json
                FROM job_results
                WHERE job_id = ?
                """,
                (str(job_id),)
            ).fetchone()

            if row is None:

                raise JobResultNotFoundError(
                    f"Result for '{job_id}' not found"
                )

            return self._deserialize_result(
                row["result_json"]
            )
