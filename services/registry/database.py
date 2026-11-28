import sqlite3

from pathlib import Path
from contextlib import closing

from common.models import ServiceInfo, ServiceRecord


# Database Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "data" / "registry.db"


# Database Connection
def get_connection() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=10.0
    )

    connection.row_factory = sqlite3.Row

    return connection


# Database Initialization
def init_database() -> None:
    with closing(get_connection()) as connection:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS services (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    url TEXT NOT NULL,
                    version TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                    UNIQUE (name, version, url)
                )
            """)


# Create
def create_service(service: ServiceInfo) -> ServiceRecord:
    with closing(get_connection()) as connection:
        with connection:
            cursor = connection.execute("""
                INSERT INTO services (
                    name, url, version, description
                )
                VALUES (?, ?, ?, ?)
            """, (
                service.name,
                str(service.url),
                service.version,
                service.description
            ))

            row = connection.execute("""
                SELECT * FROM services
                WHERE id = ?
            """, (cursor.lastrowid,)).fetchone()

            return ServiceRecord.model_validate(dict(row))


# Read All
def list_services() -> list[ServiceRecord]:
    with closing(get_connection()) as connection:
        rows = connection.execute("""
            SELECT * FROM services
            ORDER BY id ASC
        """).fetchall()

        return [
            ServiceRecord.model_validate(dict(row))
            for row in rows
        ]


# Read One
def get_service(service_id: int) -> ServiceRecord | None:
    with closing(get_connection()) as connection:
        row = connection.execute("""
            SELECT * FROM services
            WHERE id = ?
        """, (service_id,)).fetchone()

        if row is None:
            return None

        return ServiceRecord.model_validate(dict(row))


# Update
def update_service(
    service_id: int,
    service: ServiceInfo
) -> ServiceRecord | None:

    with closing(get_connection()) as connection:
        with connection:
            cursor = connection.execute("""
                UPDATE services
                SET name = ?,
                    url = ?,
                    version = ?,
                    description = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (
                service.name,
                str(service.url),
                service.version,
                service.description,
                service_id
            ))

            if cursor.rowcount == 0:
                return None

            row = connection.execute("""
                SELECT * FROM services
                WHERE id = ?
            """, (service_id,)).fetchone()

            return ServiceRecord.model_validate(dict(row))


# Delete
def delete_service(service_id: int) -> bool:
    with closing(get_connection()) as connection:
        with connection:
            cursor = connection.execute("""
                DELETE FROM services
                WHERE id = ?
            """, (service_id,))

            return cursor.rowcount > 0


# Service Discovery
def discover_services(
    name: str,
    version: str | None = None
) -> list[ServiceRecord]:

    query = """
        SELECT * FROM services
        WHERE name = ?
    """

    params = [name]

    if version is not None:
        query += " AND version = ?"
        params.append(version)

    query += " ORDER BY id ASC"

    with closing(get_connection()) as connection:
        rows = connection.execute(
            query,
            params
        ).fetchall()

        return [
            ServiceRecord.model_validate(dict(row))
            for row in rows
        ]


if __name__ == "__main__":
    init_database()
    print(f"Database initialized: {DATABASE_PATH}")