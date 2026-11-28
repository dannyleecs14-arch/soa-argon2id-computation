import pytest

from fastapi.testclient import TestClient

from services.registry.main import app
from services.registry import database as db


# Test Database
@pytest.fixture
def test_database(tmp_path, monkeypatch):
    database_path = tmp_path / "test_registry.db"

    monkeypatch.setattr(
        db,
        "DATABASE_PATH",
        database_path
    )

    return database_path


# Test Client
@pytest.fixture
def client(test_database):
    with TestClient(app) as test_client:
        yield test_client


# Test Data
@pytest.fixture
def service_data():
    return {
        "name": "VectorProcService",
        "url": "http://127.0.0.1:8002/",
        "version": "0.1.0",
        "description": "Vector Processing Service"
    }


# Common Registration Helper
def register(client, data):
    response = client.post("/services", json=data)

    assert response.status_code == 201, response.text

    return response.json()["service"]


# SR-001
def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "UP"
    assert response.json()["service"] == "ServiceRegistry"


# SR-002
def test_empty_service_list(client):
    response = client.get("/services")

    assert response.status_code == 200
    assert response.json() == []


# SR-003
def test_register_service(client, service_data):
    record = register(client, service_data)

    assert record["id"] > 0

    for key, value in service_data.items():
        assert record[key] == value

    assert "created_at" in record
    assert "updated_at" in record


# SR-004 / SR-005
@pytest.mark.parametrize(
    "changes",
    [
        {"version": "0.2.0"},
        {"url": "http://127.0.0.1:9002/"}
    ],
    ids=["different_version", "different_url"]
)
def test_same_name_service(
    client, service_data, changes
):
    first = register(client, service_data)

    second = register(
        client,
        {**service_data, **changes}
    )

    assert first["id"] != second["id"]

    response = client.get("/services")

    assert response.status_code == 200
    assert len(response.json()) == 2
    assert first in response.json()
    assert second in response.json()


# SR-006
def test_duplicate_service(client, service_data):
    register(client, service_data)

    response = client.post(
        "/services",
        json=service_data
    )

    assert response.status_code == 409
    assert "detail" in response.json()
    assert len(client.get("/services").json()) == 1


# SR-007
def test_list_services(client, service_data):
    first = register(client, service_data)

    second = register(
        client,
        {**service_data, "version": "0.2.0"}
    )

    response = client.get("/services")

    assert response.status_code == 200
    assert response.json() == [first, second]


# SR-008
def test_get_service(client, service_data):
    record = register(client, service_data)

    response = client.get(
        f"/services/{record['id']}"
    )

    assert response.status_code == 200
    assert response.json() == record


# SR-009
def test_get_missing_service(client):
    response = client.get("/services/999999")

    assert response.status_code == 404
    assert "detail" in response.json()


# SR-010
def test_update_service(client, service_data):
    record = register(client, service_data)

    updated_data = {
        **service_data,
        "version": "0.2.0"
    }

    response = client.put(
        f"/services/{record['id']}",
        json=updated_data
    )

    assert response.status_code == 200
    assert response.json()["version"] == "0.2.0"
    assert response.json()["id"] == record["id"]

    saved = client.get(
        f"/services/{record['id']}"
    ).json()

    assert saved["version"] == "0.2.0"
    assert len(client.get("/services").json()) == 1


# SR-011
def test_update_conflict(client, service_data):
    first = register(client, service_data)

    second = register(
        client,
        {**service_data, "version": "0.2.0"}
    )

    response = client.put(
        f"/services/{second['id']}",
        json=service_data
    )

    assert response.status_code == 409

    assert client.get(
        f"/services/{first['id']}"
    ).json() == first

    assert client.get(
        f"/services/{second['id']}"
    ).json() == second


# SR-012
def test_delete_service(client, service_data):
    record = register(client, service_data)

    response = client.delete(
        f"/services/{record['id']}"
    )

    assert response.status_code == 204
    assert response.content == b""

    assert client.get(
        f"/services/{record['id']}"
    ).status_code == 404


# SR-013
def test_delete_missing_service(client):
    response = client.delete("/services/999999")

    assert response.status_code == 404


# SR-014
def test_discover_by_name(client, service_data):
    register(client, service_data)

    register(
        client,
        {**service_data, "version": "0.2.0"}
    )

    response = client.get(
        "/discover",
        params={"name": "VectorProcService"}
    )

    assert response.status_code == 200
    assert len(response.json()) == 2


# SR-015
def test_discover_by_version(client, service_data):
    register(client, service_data)

    register(
        client,
        {**service_data, "version": "0.2.0"}
    )

    response = client.get(
        "/discover",
        params={
            "name": "VectorProcService",
            "version": "0.2.0"
        }
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["version"] == "0.2.0"


# SR-016
def test_discover_missing_service(client):
    response = client.get(
        "/discover",
        params={"name": "UnknownService"}
    )

    assert response.status_code == 200
    assert response.json() == []


# SR-017
@pytest.mark.parametrize(
    "changes",
    [
        {"name": ""},
        {"url": "invalid-url"},
        {"version": ""}
    ],
    ids=["invalid_name", "invalid_url", "invalid_version"]
)
def test_invalid_service(client, service_data, changes):
    response = client.post(
        "/services",
        json={**service_data, **changes}
    )

    assert response.status_code == 422
    assert client.get("/services").json() == []


# SR-018
def test_openapi_responses(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "409" in paths["/services"]["post"]["responses"]

    service_path = paths["/services/{service_id}"]

    assert "404" in service_path["get"]["responses"]
    assert "404" in service_path["put"]["responses"]
    assert "409" in service_path["put"]["responses"]
    assert "404" in service_path["delete"]["responses"]
    assert "204" in service_path["delete"]["responses"]


# SR-019
def test_database_persistence(
    test_database,
    service_data
):
    with TestClient(app) as first_client:
        record = register(
            first_client,
            service_data
        )

    assert test_database.exists()

    with TestClient(app) as second_client:
        response = second_client.get(
            f"/services/{record['id']}"
        )

        assert response.status_code == 200
        assert response.json() == record