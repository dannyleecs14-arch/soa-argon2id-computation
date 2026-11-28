import asyncio
import json

from contextlib import asynccontextmanager
from datetime import datetime, UTC

import httpx
import pytest

from pydantic import ValidationError

from common.config import APP_VERSION

from common.models import (
    ServiceInfo,
    ServiceRecord,
    RegistrationResponse
)

from common.registry_client import RegistryClient


# Test Configuration
TEST_URL = "http://registry.test"
TEST_TIMEOUT = 3.0


# Mock HTTP Transport
@pytest.fixture
def mock_client(monkeypatch):

    original_client = httpx.AsyncClient

    @asynccontextmanager
    async def create(handler):

        transport = httpx.MockTransport(handler)

        def factory(*args, **kwargs):

            assert kwargs["trust_env"] is False

            kwargs["transport"] = transport

            return original_client(*args, **kwargs)

        with monkeypatch.context() as patch:

            patch.setattr(
                httpx,
                "AsyncClient",
                factory
            )

            client = RegistryClient(
                registry_url=TEST_URL,
                timeout=TEST_TIMEOUT
            )

        try:
            yield client

        finally:
            await client.close()

    return create


# Common Service Information
@pytest.fixture
def service():

    return ServiceInfo(
        name="VectorProc",
        url="http://127.0.0.1:8002/",
        version=APP_VERSION,
        description="Computation Service"
    )


# Common Service Record
@pytest.fixture
def record(service):

    now = datetime.now(UTC)

    return ServiceRecord(
        **service.model_dump(),
        id=42,
        created_at=now,
        updated_at=now
    )


# Construct Registration Response
def registration_payload(record):

    return RegistrationResponse(
        message="Service registered successfully",
        service=record
    ).model_dump(mode="json")


# Default Timeout Configuration
def test_default_configuration():

    async def execute():

        client = RegistryClient(TEST_URL)

        try:

            assert (
                str(client._client.base_url).rstrip("/")
                == TEST_URL
            )

            assert client._client.timeout.connect == 5.0
            assert client._client.timeout.read == 5.0
            assert client._client.timeout.write == 5.0
            assert client._client.timeout.pool == 5.0

            assert not client._client.is_closed

        finally:
            await client.close()

        assert client._client.is_closed

    asyncio.run(execute())


# Custom Configuration
def test_custom_configuration(mock_client):

    def handler(request):

        pytest.fail("Unexpected HTTP request")

    async def execute():

        async with mock_client(handler) as client:

            assert (
                str(client._client.base_url).rstrip("/")
                == TEST_URL
            )

            assert (
                client._client.timeout.connect
                == TEST_TIMEOUT
            )

            assert (
                client._client.timeout.read
                == TEST_TIMEOUT
            )

        assert client._client.is_closed

    asyncio.run(execute())


# Successful Registration
def test_register_success(
    mock_client,
    service,
    record
):

    calls = []

    def handler(request):

        calls.append(request)

        assert request.method == "POST"
        assert request.url.path == "/services"

        assert json.loads(request.content) == (
            service.model_dump(mode="json")
        )

        return httpx.Response(
            201,
            json=registration_payload(record)
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.register(service)

            assert isinstance(result, ServiceRecord)
            assert result == record

    asyncio.run(execute())

    assert len(calls) == 1


# Recover Existing Registration
@pytest.mark.parametrize(
    "nonmatching_records",
    [0, 1, 3]
)
def test_register_conflict_recovery(
    mock_client,
    service,
    record,
    nonmatching_records
):

    calls = []

    records = []

    for index in range(nonmatching_records):

        payload = record.model_dump(mode="json")

        payload["id"] = 100 + index

        payload["url"] = (
            f"http://127.0.0.1:{9000 + index}/"
        )

        records.append(
            ServiceRecord.model_validate(payload)
        )

    records.append(record)

    def handler(request):

        calls.append(
            (request.method, request.url.path)
        )

        if request.method == "POST":

            assert request.url.path == "/services"

            assert json.loads(request.content) == (
                service.model_dump(mode="json")
            )

            return httpx.Response(
                409,
                json={"detail": "Already registered"}
            )

        assert request.method == "GET"
        assert request.url.path == "/discover"

        assert dict(request.url.params) == {
            "name": service.name,
            "version": service.version
        }

        return httpx.Response(
            200,
            json=[
                item.model_dump(mode="json")
                for item in records
            ]
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.register(service)

            assert result == record

    asyncio.run(execute())

    assert calls == [
        ("POST", "/services"),
        ("GET", "/discover")
    ]


# Registration Conflict Without Matching URL
@pytest.mark.parametrize(
    "count",
    [0, 1, 3]
)
def test_register_conflict_unresolved(
    mock_client,
    service,
    record,
    count
):

    calls = []

    records = []

    for index in range(count):

        payload = record.model_dump(mode="json")
        payload["id"] = index + 100

        payload["url"] = (
            f"http://127.0.0.1:{9000 + index}/"
        )

        records.append(payload)

    def handler(request):

        calls.append(request.method)

        if request.method == "POST":

            assert request.url.path == "/services"

            return httpx.Response(
                409,
                json={"detail": "Registration conflict"}
            )

        assert request.method == "GET"
        assert request.url.path == "/discover"

        return httpx.Response(
            200,
            json=records
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(
                httpx.HTTPStatusError
            ) as error:

                await client.register(service)

            assert (
                error.value.response.status_code
                == 409
            )

            assert error.value.request.method == "POST"

    asyncio.run(execute())

    assert calls == ["POST", "GET"]


# Conflict Discovery Failure
@pytest.mark.parametrize(
    "status_code",
    [404, 422, 500, 503]
)
def test_conflict_discovery_http_error(
    mock_client,
    service,
    status_code
):

    calls = []

    def handler(request):

        calls.append(request.method)

        if request.method == "POST":

            return httpx.Response(409)

        assert request.url.path == "/discover"

        return httpx.Response(
            status_code,
            json={"detail": "Discovery failed"}
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(
                httpx.HTTPStatusError
            ) as error:

                await client.register(service)

            assert (
                error.value.response.status_code
                == status_code
            )

            assert error.value.request.method == "GET"

    asyncio.run(execute())

    assert calls == ["POST", "GET"]


# Registration HTTP Errors
@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404, 422, 500, 503]
)
def test_register_http_error(
    mock_client,
    service,
    status_code
):

    calls = []

    def handler(request):

        calls.append(request)

        assert request.method == "POST"
        assert request.url.path == "/services"

        return httpx.Response(
            status_code,
            json={"detail": "Registration failed"}
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(
                httpx.HTTPStatusError
            ) as error:

                await client.register(service)

            assert (
                error.value.response.status_code
                == status_code
            )

    asyncio.run(execute())

    assert len(calls) == 1


# Discover Services
@pytest.mark.parametrize(
    "version",
    [None, APP_VERSION, "2.0.0"]
)
@pytest.mark.parametrize(
    "count",
    [0, 1, 3]
)
def test_discover(
    mock_client,
    record,
    version,
    count
):

    name = "VectorProc"

    records = []

    for index in range(count):

        payload = record.model_dump(mode="json")

        payload["id"] = index + 1

        payload["url"] = (
            f"http://127.0.0.1:{8002 + index}/"
        )

        if version is not None:
            payload["version"] = version

        records.append(
            ServiceRecord.model_validate(payload)
        )

    expected_params = {"name": name}

    if version is not None:
        expected_params["version"] = version

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/discover"

        assert dict(
            request.url.params
        ) == expected_params

        return httpx.Response(
            200,
            json=[
                item.model_dump(mode="json")
                for item in records
            ]
        )

    async def execute():

        async with mock_client(handler) as client:

            result = await client.discover(
                name=name,
                version=version
            )

            assert result == records

            assert all(
                isinstance(item, ServiceRecord)
                for item in result
            )

    asyncio.run(execute())


# Query Encoding
@pytest.mark.parametrize(
    "name, version",
    [
        ("Vector Proc", "1.0+test"),
        ("Service&A", "v1 beta"),
        ("Service/Worker", None),
        ("Service?Name", "v2")
    ]
)
def test_discovery_query_encoding(
    mock_client,
    name,
    version
):

    def handler(request):

        assert request.url.path == "/discover"
        assert request.url.params["name"] == name

        if version is None:

            assert "version" not in request.url.params

        else:

            assert (
                request.url.params["version"]
                == version
            )

        return httpx.Response(200, json=[])

    async def execute():

        async with mock_client(handler) as client:

            assert await client.discover(
                name,
                version
            ) == []

    asyncio.run(execute())


# Discovery HTTP Errors
@pytest.mark.parametrize(
    "status_code",
    [400, 404, 422, 500, 503]
)
def test_discover_http_error(
    mock_client,
    status_code
):

    def handler(request):

        assert request.method == "GET"
        assert request.url.path == "/discover"

        return httpx.Response(
            status_code,
            json={"detail": "Discovery failed"}
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(
                httpx.HTTPStatusError
            ) as error:

                await client.discover("VectorProc")

            assert (
                error.value.response.status_code
                == status_code
            )

    asyncio.run(execute())


# Successful and Idempotent Unregistration
@pytest.mark.parametrize(
    "status_code",
    [204, 404]
)
@pytest.mark.parametrize(
    "service_id",
    [1, 42, 999999]
)
def test_unregister(
    mock_client,
    status_code,
    service_id
):

    calls = []

    def handler(request):

        calls.append(request)

        assert request.method == "DELETE"

        assert (
            request.url.path
            == f"/services/{service_id}"
        )

        return httpx.Response(status_code)

    async def execute():

        async with mock_client(handler) as client:

            result = await client.unregister(service_id)

            assert result is None

    asyncio.run(execute())

    assert len(calls) == 1


# Unregistration Errors
@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 409, 422, 500, 503]
)
def test_unregister_http_error(
    mock_client,
    status_code
):

    def handler(request):

        assert request.method == "DELETE"
        assert request.url.path == "/services/42"

        return httpx.Response(
            status_code,
            json={"detail": "Unregistration failed"}
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(
                httpx.HTTPStatusError
            ) as error:

                await client.unregister(42)

            assert (
                error.value.response.status_code
                == status_code
            )

    asyncio.run(execute())


# Network and Timeout Errors
@pytest.mark.parametrize(
    "operation",
    ["register", "discover", "unregister"]
)
@pytest.mark.parametrize(
    "exception_type",
    [
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        httpx.PoolTimeout
    ]
)
def test_network_error(
    mock_client,
    service,
    operation,
    exception_type
):

    calls = []

    def handler(request):

        calls.append(request)

        raise exception_type(
            "Simulated network failure",
            request=request
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(exception_type):

                if operation == "register":

                    await client.register(service)

                elif operation == "discover":

                    await client.discover("VectorProc")

                else:

                    await client.unregister(42)

    asyncio.run(execute())

    assert len(calls) == 1


# Invalid JSON Responses
@pytest.mark.parametrize(
    "operation",
    ["register", "discover"]
)
def test_invalid_json(
    mock_client,
    service,
    operation
):

    def handler(request):

        status_code = (
            201 if operation == "register" else 200
        )

        return httpx.Response(
            status_code,
            content=b"Invalid JSON",
            headers={
                "Content-Type": "application/json"
            }
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(json.JSONDecodeError):

                if operation == "register":

                    await client.register(service)

                else:

                    await client.discover("VectorProc")

    asyncio.run(execute())


# Invalid Registration Response
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": "Registered"},
        {"service": {}},
        {"message": "Registered", "service": {}},
        {"message": "Registered", "service": None}
    ]
)
def test_invalid_registration_response(
    mock_client,
    service,
    payload
):

    def handler(request):

        return httpx.Response(
            201,
            json=payload
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(ValidationError):

                await client.register(service)

    asyncio.run(execute())


# Invalid Service Record Fields
@pytest.mark.parametrize(
    "field, value",
    [
        ("id", "invalid-id"),
        ("url", "invalid-url"),
        ("created_at", "invalid-date"),
        ("updated_at", "invalid-date"),
        ("name", ""),
        ("version", "")
    ]
)
@pytest.mark.parametrize(
    "operation",
    ["register", "discover"]
)
def test_invalid_service_record(
    mock_client,
    service,
    record,
    field,
    value,
    operation
):

    payload = record.model_dump(mode="json")
    payload[field] = value

    def handler(request):

        if operation == "register":

            return httpx.Response(
                201,
                json={
                    "message": "Registered",
                    "service": payload
                }
            )

        return httpx.Response(
            200,
            json=[payload]
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(ValidationError):

                if operation == "register":

                    await client.register(service)

                else:

                    await client.discover("VectorProc")

    asyncio.run(execute())


# Mixed Valid and Invalid Discovery Records
def test_discovery_invalid_record(
    mock_client,
    record
):

    def handler(request):

        return httpx.Response(
            200,
            json=[
                record.model_dump(mode="json"),
                {"name": "InvalidService"}
            ]
        )

    async def execute():

        async with mock_client(handler) as client:

            with pytest.raises(ValidationError):

                await client.discover("VectorProc")

    asyncio.run(execute())


# Repeated Unregistration
def test_duplicate_unregister(mock_client):

    responses = iter([204, 404])

    def handler(request):

        assert request.method == "DELETE"
        assert request.url.path == "/services/42"

        return httpx.Response(next(responses))

    async def execute():

        async with mock_client(handler) as client:

            assert await client.unregister(42) is None

            assert await client.unregister(42) is None

    asyncio.run(execute())


# Client Reuse
def test_multiple_requests_reuse_client(
    mock_client,
    record
):

    calls = []

    def handler(request):

        calls.append(request.url.path)

        return httpx.Response(
            200,
            json=[
                record.model_dump(mode="json")
            ]
        )

    async def execute():

        async with mock_client(handler) as client:

            original = client._client

            for _ in range(3):

                result = await client.discover(
                    "VectorProc"
                )

                assert result == [record]

                assert client._client is original

    asyncio.run(execute())

    assert calls == ["/discover"] * 3


# Explicit Client Close
def test_client_close(mock_client):

    def handler(request):

        pytest.fail("Unexpected HTTP request")

    async def execute():

        async with mock_client(handler) as client:

            assert not client._client.is_closed

        assert client._client.is_closed

        with pytest.raises(RuntimeError):

            await client.discover("VectorProc")

    asyncio.run(execute())


# Repeated Client Close
def test_duplicate_close(mock_client):

    def handler(request):

        pytest.fail("Unexpected HTTP request")

    async def execute():

        async with mock_client(handler) as client:

            await client.close()

            assert client._client.is_closed

            await client.close()

            assert client._client.is_closed

    asyncio.run(execute())


# Client Cleanup After Failure
def test_cleanup_after_failure(mock_client):

    def handler(request):

        raise httpx.ConnectError(
            "Connection failed",
            request=request
        )

    async def execute():

        with pytest.raises(httpx.ConnectError):

            async with mock_client(handler) as client:

                await client.discover("VectorProc")

        assert client._client.is_closed

    asyncio.run(execute())
