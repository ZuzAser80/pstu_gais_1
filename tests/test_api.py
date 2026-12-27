from fastapi.testclient import TestClient

import api


def test_lifespan_initializes_engine_and_releases_resources(
    monkeypatch,
):
    """Test successful startup and shutdown."""

    fake_engine = type(
        "FakeEngine",
        (),
        {
            "chunks": [1, 2, 3],
            "regions": [1, 2],
        },
    )()

    warm_up_called = False

    class FakeHTTPClient:
        def __init__(self):
            self.closed = False

        async def aclose(self):
            self.closed = True

    fake_client = FakeHTTPClient()

    def create_engine(_settings):
        return fake_engine

    async def fake_warm_up():
        nonlocal warm_up_called
        warm_up_called = True

    monkeypatch.setattr(
        api,
        "RAGCoefficientEngine",
        create_engine,
    )

    monkeypatch.setattr(
        api,
        "warm_up",
        fake_warm_up,
    )

    monkeypatch.setattr(
        api,
        "engine",
        None,
    )

    monkeypatch.setattr(
        api,
        "startup_error",
        "Previous error",
    )

    monkeypatch.setattr(
        api,
        "_client",
        fake_client,
    )

    with TestClient(api.app) as client:
        assert api.engine is fake_engine
        assert api.startup_error is None
        assert warm_up_called

        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "rag_available": True,
            "startup_error": None,
        }

    assert fake_client.closed
    assert api._client is None
    assert api.engine is None


def test_lifespan_handles_engine_initialization_error(
    monkeypatch,
):
    """Test startup when the RAG engine cannot be initialized."""

    async def fake_warm_up():
        return None

    def fail_engine(_settings):
        raise RuntimeError(
            "Engine initialization failed"
        )

    monkeypatch.setattr(
        api,
        "RAGCoefficientEngine",
        fail_engine,
    )

    monkeypatch.setattr(
        api,
        "warm_up",
        fake_warm_up,
    )

    monkeypatch.setattr(
        api,
        "engine",
        None,
    )

    monkeypatch.setattr(
        api,
        "startup_error",
        None,
    )

    monkeypatch.setattr(
        api,
        "_client",
        None,
    )

    with TestClient(api.app) as client:
        response = client.get("/health")

        assert response.status_code == 200

        result = response.json()

        assert result["status"] == "ok"
        assert result["rag_available"] is False

        assert (
            result["startup_error"]
            == "RuntimeError: Engine initialization failed"
        )

    assert api.engine is None


def test_get_http_client_reuses_shared_client(monkeypatch):
    """Test that the shared HTTP client is created only once."""

    created_clients = []

    class FakeHTTPClient:
        def __init__(self, *, base_url, timeout):
            self.base_url = base_url
            self.timeout = timeout
            created_clients.append(self)

    monkeypatch.setattr(
        api.httpx,
        "AsyncClient",
        FakeHTTPClient,
    )

    monkeypatch.setattr(
        api,
        "_client",
        None,
    )

    first_client = api._get_http_client()
    second_client = api._get_http_client()

    assert first_client is second_client
    assert api._client is first_client
    assert len(created_clients) == 1
