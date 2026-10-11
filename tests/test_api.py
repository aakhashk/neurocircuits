from __future__ import annotations

from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(_env_file=None, llm_backend="test", model="test:canned", runs_dir=tmp_path / "runs")
    with TestClient(create_app(settings)) as c:
        yield c


def test_app_is_built_lazily():
    """Importing app.main never reads the environment; ``app.main:app`` resolves on first access (PEP 562)."""
    import app.main as main_mod

    assert "app" not in vars(main_mod) and callable(main_mod.create_app)
    with pytest.raises(AttributeError):
        _ = main_mod.no_such_attribute


def test_health(client: TestClient):
    for path in ("/health", "/api/health"):
        body = client.get(path).json()
        assert body["ok"] is True and body["backend"] == "test" and body["model"] == "test:canned"
        assert body["ngspice"] is None or body["ngspice"].endswith("ngspice")


def test_faults(client: TestClient):
    r = client.get("/api/faults")
    assert r.status_code == 200
    faults = r.json()
    assert len(faults) >= 25 and faults[0]["id"] == "F01"
    assert faults[0]["mutation"]["op"] == "scale" and faults[0]["mutation"]["target"] == "bpf3.R2"


def test_scenarios(client: TestClient):
    r = client.get("/api/scenarios")
    assert r.status_code == 200
    ids = {s["id"] for s in r.json()}
    assert {"beacon-demo-01", "beacon-live-01"} <= ids


def test_cors_allows_vite_origin(client: TestClient):
    r = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_unknown_route_404(client: TestClient):
    assert client.get("/api/runs").status_code in (404, 405)
