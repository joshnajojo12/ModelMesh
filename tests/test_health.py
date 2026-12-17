"""Tests for health endpoint."""

from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)


def test_health_endpoint():
    """GET /health returns 200 with status ok and providers."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "providers" in data
    assert "mock" in data["providers"]
    assert data["providers"]["mock"] is True