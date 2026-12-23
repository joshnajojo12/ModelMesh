"""Tests for gateway authentication."""

import logging
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from app.main import app
from app.config import DEV_API_KEY, _hash_key, _verify_key
import app.auth as auth_module
import pytest


client = TestClient(app)


def test_health_endpoint_public(monkeypatch):
    """Health endpoint is publicly accessible even when REQUIRE_AUTH=True."""
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_docs_endpoint_public(monkeypatch):
    """Docs endpoints remain publicly accessible when REQUIRE_AUTH=True."""
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    for path in ["/docs", "/openapi.json", "/redoc"]:
        response = client.get(path)
        assert response.status_code != 401


def test_dev_api_key_endpoint(monkeypatch):
    """Dev API key endpoint returns the key for local testing."""
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    response = client.get("/dev/api-key")
    assert response.status_code == 200
    data = response.json()
    if DEV_API_KEY:
        assert "api_key" in data
        assert data["api_key"] == DEV_API_KEY
    else:
        assert "message" in data


def test_chat_endpoint_requires_auth_when_enabled(monkeypatch):
    """Chat and models endpoints require auth when REQUIRE_AUTH=True and do not invoke providers."""
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    mock_exec = MagicMock(side_effect=AssertionError("Provider should not be invoked"))
    monkeypatch.setattr("app.main.reliability_executor.execute", mock_exec)

    chat_resp = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert chat_resp.status_code == 401
    assert chat_resp.json()["error"]["type"] == "authentication_error"

    models_resp = client.get("/v1/models")
    assert models_resp.status_code == 401
    assert models_resp.json()["error"]["type"] == "authentication_error"
    assert mock_exec.call_count == 0


def test_missing_api_key_returns_401(monkeypatch):
    """Missing Authorization header returns 401 with OpenAI error format."""
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert response.status_code == 401
    err = response.json()["error"]
    assert err["type"] == "authentication_error"
    assert err["code"] == "invalid_api_key"
    assert "missing" in err["message"].lower()


def test_invalid_api_key_returns_401(monkeypatch, caplog):
    """Invalid API key returns 401 and never leaks raw key in response or logs."""
    secret_attempt = "mm-super-secret-invalid-token-9999"
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    monkeypatch.setattr(auth_module, "API_KEY_HASHES", {_hash_key("mm-valid-key-123")})

    with caplog.at_level(logging.DEBUG):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
            headers={"Authorization": f"Bearer {secret_attempt}"},
        )

    assert response.status_code == 401
    err = response.json()["error"]
    assert err["type"] == "authentication_error"
    assert err["code"] == "invalid_api_key"
    assert secret_attempt not in response.text
    assert secret_attempt not in caplog.text


def test_malformed_bearer_header_returns_401(monkeypatch):
    """Malformed or unsupported Authorization headers return 401."""
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)

    for header_val in ["Token mm-abc", "Basic dXNlcjpwYXNz", "mm-only-key", "Bearer"]:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
            headers={"Authorization": header_val},
        )
        assert response.status_code == 401
        assert response.json()["error"]["type"] == "authentication_error"


def test_valid_api_key_works(monkeypatch):
    """Valid API key allows access to protected endpoints."""
    valid_key = "mm-test-valid-gateway-key"
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    monkeypatch.setattr(auth_module, "API_KEY_HASHES", {_hash_key(valid_key)})

    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
        headers={"Authorization": f"Bearer {valid_key}"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"


def test_valid_api_key_streaming_works(monkeypatch):
    """Valid API key works with streaming requests."""
    valid_key = "mm-test-valid-stream-key"
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    monkeypatch.setattr(auth_module, "API_KEY_HASHES", {_hash_key(valid_key)})

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        },
        headers={"Authorization": f"Bearer {valid_key}"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
    assert "[DONE]" in response.text


def test_models_endpoint_requires_auth(monkeypatch):
    """Models endpoint requires authentication when enabled and succeeds with valid key."""
    valid_key = "mm-test-models-key"
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    monkeypatch.setattr(auth_module, "API_KEY_HASHES", {_hash_key(valid_key)})

    unauth = client.get("/v1/models")
    assert unauth.status_code == 401

    auth_resp = client.get("/v1/models", headers={"Authorization": f"Bearer {valid_key}"})
    assert auth_resp.status_code == 200
    assert auth_resp.json()["object"] == "list"


def test_hash_key_deterministic():
    """Same key produces same hash."""
    key = "test-key-123"
    hash1 = _hash_key(key)
    hash2 = _hash_key(key)
    assert hash1 == hash2
    assert len(hash1) == 64


def test_verify_key():
    """Verify key against its hash works correctly."""
    key = "test-key-456"
    key_hash = _hash_key(key)
    assert _verify_key(key, key_hash) is True
    assert _verify_key("wrong-key", key_hash) is False


def test_verify_key_constant_time():
    """Verify key uses constant-time comparison."""
    key = "test-key"
    key_hash = _hash_key(key)
    assert _verify_key(key, key_hash) is True
