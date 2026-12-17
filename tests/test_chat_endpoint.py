"""Tests for chat completions endpoint."""

from fastapi.testclient import TestClient
from app.main import app
from app.providers.mock import MockProvider
from app.providers.registry import ProviderRegistry
from app.schemas import Message
import pytest


client = TestClient(app)


def test_valid_chat_request_succeeds():
    """Valid chat request succeeds with correct structure."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "mock-1"
    assert data["id"].startswith("chatcmpl-")
    assert len(data["choices"]) == 1
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert "Mock reply to: Hello" in data["choices"][0]["message"]["content"]
    assert data["choices"][0]["finish_reason"] == "stop"
    assert "usage" in data
    assert data["usage"]["total_tokens"] == data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"]


def test_response_has_openai_structure():
    """Response follows OpenAI chat completion structure."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-1",
            "messages": [{"role": "user", "content": "Test"}],
        },
    )
    assert response.status_code == 200
    data = response.json()
    # Required fields
    assert "id" in data
    assert "object" in data
    assert "created" in data
    assert "model" in data
    assert "choices" in data
    assert "usage" in data


def test_id_starts_with_chatcmpl():
    """Response ID starts with chatcmpl-."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["id"].startswith("chatcmpl-")


def test_model_is_mock_1():
    """Response model is mock-1."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "mock-1"


def test_assistant_role_correct():
    """Assistant role is correct in response."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["role"] == "assistant"


def test_usage_present():
    """Usage object is present in response."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    usage = response.json()["usage"]
    assert "prompt_tokens" in usage
    assert "completion_tokens" in usage
    assert "total_tokens" in usage


def test_model_auto_works():
    """Model 'auto' resolves to default provider."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "mock-1"


def test_model_mock_works():
    """Model 'mock' resolves to mock provider."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "mock", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "mock-1"


def test_model_mock_1_works():
    """Model 'mock-1' resolves to mock provider."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "mock-1", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "mock-1"


def test_unknown_model_returns_404():
    """Unknown model returns 404 with OpenAI error format."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "unknown-model", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 404
    data = response.json()
    assert "error" in data
    assert data["error"]["type"] == "not_found_error"
    assert "unknown-model" in data["error"]["message"].lower()


def test_invalid_body_returns_422():
    """Invalid request body returns 422 with error structure."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": []},  # Empty messages
    )
    assert response.status_code == 422
    data = response.json()
    assert "error" in data
    assert data["error"]["type"] == "invalid_request_error"


def test_error_bodies_follow_standard_structure():
    """All error responses follow OpenAI error envelope."""
    # Test 404
    response = client.post(
        "/v1/chat/completions",
        json={"model": "nonexistent", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert response.status_code == 404
    err = response.json()["error"]
    assert "message" in err
    assert "type" in err
    assert "param" in err
    assert "code" in err

    # Test 422
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "invalid", "content": "Hi"}]},
    )
    assert response.status_code == 422
    err = response.json()["error"]
    assert "message" in err
    assert "type" in err


def test_stream_true_returns_400():
    """stream=true returns 400 with appropriate error."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 400
    data = response.json()
    assert "error" in data
    assert "stream" in data["error"]["message"].lower()


def test_failing_mock_provider_returns_503():
    """A failing mock provider returns 503."""
    # Create a test registry with a failing provider
    test_registry = ProviderRegistry()
    test_registry._providers.clear()
    test_registry._model_to_provider.clear()
    failing_provider = MockProvider(latency=0.0, error_rate=1.0, seed=42)
    test_registry.register(failing_provider)

    # Temporarily replace the global registry instance
    from app.providers.registry import registry as global_registry
    original_providers = global_registry._providers
    original_model_map = global_registry._model_to_provider
    global_registry._providers = test_registry._providers
    global_registry._model_to_provider = test_registry._model_to_provider

    try:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert response.status_code == 503
        data = response.json()
        assert "error" in data
        assert data["error"]["type"] == "api_error"
        assert "mock provider failure" in data["error"]["message"]
    finally:
        # Restore original registry
        global_registry._providers = original_providers
        global_registry._model_to_provider = original_model_map


def test_models_endpoint_includes_auto_and_mock_1():
    """GET /v1/models includes auto and mock-1."""
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert "data" in data
    model_ids = [m["id"] for m in data["data"]]
    assert "auto" in model_ids
    assert "mock-1" in model_ids
    # Check structure of each model
    for model in data["data"]:
        assert model["object"] == "model"
        assert "created" in model
        assert "owned_by" in model


def test_invalid_role_in_request():
    """Invalid role in message returns 422."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "invalid_role", "content": "Hi"}],
        },
    )
    assert response.status_code == 422
    data = response.json()
    assert "error" in data
    assert data["error"]["type"] == "invalid_request_error"


def test_missing_messages():
    """Missing messages field returns 422."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto"},
    )
    assert response.status_code == 422


def test_empty_messages_array():
    """Empty messages array returns 422."""
    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": []},
    )
    assert response.status_code == 422


def test_temperature_validation():
    """Temperature out of range returns 422."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 5.0,
        },
    )
    assert response.status_code == 422


def test_max_tokens_validation():
    """max_tokens < 1 returns 422."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 0,
        },
    )
    assert response.status_code == 422


def test_top_p_validation():
    """top_p out of range returns 422."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hi"}],
            "top_p": 1.5,
        },
    )
    assert response.status_code == 422