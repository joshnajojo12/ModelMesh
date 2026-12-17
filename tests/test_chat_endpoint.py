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


def test_stream_true_returns_sse():
    """stream=true returns SSE streaming response."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
    content = response.text
    # Verify SSE format
    assert "data:" in content
    assert "[DONE]" in content
    # Verify chunk structure
    lines = content.strip().split("\n")
    # First line should be a data chunk
    assert lines[0].startswith("data:")
    # Last line should be [DONE]
    assert lines[-1].strip() == "data: [DONE]"


def test_stream_chunk_structure():
    """Streaming chunks have correct OpenAI-compatible structure."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello world"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    content = response.text
    lines = content.strip().split("\n")

    # Parse data lines
    data_lines = [line[6:] for line in lines if line.startswith("data: ")]

    # Verify at least one content chunk before [DONE]
    assert len(data_lines) >= 2  # At least one content chunk + [DONE]

    # Verify all chunks except [DONE] are valid JSON
    for chunk_data in data_lines[:-1]:  # Exclude [DONE]
        import json
        chunk = json.loads(chunk_data)
        assert chunk["object"] == "chat.completion.chunk"
        assert "id" in chunk
        assert "model" in chunk
        assert "choices" in chunk
        assert len(chunk["choices"]) == 1
        assert chunk["choices"][0]["index"] == 0
        assert "delta" in chunk["choices"][0]

    # Verify final chunk has finish_reason
    final_chunk = json.loads(data_lines[-2])  # Second to last (before [DONE])
    assert final_chunk["choices"][0]["finish_reason"] == "stop"
    assert final_chunk["choices"][0]["delta"]["content"] is None


def test_stream_consistent_id():
    """Completion ID remains consistent across all streaming chunks."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Test"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    content = response.text
    lines = content.strip().split("\n")

    data_lines = [line[6:] for line in lines if line.startswith("data: ")]

    # All content chunks should have the same ID
    ids = set()
    for chunk_data in data_lines[:-1]:  # Exclude [DONE]
        import json
        chunk = json.loads(chunk_data)
        ids.add(chunk["id"])

    assert len(ids) == 1, f"Expected 1 unique ID, got {len(ids)}: {ids}"
    assert list(ids)[0].startswith("chatcmpl-")


def test_stream_model_consistent():
    """Model name remains consistent across streaming chunks."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-1",
            "messages": [{"role": "user", "content": "Test"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    content = response.text
    lines = content.strip().split("\n")

    data_lines = [line[6:] for line in lines if line.startswith("data: ")]

    models = set()
    for chunk_data in data_lines[:-1]:
        import json
        chunk = json.loads(chunk_data)
        models.add(chunk["model"])

    assert len(models) == 1
    assert "mock-1" in models


def test_stream_content_reconstructed():
    """Concatenating streamed content reconstructs the full response."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Test message"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    content = response.text
    lines = content.strip().split("\n")

    data_lines = [line[6:] for line in lines if line.startswith("data: ")]

    # Reconstruct content from chunks
    full_content = ""
    for chunk_data in data_lines[:-1]:  # Exclude [DONE]
        import json
        chunk = json.loads(chunk_data)
        delta = chunk["choices"][0]["delta"]
        if delta.get("content"):
            full_content += delta["content"]

    assert "Mock reply to: Test message" in full_content


def test_stream_false_preserves_behavior():
    """stream=false retains existing non-streaming behavior."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Test"}],
            "stream": False,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "mock-1"
    assert "choices" in data
    assert "usage" in data
    # Not SSE
    assert response.headers.get("content-type", "").startswith("application/json")


def test_stream_unknown_model_returns_404():
    """Unknown model in streaming request returns 404."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "unknown-model",
            "messages": [{"role": "user", "content": "Test"}],
            "stream": True,
        },
    )
    assert response.status_code == 404
    data = response.json()
    assert "error" in data
    assert data["error"]["type"] == "not_found_error"


def test_stream_invalid_body_returns_422():
    """Invalid body in streaming request returns 422."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [],
            "stream": True,
        },
    )
    assert response.status_code == 422
    data = response.json()
    assert "error" in data
    assert data["error"]["type"] == "invalid_request_error"


def test_stream_failing_provider_error_handling():
    """Streaming with failing provider raises 503 before streaming starts."""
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
            json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}], "stream": True},
        )
        # Should return 503 because error happens before streaming starts
        assert response.status_code == 503
        data = response.json()
        assert "error" in data
        assert data["error"]["type"] == "api_error"
    finally:
        # Restore original registry
        global_registry._providers = original_providers
        global_registry._model_to_provider = original_model_map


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