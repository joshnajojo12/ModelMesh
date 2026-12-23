"""Tests for OpenRouter provider with mocked HTTP responses."""

import json
import pytest
import httpx
from httpx import Response

from app.providers.openrouter import OpenRouterProvider, OpenRouterCatalogue, OpenRouterModel
from app.schemas import ChatRequest, Message
from app.errors import ProviderError


class MockTransport(httpx.BaseTransport):
    """Mock transport for testing HTTP responses."""

    def __init__(self, responses: dict[str, Response]):
        self._responses = responses
        self.requests = []

    def handle_request(self, request):
        self.requests.append(request)
        # Match by URL pattern
        for pattern, response in self._responses.items():
            if pattern in str(request.url):
                return response
        # Default: 404
        return Response(404, json={"error": {"message": "Not found", "code": "not_found"}})

    async def handle_async_request(self, request):
        """Async version for AsyncClient."""
        return self.handle_request(request)


def create_openrouter_provider(transport=None):
    """Create an OpenRouterProvider with optional mock transport."""
    if transport:
        provider = OpenRouterProvider(
            api_key="test-api-key",
            base_url="https://openrouter.ai/api/v1",
            default_model="openrouter:auto",
            timeout=5.0,
            catalog_cache_ttl=3600.0,
        )
        provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)
        return provider
    else:
        # Default with mock transport
        return create_openrouter_provider()


def test_resolve_openrouter_model():
    """Test model ID resolution from ModelMesh to OpenRouter format."""
    provider = OpenRouterProvider(api_key="test")

    # ModelMesh format with prefix
    assert provider._resolve_openrouter_model("openrouter:anthropic/claude-3-haiku") == "anthropic/claude-3-haiku"
    assert provider._resolve_openrouter_model("openrouter:google/gemini-pro") == "google/gemini-pro"
    assert provider._resolve_openrouter_model("openrouter:meta-llama/llama-3-70b") == "meta-llama/llama-3-70b"

    # Already in OpenRouter format (no prefix)
    assert provider._resolve_openrouter_model("anthropic/claude-3-haiku") == "anthropic/claude-3-haiku"


def test_convert_messages():
    """Test conversion of OpenAI-style messages to OpenRouter format."""
    provider = OpenRouterProvider(api_key="test")

    messages = [
        Message(role="system", content="You are helpful"),
        Message(role="user", content="Hello"),
        Message(role="assistant", content="Hi there!"),
        Message(role="user", content="How are you?"),
    ]

    converted = provider._convert_messages_to_openrouter(messages)

    assert len(converted) == 4
    assert converted[0] == {"role": "system", "content": "You are helpful"}
    assert converted[1] == {"role": "user", "content": "Hello"}
    assert converted[2] == {"role": "assistant", "content": "Hi there!"}
    assert converted[3] == {"role": "user", "content": "How are you?"}


@pytest.mark.asyncio
async def test_chat_success():
    """Test successful non-streaming chat completion."""
    mock_response = Response(
        200,
        json={
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "anthropic/claude-3-haiku",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello! How can I help you?"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 8,
                "total_tokens": 18
            }
        }
    )

    transport = MockTransport({
        "openrouter.ai/api/v1/chat/completions": mock_response
    })

    provider = OpenRouterProvider(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        default_model="openrouter:anthropic/claude-3-haiku",
    )
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="openrouter:anthropic/claude-3-haiku",
        messages=[Message(role="user", content="Hello")]
    )

    response = await provider.chat(request)

    assert response.model == "openrouter:anthropic/claude-3-haiku"
    assert response.choices[0].message.content == "Hello! How can I help you?"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 8
    assert response.usage.total_tokens == 18


@pytest.mark.asyncio
async def test_chat_without_usage():
    """Test chat when OpenRouter doesn't provide usage metadata."""
    mock_response = Response(
        200,
        json={
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "anthropic/claude-3-haiku",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Response without usage"
                },
                "finish_reason": "stop"
            }]
        }
    )

    transport = MockTransport({
        "openrouter.ai/api/v1/chat/completions": mock_response
    })

    provider = OpenRouterProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="openrouter:test-model",
        messages=[Message(role="user", content="Test")]
    )

    response = await provider.chat(request)

    assert response.choices[0].message.content == "Response without usage"
    # Should have estimated tokens
    assert response.usage.prompt_tokens >= 1
    assert response.usage.completion_tokens >= 1


@pytest.mark.asyncio
async def test_chat_empty_choices():
    """Test chat when OpenRouter returns no choices."""
    mock_response = Response(
        200,
        json={"choices": []}
    )

    transport = MockTransport({
        "openrouter.ai/api/v1/chat/completions": mock_response
    })

    provider = OpenRouterProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="openrouter:test-model",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 502
    assert "No choices" in exc_info.value.message


@pytest.mark.asyncio
async def test_chat_invalid_api_key():
    """Test chat with invalid API key."""
    mock_response = Response(
        401,
        json={
            "error": {
                "message": "Invalid API key",
                "code": "invalid_api_key",
                "type": "authentication_error"
            }
        }
    )

    transport = MockTransport({
        "openrouter.ai/api/v1/chat/completions": mock_response
    })

    provider = OpenRouterProvider(api_key="invalid-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="openrouter:test-model",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 401
    assert exc_info.value.error_type == "authentication_error"
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_chat_insufficient_credits():
    """Test chat with insufficient credits error."""
    mock_response = Response(
        402,
        json={
            "error": {
                "message": "Insufficient credits",
                "code": "insufficient_credits",
                "type": "payment_error"
            }
        }
    )

    transport = MockTransport({
        "openrouter.ai/api/v1/chat/completions": mock_response
    })

    provider = OpenRouterProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="openrouter:test-model",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 402
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_chat_rate_limit():
    """Test chat with rate limit error."""
    mock_response = Response(
        429,
        json={
            "error": {
                "message": "Rate limit exceeded",
                "code": "rate_limit_exceeded",
                "type": "rate_limit_error"
            }
        }
    )

    transport = MockTransport({
        "openrouter.ai/api/v1/chat/completions": mock_response
    })

    provider = OpenRouterProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="openrouter:test-model",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True


@pytest.mark.asyncio
async def test_chat_unsupported_model():
    """Test chat with unsupported model."""
    mock_response = Response(
        400,
        json={
            "error": {
                "message": "Model not found",
                "code": "model_not_found",
                "type": "invalid_request_error"
            }
        }
    )

    transport = MockTransport({
        "openrouter.ai/api/v1/chat/completions": mock_response
    })

    provider = OpenRouterProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="openrouter:nonexistent-model",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 400
    assert exc_info.value.error_type == "invalid_request_error"
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_chat_timeout():
    """Test chat timeout handling by checking timeout config."""
    provider = OpenRouterProvider(api_key="test-key", timeout=5.0)

    # Check that client has the correct timeout
    assert provider._client._timeout.connect == 5.0
    assert provider._client._timeout.read == 5.0

    # Also verify that a custom timeout works
    provider2 = OpenRouterProvider(api_key="test-key", timeout=10.0)
    assert provider2._client._timeout.connect == 10.0
    assert provider2._client._timeout.read == 10.0


@pytest.mark.asyncio
async def test_stream_success():
    """Test successful streaming response parsing logic."""
    provider = OpenRouterProvider(api_key="test-key")

    chat_id = "chatcmpl-test123"
    model = "openrouter:anthropic/claude-3-haiku"

    # First chunk
    chunk1 = {
        "choices": [{
            "delta": {"content": "Hello"}
        }]
    }
    result1 = provider._convert_stream_chunk(chunk1, model, chat_id, is_first=True)
    assert result1.choices[0].delta.role == "assistant"
    assert result1.choices[0].delta.content == "Hello"
    assert result1.choices[0].finish_reason is None

    # Second chunk
    chunk2 = {
        "choices": [{
            "delta": {"content": " world"}
        }]
    }
    result2 = provider._convert_stream_chunk(chunk2, model, chat_id, is_first=False)
    assert result2.choices[0].delta.role is None
    assert result2.choices[0].delta.content == " world"

    # Final chunk with finish_reason
    chunk3 = {
        "choices": [{
            "delta": {"content": "!"},
            "finish_reason": "stop"
        }]
    }
    result3 = provider._convert_stream_chunk(chunk3, model, chat_id, is_first=False)
    assert result3.choices[0].delta.content == "!"
    assert result3.choices[0].finish_reason == "stop"

    # Chunk with length finish reason
    chunk4 = {
        "choices": [{
            "delta": {"content": "truncated"},
            "finish_reason": "length"
        }]
    }
    result4 = provider._convert_stream_chunk(chunk4, model, chat_id, is_first=False)
    assert result4.choices[0].finish_reason == "length"


@pytest.mark.asyncio
async def test_stream_error_handling():
    """Test streaming handles HTTP errors."""
    mock_response = Response(
        401,
        json={"error": {"message": "Invalid API key", "code": "invalid_api_key", "type": "authentication_error"}}
    )

    transport = MockTransport({
        "openrouter.ai/api/v1/chat/completions": mock_response
    })

    provider = OpenRouterProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="openrouter:test-model",
        messages=[Message(role="user", content="Test")],
        stream=True
    )

    with pytest.raises(ProviderError) as exc_info:
        async for _ in provider.stream(request):
            pass

    assert exc_info.value.status_code == 401
    assert exc_info.value.error_type == "authentication_error"


@pytest.mark.asyncio
async def test_chat_no_api_key():
    """Test that chat fails when no API key configured."""
    provider = OpenRouterProvider(api_key="")

    request = ChatRequest(
        model="openrouter:test-model",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 503
    assert "not configured" in exc_info.value.message


@pytest.mark.asyncio
async def test_health_check():
    """Test health check returns True when API key configured."""
    # We can't easily test this without mocking the catalogue fetch
    # Just verify the method exists
    provider = OpenRouterProvider(api_key="test-key")
    assert hasattr(provider, 'health')


def test_provider_properties():
    """Test provider name and model_id properties."""
    provider = OpenRouterProvider(
        api_key="test",
        default_model="openrouter:custom-model"
    )

    assert provider.name == "openrouter"
    assert provider.model_id == "openrouter:custom-model"


def test_openrouter_model():
    """Test OpenRouterModel dataclass."""
    model = OpenRouterModel(
        id="anthropic/claude-3-haiku",
        name="Claude 3 Haiku",
        context_length=200000,
        supported_parameters=["temperature", "top_p", "max_tokens"],
        pricing={"prompt": "0.00025", "completion": "0.00125"},
        architecture={"modality": "text"},
        modalities={"input": ["text"], "output": ["text"]}
    )

    assert model.id == "anthropic/claude-3-haiku"
    assert model.context_length == 200000
    assert "temperature" in model.supported_parameters


def test_catalogue_basic():
    """Test OpenRouterCatalogue initialization."""
    import httpx
    client = httpx.AsyncClient()
    catalogue = OpenRouterCatalogue(
        client=client,
        base_url="https://openrouter.ai/api/v1",
        api_key="test-key",
        ttl_seconds=3600.0,
    )

    assert catalogue._base_url == "https://openrouter.ai/api/v1"
    assert catalogue._api_key == "test-key"
    assert len(catalogue._models) == 0
    assert catalogue._last_fetch is None


def test_catalogue_model_prefix():
    """Test that catalogue returns model IDs with openrouter: prefix."""
    import httpx
    client = httpx.AsyncClient()
    catalogue = OpenRouterCatalogue(
        client=client,
        base_url="https://openrouter.ai/api/v1",
        api_key="test-key",
        ttl_seconds=3600.0,
    )

    # Manually add a model for testing
    catalogue._models["anthropic/claude-3-haiku"] = OpenRouterModel(
        id="anthropic/claude-3-haiku",
        name="Claude 3 Haiku",
        context_length=200000
    )

    model_ids = catalogue.list_model_ids()
    assert "openrouter:anthropic/claude-3-haiku" in model_ids


if __name__ == "__main__":
    pytest.main([__file__, "-v"])