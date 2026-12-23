"""Tests for Gemini provider with mocked HTTP responses."""

import json
import pytest
import httpx
from httpx import Response

from app.providers.gemini import GeminiProvider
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
        return Response(404, json={"error": {"message": "Not found", "status": "NOT_FOUND"}})

    async def handle_async_request(self, request):
        """Async version for AsyncClient."""
        return self.handle_request(request)


def create_gemini_provider(transport=None):
    """Create a GeminiProvider with optional mock transport."""
    if transport:
        provider = GeminiProvider(
            api_key="test-api-key",
            default_model="gemini-1.5-flash",
            timeout=5.0,
        )
        provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)
        return provider
    else:
        # Default with mock transport
        return create_gemini_provider()


def test_convert_messages_simple():
    """Test conversion of simple user message."""
    provider = GeminiProvider(api_key="test")

    messages = [
        Message(role="user", content="Hello"),
    ]

    system_instruction, contents = provider._convert_messages_to_gemini(messages)

    assert system_instruction is None
    assert len(contents) == 1
    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "Hello"


def test_convert_messages_with_system():
    """Test conversion with system message."""
    provider = GeminiProvider(api_key="test")

    messages = [
        Message(role="system", content="You are helpful"),
        Message(role="user", content="Hello"),
    ]

    system_instruction, contents = provider._convert_messages_to_gemini(messages)

    assert system_instruction == "You are helpful"
    assert len(contents) == 1
    assert contents[0].role == "user"


def test_convert_messages_conversation():
    """Test conversion of full conversation."""
    provider = GeminiProvider(api_key="test")

    messages = [
        Message(role="system", content="You are helpful"),
        Message(role="user", content="Hello"),
        Message(role="assistant", content="Hi there!"),
        Message(role="user", content="How are you?"),
    ]

    system_instruction, contents = provider._convert_messages_to_gemini(messages)

    assert system_instruction == "You are helpful"
    assert len(contents) == 3
    assert contents[0].role == "user"
    assert contents[1].role == "model"
    assert contents[2].role == "user"
    assert contents[2].parts[0].text == "How are you?"


def test_convert_messages_multiple_system():
    """Test multiple system messages are concatenated."""
    provider = GeminiProvider(api_key="test")

    messages = [
        Message(role="system", content="Rule 1"),
        Message(role="system", content="Rule 2"),
        Message(role="user", content="Hello"),
    ]

    system_instruction, contents = provider._convert_messages_to_gemini(messages)

    assert system_instruction == "Rule 1\n\nRule 2"


def test_build_generation_config():
    """Test generation config building from request."""
    provider = GeminiProvider(api_key="test")

    request = ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Test")],
        temperature=0.7,
        max_tokens=100,
        top_p=0.9,
    )

    config = provider._build_generation_config(request)

    assert config.temperature == 0.7
    assert config.max_output_tokens == 100
    assert config.top_p == 0.9


def test_build_generation_config_none_values():
    """Test generation config with None values."""
    provider = GeminiProvider(api_key="test")

    request = ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Test")],
    )

    config = provider._build_generation_config(request)

    assert config.temperature is None
    assert config.max_output_tokens is None
    assert config.top_p is None


def test_convert_to_gemini_request():
    """Test full request body conversion."""
    provider = GeminiProvider(api_key="test")

    system_instruction = "Be helpful"
    contents = [
        provider._convert_messages_to_gemini([
            Message(role="user", content="Hello")
        ])[1][0]
    ]
    generation_config = provider._build_generation_config(ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Hello")],
        temperature=0.5,
    ))

    request = provider._convert_to_gemini_request(
        model="gemini-1.5-flash",
        system_instruction=system_instruction,
        contents=contents,
        generation_config=generation_config,
    )

    assert "contents" in request
    assert len(request["contents"]) == 1
    assert request["contents"][0]["role"] == "user"
    assert request["contents"][0]["parts"][0]["text"] == "Hello"
    assert request["system_instruction"]["parts"][0]["text"] == "Be helpful"
    assert request["generationConfig"]["temperature"] == 0.5


@pytest.mark.asyncio
async def test_chat_success():
    """Test successful non-streaming chat completion."""
    # Mock response from Gemini
    mock_response = Response(
        200,
        json={
            "candidates": [{
                "content": {
                    "parts": [{"text": "Hello! How can I help you?"}]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 8,
                "totalTokenCount": 18
            }
        }
    )

    transport = MockTransport({
        "generativelanguage.googleapis.com": mock_response
    })

    provider = GeminiProvider(
        api_key="test-key",
        default_model="gemini-1.5-flash",
    )
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Hello")]
    )

    response = await provider.chat(request)

    assert response.model == "gemini-1.5-flash"
    assert response.choices[0].message.content == "Hello! How can I help you?"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 8
    assert response.usage.total_tokens == 18


@pytest.mark.asyncio
async def test_chat_without_usage_metadata():
    """Test chat when Gemini doesn't provide usage metadata."""
    mock_response = Response(
        200,
        json={
            "candidates": [{
                "content": {
                    "parts": [{"text": "Response without usage"}]
                },
                "finishReason": "STOP"
            }]
        }
    )

    transport = MockTransport({
        "generativelanguage.googleapis.com": mock_response
    })

    provider = GeminiProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Test")]
    )

    response = await provider.chat(request)

    assert response.choices[0].message.content == "Response without usage"
    # Should have estimated tokens
    assert response.usage.prompt_tokens >= 1
    assert response.usage.completion_tokens >= 1


@pytest.mark.asyncio
async def test_chat_empty_candidates():
    """Test chat when Gemini returns no candidates."""
    mock_response = Response(
        200,
        json={"candidates": []}
    )

    transport = MockTransport({
        "generativelanguage.googleapis.com": mock_response
    })

    provider = GeminiProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 502
    assert "No candidates" in exc_info.value.message


@pytest.mark.asyncio
async def test_chat_invalid_api_key():
    """Test chat with invalid API key."""
    mock_response = Response(
        401,
        json={
            "error": {
                "message": "API key not valid",
                "status": "UNAUTHENTICATED"
            }
        }
    )

    transport = MockTransport({
        "generativelanguage.googleapis.com": mock_response
    })

    provider = GeminiProvider(api_key="invalid-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 401
    assert exc_info.value.error_type == "authentication_error"
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_chat_rate_limit():
    """Test chat with rate limit error."""
    mock_response = Response(
        429,
        json={
            "error": {
                "message": "Quota exceeded",
                "status": "RESOURCE_EXHAUSTED"
            }
        }
    )

    transport = MockTransport({
        "generativelanguage.googleapis.com": mock_response
    })

    provider = GeminiProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True


@pytest.mark.asyncio
async def test_chat_timeout():
    """Test chat timeout handling by checking timeout config."""
    # Verify that timeout configuration is passed correctly to the client
    provider = GeminiProvider(api_key="test-key", timeout=5.0)

    # Check that client has the correct timeout
    assert provider._client._timeout.connect == 5.0
    assert provider._client._timeout.read == 5.0

    # Also verify that a custom timeout works
    provider2 = GeminiProvider(api_key="test-key", timeout=10.0)
    assert provider2._client._timeout.connect == 10.0
    assert provider2._client._timeout.read == 10.0


@pytest.mark.asyncio
async def test_stream_success():
    """Test successful streaming response parsing logic."""
    # Test the _convert_stream_chunk method directly with mock data
    provider = GeminiProvider(api_key="test-key")

    chat_id = "chatcmpl-test123"
    model = "gemini-1.5-flash"

    # First chunk
    chunk1 = {
        "candidates": [{
            "content": {"parts": [{"text": "Hello"}]}
        }]
    }
    result1 = provider._convert_stream_chunk(chunk1, model, chat_id, is_first=True)
    assert result1.choices[0].delta.role == "assistant"
    assert result1.choices[0].delta.content == "Hello"
    assert result1.choices[0].finish_reason is None

    # Second chunk
    chunk2 = {
        "candidates": [{
            "content": {"parts": [{"text": " world"}]}
        }]
    }
    result2 = provider._convert_stream_chunk(chunk2, model, chat_id, is_first=False)
    assert result2.choices[0].delta.role is None
    assert result2.choices[0].delta.content == " world"

    # Final chunk with finish_reason
    chunk3 = {
        "candidates": [{
            "content": {"parts": [{"text": "!"}]},
            "finishReason": "STOP"
        }]
    }
    result3 = provider._convert_stream_chunk(chunk3, model, chat_id, is_first=False)
    assert result3.choices[0].delta.content == "!"
    assert result3.choices[0].finish_reason == "stop"

    # Chunk with MAX_TOKENS
    chunk4 = {
        "candidates": [{
            "content": {"parts": [{"text": "truncated"}]},
            "finishReason": "MAX_TOKENS"
        }]
    }
    result4 = provider._convert_stream_chunk(chunk4, model, chat_id, is_first=False)
    assert result4.choices[0].finish_reason == "length"

    # Chunk with SAFETY
    chunk5 = {
        "candidates": [{
            "content": {"parts": [{"text": "unsafe"}]},
            "finishReason": "SAFETY"
        }]
    }
    result5 = provider._convert_stream_chunk(chunk5, model, chat_id, is_first=False)
    assert result5.choices[0].finish_reason == "content_filter"


@pytest.mark.asyncio
async def test_stream_error_handling():
    """Test streaming handles HTTP errors."""
    mock_response = Response(
        401,
        json={"error": {"message": "Invalid API key", "status": "UNAUTHENTICATED"}}
    )

    transport = MockTransport({
        "generativelanguage.googleapis.com": mock_response
    })

    provider = GeminiProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    request = ChatRequest(
        model="gemini-1.5-flash",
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
    provider = GeminiProvider(api_key="")

    request = ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Test")]
    )

    with pytest.raises(ProviderError) as exc_info:
        await provider.chat(request)

    assert exc_info.value.status_code == 503
    assert "not configured" in exc_info.value.message


@pytest.mark.asyncio
async def test_health_check():
    """Test health check returns True when API key configured."""
    provider = GeminiProvider(api_key="test-key")
    assert await provider.health() is True

    provider_no_key = GeminiProvider(api_key="")
    assert await provider_no_key.health() is False


def test_provider_properties():
    """Test provider name and model_id properties."""
    provider = GeminiProvider(
        api_key="test",
        default_model="gemini-1.5-pro"
    )

    assert provider.name == "gemini"
    assert provider.model_id == "gemini-1.5-pro"


def test_supported_models():
    """Test that SUPPORTED_MODELS is exposed."""
    provider = GeminiProvider(api_key="test")

    assert hasattr(provider, 'SUPPORTED_MODELS')
    assert "gemini-1.5-flash" in provider.SUPPORTED_MODELS
    assert "gemini-1.5-pro" in provider.SUPPORTED_MODELS


def test_map_finish_reasons():
    """Test finish reason mapping."""
    provider = GeminiProvider(api_key="test")

    # We test the internal mapping via the response handling
    # STOP -> stop
    # MAX_TOKENS -> length
    # SAFETY -> content_filter
    # RECITATION -> content_filter

    mock_response = Response(
        200,
        json={
            "candidates": [{
                "content": {"parts": [{"text": "Test"}]},
                "finishReason": "MAX_TOKENS"
            }],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 5, "totalTokenCount": 10}
        }
    )

    transport = MockTransport({
        "generativelanguage.googleapis.com": mock_response
    })

    provider = GeminiProvider(api_key="test-key")
    provider._client = httpx.AsyncClient(transport=transport, timeout=5.0)

    import asyncio
    request = ChatRequest(
        model="gemini-1.5-flash",
        messages=[Message(role="user", content="Test")]
    )

    response = asyncio.run(provider.chat(request))
    assert response.choices[0].finish_reason == "length"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])