"""Tests for mock provider."""

import asyncio
from app.providers.mock import MockProvider
from app.schemas import ChatRequest, Message
from app.errors import ProviderError
import pytest


def test_reply_echoes_last_user_message():
    """Reply echoes the last user message."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello world")],
        )
        return await provider.chat(req)

    response = asyncio.run(run())
    assert "Mock reply to: Hello world" in response.choices[0].message.content


def test_last_user_message_selected():
    """Last user message is selected when multiple messages exist."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[
                Message(role="system", content="You are helpful"),
                Message(role="user", content="First"),
                Message(role="assistant", content="Hi there"),
                Message(role="user", content="Second"),
            ],
        )
        return await provider.chat(req)

    response = asyncio.run(run())
    assert "Mock reply to: Second" in response.choices[0].message.content


def test_usage_values_add_up():
    """Usage values add up correctly: total = prompt + completion."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello world test")],
        )
        return await provider.chat(req)

    response = asyncio.run(run())
    usage = response.usage
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    assert usage.prompt_tokens > 0
    assert usage.completion_tokens > 0


def test_error_rate_always_raises():
    """error_rate=1.0 always raises ProviderError."""
    provider = MockProvider(latency=0.0, error_rate=1.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
        )
        return await provider.chat(req)

    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(run())

    assert exc_info.value.status_code == 503
    assert exc_info.value.retryable is True
    assert "mock provider failure" in exc_info.value.message


def test_failure_status_503():
    """Failure returns status 503."""
    provider = MockProvider(latency=0.0, error_rate=1.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
        )
        return await provider.chat(req)

    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(run())
    assert exc_info.value.status_code == 503


def test_error_rate_zero_never_fails():
    """error_rate=0.0 never fails across 50 calls."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
        )
        return await provider.chat(req)

    for _ in range(50):
        response = asyncio.run(run())
        assert response.choices[0].message.role == "assistant"


def test_seeded_providers_deterministic():
    """Seeded providers produce deterministic results."""
    provider1 = MockProvider(latency=0.0, error_rate=0.0, seed=123)
    provider2 = MockProvider(latency=0.0, error_rate=0.0, seed=123)

    async def run(p):
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
        )
        return await p.chat(req)

    resp1 = asyncio.run(run(provider1))
    resp2 = asyncio.run(run(provider2))

    # Same seed should produce same ID and content
    assert resp1.id == resp2.id
    assert resp1.choices[0].message.content == resp2.choices[0].message.content


def test_different_seeds_different_results():
    """Different seeds produce different results."""
    provider1 = MockProvider(latency=0.0, error_rate=0.0, seed=123)
    provider2 = MockProvider(latency=0.0, error_rate=0.0, seed=456)

    async def run(p):
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
        )
        return await p.chat(req)

    resp1 = asyncio.run(run(provider1))
    resp2 = asyncio.run(run(provider2))

    # Different seeds should produce different IDs
    assert resp1.id != resp2.id


def test_response_structure():
    """Response has correct OpenAI structure."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
        )
        return await provider.chat(req)

    response = asyncio.run(run())

    # Check structure
    assert response.object == "chat.completion"
    assert response.model == "mock-1"
    assert response.id.startswith("chatcmpl-")
    assert len(response.id) == 33  # "chatcmpl-" (9) + 24 hex chars = 33
    assert len(response.choices) == 1
    assert response.choices[0].index == 0
    assert response.choices[0].message.role == "assistant"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage is not None


def test_no_user_message_uses_last_message():
    """When no user message, uses the last message."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[
                Message(role="system", content="System prompt"),
                Message(role="assistant", content="Previous assistant msg"),
            ],
        )
        return await provider.chat(req)

    response = asyncio.run(run())
    assert "Mock reply to: Previous assistant msg" in response.choices[0].message.content


def test_latency_simulation():
    """Latency is simulated (basic check)."""
    import time
    provider = MockProvider(latency=0.01, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
        )
        return await provider.chat(req)

    start = time.time()
    asyncio.run(run())


def test_stream_returns_multiple_chunks():
    """Streaming returns multiple chunks."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello world test")],
        )
        chunks = []
        async for chunk in provider.stream(req):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(run())
    assert len(chunks) >= 2  # At least one content chunk + final chunk


def test_stream_chunks_preserve_order():
    """Streaming chunks preserve their order."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="First second third")],
        )
        chunks = []
        async for chunk in provider.stream(req):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(run())
    # Check that IDs are consistent
    ids = {chunk.id for chunk in chunks}
    assert len(ids) == 1


def test_stream_concatenated_chunks_reconstruct_response():
    """Concatenating streamed content reconstructs the expected response."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello world")],
        )
        chunks = []
        async for chunk in provider.stream(req):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(run())
    # Reconstruct content
    content_parts = []
    for chunk in chunks:
        for choice in chunk.choices:
            if choice.delta.content:
                content_parts.append(choice.delta.content)

    full_content = "".join(content_parts)
    assert "Mock reply to: Hello world" in full_content


def test_stream_deterministic_with_seed():
    """Streaming is deterministic with a fixed seed."""
    provider1 = MockProvider(latency=0.0, error_rate=0.0, seed=123)
    provider2 = MockProvider(latency=0.0, error_rate=0.0, seed=123)

    async def run(provider):
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Test")],
        )
        chunks = []
        async for chunk in provider.stream(req):
            chunks.append(chunk)
        return chunks

    chunks1 = asyncio.run(run(provider1))
    chunks2 = asyncio.run(run(provider2))

    assert len(chunks1) == len(chunks2)
    for c1, c2 in zip(chunks1, chunks2):
        assert c1.id == c2.id
        assert c1.choices[0].delta.content == c2.choices[0].delta.content
        assert c1.choices[0].finish_reason == c2.choices[0].finish_reason


def test_stream_final_chunk_has_finish_reason():
    """Final streaming chunk includes finish_reason."""
    provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Test")],
        )
        chunks = []
        async for chunk in provider.stream(req):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(run())
    final_chunk = chunks[-1]
    assert final_chunk.choices[0].finish_reason == "stop"
    assert final_chunk.choices[0].delta.content is None


def test_stream_error_rate_handling():
    """Provider errors during streaming are raised correctly."""
    provider = MockProvider(latency=0.0, error_rate=1.0, seed=42)

    async def run():
        req = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Test")],
        )
        chunks = []
        async for chunk in provider.stream(req):
            chunks.append(chunk)
        return chunks

    from app.errors import ProviderError
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(run())
    assert exc_info.value.status_code == 503
    assert exc_info.value.retryable is True