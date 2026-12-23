"""Tests for reliability executor."""

import asyncio
import time
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.reliability.executor import (
    ReliabilityExecutor,
    ReliabilityEvent,
    create_reliability_executor,
)
from app.reliability.config import RELIABILITY_ENABLED, REQUEST_DEADLINE_SECONDS
from app.providers.mock import MockProvider
from app.providers.registry import ProviderRegistry
from app.routing.engine import RouterEngine
from app.errors import ProviderError
from app.schemas import ChatRequest, Message, ChatCompletionResponse, ChatCompletionChunk, Usage


class TestReliabilityExecutor:
    """Tests for ReliabilityExecutor class."""

    @pytest.fixture
    def registry(self):
        """Create a test registry with multiple providers."""
        registry = ProviderRegistry()
        registry._providers.clear()
        registry._model_to_provider.clear()

        # Add mock provider
        mock_provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)
        registry.register(mock_provider)

        # Add another mock provider as backup
        mock_provider2 = MockProvider(latency=0.0, error_rate=0.0, seed=43)
        mock_provider2.name = "mock-backup"
        mock_provider2.model_id = "mock-backup-1"
        registry.register(mock_provider2)

        return registry

    @pytest.fixture
    def router_engine(self, registry):
        """Create a router engine."""
        return RouterEngine(registry)

    @pytest.fixture
    def executor(self, registry, router_engine):
        """Create a reliability executor."""
        with patch("app.reliability.executor.RELIABILITY_ENABLED", True):
            return ReliabilityExecutor(registry, router_engine)

    @pytest.fixture(autouse=True)
    async def reset_circuit_breaker(self):
        """Reset circuit breaker before each test."""
        from app.reliability.circuit_breaker import circuit_breaker_registry
        await circuit_breaker_registry.reset_all()
        yield
        await circuit_breaker_registry.reset_all()

    @pytest.fixture
    def sample_request(self):
        """Create a sample chat request."""
        return ChatRequest(
            model="auto",
            messages=[Message(role="user", content="Hello")],
            stream=False,
        )

    @pytest.fixture
    def sample_streaming_request(self):
        """Create a sample streaming chat request."""
        return ChatRequest(
            model="auto",
            messages=[Message(role="user", content="Hello")],
            stream=True,
        )

    def test_init_enabled(self, executor):
        """Test executor initializes with reliability enabled."""
        assert executor._enabled is True
        assert executor._fallback_manager is not None

    def test_init_disabled(self, registry, router_engine):
        """Test executor initializes with reliability disabled."""
        with patch("app.reliability.executor.RELIABILITY_ENABLED", False):
            executor = ReliabilityExecutor(registry, router_engine)
            assert executor._enabled is False
            assert executor._fallback_manager is None

    def test_generate_request_id(self, executor):
        """Test request ID generation."""
        id1 = executor._generate_request_id()
        id2 = executor._generate_request_id()

        assert id1.startswith("req-")
        assert id2.startswith("req-")
        assert id1 != id2

    async def test_execute_success(self, executor, sample_request):
        """Test successful execution."""
        provider = executor._registry.get_provider("mock")

        async def execute_func(p, m, req):
            return ChatCompletionResponse(
                id="chatcmpl-test",
                object="chat.completion",
                created=int(time.time()),
                model=m,
                choices=[],
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        result = await executor.execute(sample_request, execute_func)

        assert isinstance(result, ChatCompletionResponse)

    async def test_execute_retry_on_failure(self, executor, sample_request):
        """Test retry on transient failure."""
        call_count = 0

        async def execute_func(p, m, req):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ProviderError("transient error", status_code=503, retryable=True)
            return ChatCompletionResponse(
                id="chatcmpl-test",
                object="chat.completion",
                created=int(time.time()),
                model=m,
                choices=[],
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        result = await executor.execute(sample_request, execute_func)

        assert isinstance(result, ChatCompletionResponse)
        assert call_count == 2

    async def test_execute_no_retry_on_non_retryable(self, executor, sample_request):
        """Test no retry on non-retryable error."""
        call_count = 0

        async def execute_func(p, m, req):
            nonlocal call_count
            call_count += 1
            raise ProviderError("auth failed", error_type="authentication_error", retryable=False)

        with pytest.raises(ProviderError) as exc_info:
            await executor.execute(sample_request, execute_func)

        assert exc_info.value.error_type == "authentication_error"
        assert call_count == 1

    async def test_execute_fallback_after_retries_exhausted(self, executor, sample_request):
        """Test fallback after retries exhausted."""
        call_count = {"mock": 0, "mock-backup": 0}

        async def execute_func(p, m, req):
            call_count[p.name] += 1
            if p.name == "mock":
                raise ProviderError("provider failed", status_code=503, retryable=True)
            return ChatCompletionResponse(
                id="chatcmpl-test",
                object="chat.completion",
                created=int(time.time()),
                model=m,
                choices=[],
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        result = await executor.execute(sample_request, execute_func)

        assert isinstance(result, ChatCompletionResponse)
        # Initial provider (mock) exhausts 3 attempts, then fallback to mock-backup succeeds on 1st call
        assert call_count["mock"] == 3
        assert call_count["mock-backup"] == 1

    async def test_execute_circuit_breaker_open_triggers_fallback(self, executor, sample_request):
        """Test circuit breaker open triggers immediate fallback."""
        from app.reliability.circuit_breaker import circuit_breaker_registry

        # Force circuit breaker open
        breaker = await circuit_breaker_registry.get_breaker("mock")
        threshold = breaker.failure_threshold
        for _ in range(threshold):
            await breaker.record_failure(Exception("error"))

        assert breaker.is_available() is False

        call_count = {"mock": 0, "mock-backup": 0}

        async def execute_func(p, m, req):
            call_count[p.name] += 1
            if p.name == "mock":
                raise ProviderError("should not be called", status_code=503, retryable=True)
            return ChatCompletionResponse(
                id="chatcmpl-test",
                object="chat.completion",
                created=int(time.time()),
                model=m,
                choices=[],
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

        result = await executor.execute(sample_request, execute_func)

        assert isinstance(result, ChatCompletionResponse)
        assert call_count["mock"] == 0  # Should not call mock due to circuit breaker
        assert call_count["mock-backup"] == 1  # Immediate fallback succeeds on 1st attempt

    async def test_execute_deadline_exceeded(self, executor, sample_request):
        """Test request deadline enforcement."""
        with patch("app.reliability.executor.REQUEST_DEADLINE_SECONDS", 0.1):
            call_count = 0

            async def execute_func(p, m, req):
                nonlocal call_count
                call_count += 1
                await asyncio.sleep(0.2)  # Longer than deadline
                return ChatCompletionResponse(
                    id="chatcmpl-test",
                    object="chat.completion",
                    created=int(time.time()),
                    model=m,
                    choices=[],
                    usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                )

            with pytest.raises(ProviderError) as exc_info:
                await executor.execute(sample_request, execute_func)

            assert exc_info.value.status_code == 504
            assert "deadline" in exc_info.value.message.lower()

    async def test_execute_deadline_during_retry(self, executor, sample_request):
        """Test deadline checked between retries."""
        with patch("app.reliability.executor.REQUEST_DEADLINE_SECONDS", 0.15):
            with patch("app.reliability.config.INITIAL_RETRY_DELAY_SECONDS", 0.2):
                call_count = 0

                async def execute_func(p, m, req):
                    nonlocal call_count
                    call_count += 1
                    raise ProviderError("transient error", status_code=503, retryable=True)

                with pytest.raises(ProviderError) as exc_info:
                    await executor.execute(sample_request, execute_func)

                # Should not retry due to deadline
                assert call_count == 1
                assert exc_info.value.status_code == 504

    async def test_execute_streaming_success(self, executor, sample_streaming_request):
        """Test successful streaming execution."""
        async def execute_stream_func(p, m, req):
            for i in range(3):
                yield ChatCompletionChunk(
                    id="chatcmpl-test",
                    object="chat.completion.chunk",
                    created=int(time.time()),
                    model=m,
                    choices=[{
                        "index": 0,
                        "delta": {"content": f"chunk {i}"},
                        "finish_reason": None,
                    }],
                )
            # Final chunk
            yield ChatCompletionChunk(
                id="chatcmpl-test",
                object="chat.completion.chunk",
                created=int(time.time()),
                model=m,
                choices=[{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }],
            )

        gen = await executor.execute_streaming(sample_streaming_request, execute_stream_func)

        chunks = []
        async for chunk in gen:
            chunks.append(chunk)

        assert len(chunks) == 4  # 3 content + 1 final

    async def test_execute_streaming_circuit_breaker_open(self, executor):
        """Test streaming fails fast with 503 when circuit breaker open on explicit model (no fallback)."""
        from app.reliability.circuit_breaker import circuit_breaker_registry

        breaker = await circuit_breaker_registry.get_breaker("mock")
        for _ in range(10):
            await breaker.record_failure(Exception("error"))

        assert breaker.is_available() is False

        explicit_streaming_request = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
            stream=True,
        )

        called = False

        async def execute_stream_func(p, m, req):
            nonlocal called
            called = True
            yield ChatCompletionChunk(
                id="chatcmpl-test",
                object="chat.completion.chunk",
                created=int(time.time()),
                model=m,
                choices=[{"index": 0, "delta": {"content": "test"}, "finish_reason": None}],
            )

        with pytest.raises(ProviderError) as exc_info:
            await executor.execute_streaming(explicit_streaming_request, execute_stream_func)

        assert exc_info.value.status_code == 503
        assert "circuit breaker" in exc_info.value.message.lower()
        assert called is False

    async def test_execute_streaming_circuit_breaker_open_triggers_fallback(self, executor, sample_streaming_request):
        """Test streaming skips OPEN circuit and falls back on auto model."""
        from app.reliability.circuit_breaker import circuit_breaker_registry

        breaker = await circuit_breaker_registry.get_breaker("mock")
        for _ in range(breaker.failure_threshold):
            await breaker.record_failure(Exception("error"))

        call_count = {"mock": 0, "mock-backup": 0}

        async def execute_stream_func(p, m, req):
            call_count[p.name] += 1
            yield ChatCompletionChunk(
                id="chatcmpl-test",
                object="chat.completion.chunk",
                created=int(time.time()),
                model=m,
                choices=[{"index": 0, "delta": {"content": f"from {p.name}"}, "finish_reason": None}],
            )
            yield ChatCompletionChunk(
                id="chatcmpl-test",
                object="chat.completion.chunk",
                created=int(time.time()),
                model=m,
                choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
            )

        gen = await executor.execute_streaming(sample_streaming_request, execute_stream_func)
        chunks = [c async for c in gen]
        assert call_count["mock"] == 0
        assert call_count["mock-backup"] == 1
        assert chunks[0].choices[0].delta.content == "from mock-backup"

    async def test_execute_streaming_fallback_before_first_chunk(self, executor, sample_streaming_request):
        """Test fallback works before first chunk in streaming."""
        call_count = {"mock": 0, "mock-backup": 0}

        async def execute_stream_func(p, m, req):
            call_count[p.name] += 1
            if p.name == "mock":
                raise ProviderError("stream failed", status_code=503, retryable=True)

            # Backup provider succeeds
            for i in range(2):
                yield ChatCompletionChunk(
                    id="chatcmpl-test",
                    object="chat.completion.chunk",
                    created=int(time.time()),
                    model=m,
                    choices=[{"index": 0, "delta": {"content": f"chunk {i}"}, "finish_reason": None}],
                )
            yield ChatCompletionChunk(
                id="chatcmpl-test",
                object="chat.completion.chunk",
                created=int(time.time()),
                model=m,
                choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
            )

        gen = await executor.execute_streaming(sample_streaming_request, execute_stream_func)

        chunks = []
        async for chunk in gen:
            chunks.append(chunk)

        assert len(chunks) == 3  # 2 content + 1 final
        assert call_count["mock"] == 3  # Exhausts retry policy before fallback
        assert call_count["mock-backup"] == 1

    async def test_execute_streaming_error_after_first_chunk(self, executor, sample_streaming_request):
        """Test error after first chunk doesn't trigger fallback."""
        chunk_yielded = False

        async def execute_stream_func(p, m, req):
            nonlocal chunk_yielded
            # First chunk succeeds
            yield ChatCompletionChunk(
                id="chatcmpl-test",
                object="chat.completion.chunk",
                created=int(time.time()),
                model=m,
                choices=[{"index": 0, "delta": {"content": "first"}, "finish_reason": None}],
            )
            chunk_yielded = True

            # Then error
            raise ProviderError("stream error mid-way", status_code=503, retryable=True)

        gen = await executor.execute_streaming(sample_streaming_request, execute_stream_func)

        chunks = []
        with pytest.raises(ProviderError):
            async for chunk in gen:
                chunks.append(chunk)

        # Should have yielded first chunk
        assert len(chunks) == 1
        assert chunks[0].choices[0].delta.content == "first"
        assert chunk_yielded is True

    async def test_execute_streaming_deadline(self, executor, sample_streaming_request):
        """Test streaming respects deadline."""
        with patch("app.reliability.executor.REQUEST_DEADLINE_SECONDS", 0.1):
            async def execute_stream_func(p, m, req):
                await asyncio.sleep(0.2)
                yield ChatCompletionChunk(
                    id="chatcmpl-test",
                    object="chat.completion.chunk",
                    created=int(time.time()),
                    model=m,
                    choices=[{"index": 0, "delta": {"content": "test"}, "finish_reason": None}],
                )

            gen = await executor.execute_streaming(sample_streaming_request, execute_stream_func)

            with pytest.raises(ProviderError) as exc_info:
                async for chunk in gen:
                    pass

            assert exc_info.value.status_code == 504


class TestReliabilityEvent:
    """Tests for ReliabilityEvent dataclass."""

    def test_reliability_event_creation(self):
        """Test ReliabilityEvent creation."""
        event = ReliabilityEvent(
            event_type="retry",
            request_id="req-123",
            provider="mock",
            model="mock-1",
            attempt=1,
            reason="timeout",
            duration_ms=100.5,
            circuit_state="open",
        )

        assert event.event_type == "retry"
        assert event.request_id == "req-123"
        assert event.provider == "mock"
        assert event.model == "mock-1"
        assert event.attempt == 1
        assert event.reason == "timeout"
        assert event.duration_ms == 100.5
        assert event.circuit_state == "open"


class TestCreateReliabilityExecutor:
    """Tests for create_reliability_executor factory."""

    def test_create_reliability_executor(self):
        """Test factory creates executor."""
        registry = ProviderRegistry()
        router = RouterEngine(registry)

        with patch("app.reliability.executor.RELIABILITY_ENABLED", True):
            executor = create_reliability_executor(registry, router)

        assert isinstance(executor, ReliabilityExecutor)
        assert executor._enabled is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])