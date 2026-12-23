"""Regression and integration tests for P7 gateway stabilization."""

import asyncio
import json
import time
from typing import AsyncGenerator
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from httpx import Response
from openai import AsyncOpenAI

from app.errors import ProviderError
from app.main import app, lifespan
from app.providers.base import Provider
from app.providers.gemini import GeminiProvider
from app.providers.mock import MockProvider
from app.providers.openrouter import OpenRouterProvider
from app.providers.registry import ProviderRegistry
from app.reliability.circuit_breaker import CircuitBreaker, CircuitState, circuit_breaker_registry
from app.reliability.executor import ReliabilityExecutor
from app.reliability.fallback import FallbackManager
from app.reliability.retry import RetryPolicy
from app.routing.engine import RouterEngine
from app.routing.models import ModelCapability
from app.routing.policy import RoutingPolicy, RoutingStrategy
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionResponse,
    ChatRequest,
    Choice,
    ChunkChoice,
    DeltaMessage,
    Message,
    Usage,
)


class _DummyTransport(httpx.AsyncBaseTransport):
    """Async mock transport returning scripted responses per URL substring or callable."""

    def __init__(self, handler):
        self._handler = handler
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return await self._handler(request)


# ========================================================================
# Reliability: Retry, Circuit Breaker, Fallback, Deadlines
# ========================================================================


class TestRetryAndCancellationRegression:
    def test_non_retryable_402_403_even_with_api_error_type(self):
        policy = RetryPolicy()
        err_403 = ProviderError("forbidden", status_code=403, retryable=False, error_type="api_error")
        err_402 = ProviderError("no credits", status_code=402, retryable=False, error_type="api_error")
        assert policy.is_retryable(err_403) is False
        assert policy.is_retryable(err_402) is False

    async def test_cancellation_propagates_without_retry(self):
        policy = RetryPolicy(max_attempts=3, initial_delay=0.01, jitter=0.0)
        calls = 0

        async def cancelled_op():
            nonlocal calls
            calls += 1
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await policy.execute(cancelled_op)
        assert calls == 1

    async def test_retry_after_bounded_by_deadline(self):
        policy = RetryPolicy(max_attempts=3, initial_delay=0.01, jitter=0.0)
        calls = 0

        async def rate_limited():
            nonlocal calls
            calls += 1
            err = ProviderError("rate limit", status_code=429, retryable=True)
            err.headers = {"Retry-After": "10.0"}
            raise err

        start = time.monotonic()
        with pytest.raises(ProviderError) as exc_info:
            await policy.execute(rate_limited, deadline=start + 0.1)
        elapsed = time.monotonic() - start
        assert exc_info.value.status_code == 504
        assert calls == 1
        assert elapsed < 0.25


class TestCircuitBreakerConcurrencyAndCancellation:
    async def test_half_open_probe_limit_is_concurrency_safe(self):
        breaker = CircuitBreaker(
            name="concurrent-probe-test",
            failure_threshold=1,
            recovery_seconds=0.02,
            half_open_probes=2,
        )
        await breaker.record_failure(ProviderError("down", status_code=503, retryable=True))
        assert breaker.state == CircuitState.OPEN

        await asyncio.sleep(0.03)
        results = await asyncio.gather(
            breaker.acquire_permission(),
            breaker.acquire_permission(),
            breaker.acquire_permission(),
            breaker.acquire_permission(),
        )
        assert sum(1 for r in results if r) == 2

    async def test_cancelled_probe_releases_slot_for_recovery(self):
        breaker = CircuitBreaker(
            name="cancel-probe-test",
            failure_threshold=1,
            recovery_seconds=0.02,
            half_open_probes=1,
        )
        await breaker.record_failure(ProviderError("down", status_code=503, retryable=True))
        await asyncio.sleep(0.03)

        assert await breaker.acquire_permission() is True
        # Probe slot is occupied, second caller blocked
        assert await breaker.acquire_permission() is False

        # Probe is cancelled -> slot released
        await breaker.release_probe()
        assert await breaker.acquire_permission() is True
        await breaker.record_success()
        assert await breaker.get_state() == CircuitState.CLOSED


class TestFallbackAndExecutorRegression:
    @pytest.fixture(autouse=True)
    async def _reset_breakers(self):
        await circuit_breaker_registry.reset_all()
        yield
        await circuit_breaker_registry.reset_all()

    async def test_successful_retry_does_not_trigger_fallback(self):
        reg = ProviderRegistry()
        reg._providers.clear()
        reg._model_to_provider.clear()
        p1 = MockProvider(latency=0.0, seed=1)
        p2 = MockProvider(latency=0.0, seed=2)
        p2.name = "mock-backup"
        p2.model_id = "mock-backup-1"
        reg.register(p1)
        reg.register(p2)

        router = RouterEngine(reg)
        executor = ReliabilityExecutor(reg, router)

        calls = {"mock": 0, "mock-backup": 0}

        async def op(p, m, req):
            calls[p.name] += 1
            if p.name == "mock" and calls["mock"] == 1:
                raise ProviderError("transient", status_code=503, retryable=True)
            return ChatCompletionResponse(
                id="chatcmpl-ok",
                model=m,
                choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="ok"))],
                usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )

        with patch("app.reliability.config.INITIAL_RETRY_DELAY_SECONDS", 0.01):
            req = ChatRequest(model="auto", messages=[Message(role="user", content="Hi")])
            resp = await executor.execute(req, op)

        assert resp.choices[0].message.content == "ok"
        assert calls == {"mock": 2, "mock-backup": 0}
        breaker = await circuit_breaker_registry.get_breaker("mock")
        stats = await breaker.get_stats()
        assert stats["total_successes"] == 1
        assert stats["failure_count"] == 0

    def test_mock_provider_not_fallback_for_real_provider_by_default(self):
        reg = ProviderRegistry()
        reg._providers.clear()
        reg._model_to_provider.clear()
        reg.register(MockProvider(latency=0.0))
        reg.register(GeminiProvider(api_key="dummy-gemini-key"))

        router = RouterEngine(reg)
        manager = FallbackManager(reg, router, allow_mock_fallback=False)
        req = ChatRequest(model="auto", messages=[Message(role="user", content="Hi")])

        candidates = manager.get_fallback_candidates(
            failed_provider="gemini",
            failed_model="gemini-1.5-flash",
            request=req,
        )
        assert all(p != "mock" for p, _ in candidates)

        manager_allowed = FallbackManager(reg, router, allow_mock_fallback=True)
        candidates_allowed = manager_allowed.get_fallback_candidates(
            failed_provider="gemini",
            failed_model="gemini-1.5-flash",
            request=req,
        )
        assert any(p == "mock" for p, _ in candidates_allowed)

    async def test_streaming_pre_chunk_retry_without_fallback(self):
        reg = ProviderRegistry()
        reg._providers.clear()
        reg._model_to_provider.clear()
        p1 = MockProvider(latency=0.0, seed=1)
        p2 = MockProvider(latency=0.0, seed=2)
        p2.name = "mock-backup"
        p2.model_id = "mock-backup-1"
        reg.register(p1)
        reg.register(p2)

        router = RouterEngine(reg)
        executor = ReliabilityExecutor(reg, router)
        calls = {"mock": 0, "mock-backup": 0}

        async def stream_op(p, m, req):
            calls[p.name] += 1
            if calls["mock"] == 1:
                raise ProviderError("transient connect", status_code=503, retryable=True)
            yield ChatCompletionChunk(
                id="chatcmpl-stream",
                model=m,
                choices=[ChunkChoice(index=0, delta=DeltaMessage(role="assistant", content="hello"))],
            )
            yield ChatCompletionChunk(
                id="chatcmpl-stream",
                model=m,
                choices=[ChunkChoice(index=0, delta=DeltaMessage(), finish_reason="stop")],
            )

        with patch("app.reliability.config.INITIAL_RETRY_DELAY_SECONDS", 0.01):
            req = ChatRequest(model="auto", messages=[Message(role="user", content="Hi")], stream=True)
            gen = await executor.execute_streaming(req, stream_op)
            chunks = [c async for c in gen]

        assert len(chunks) == 2
        assert calls == {"mock": 2, "mock-backup": 0}

    async def test_streaming_cancellation_closes_upstream_and_does_not_trip_breaker(self):
        reg = ProviderRegistry()
        reg._providers.clear()
        reg._model_to_provider.clear()
        reg.register(MockProvider(latency=0.0, seed=1))
        executor = ReliabilityExecutor(reg, RouterEngine(reg))

        upstream_closed = False

        async def stream_op(p, m, req):
            nonlocal upstream_closed
            try:
                yield ChatCompletionChunk(
                    id="chatcmpl-cancel",
                    model=m,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(role="assistant", content="one"))],
                )
                await asyncio.sleep(5.0)
                yield ChatCompletionChunk(
                    id="chatcmpl-cancel",
                    model=m,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(), finish_reason="stop")],
                )
            finally:
                upstream_closed = True

        req = ChatRequest(model="auto", messages=[Message(role="user", content="Hi")], stream=True)
        gen = await executor.execute_streaming(req, stream_op)
        first = await gen.__anext__()
        assert first.choices[0].delta.content == "one"

        # Generator created and first chunk read -> breaker must NOT have recorded success yet
        breaker = await circuit_breaker_registry.get_breaker("mock")
        stats_mid = await breaker.get_stats()
        assert stats_mid["total_successes"] == 0

        await gen.aclose()
        assert upstream_closed is True
        stats_after = await breaker.get_stats()
        assert stats_after["total_failures"] == 0
        assert stats_after["total_successes"] == 0


# ========================================================================
# Routing & OpenRouter Explicit Resolution
# ========================================================================


class TestRoutingCorrectness:
    def _multi_provider_registry(self) -> ProviderRegistry:
        reg = ProviderRegistry()
        reg._providers.clear()
        reg._model_to_provider.clear()
        reg.register(MockProvider(latency=0.0))
        reg.register(GeminiProvider(api_key="dummy-gemini"))
        reg.register(OpenRouterProvider(api_key="dummy-openrouter"))
        return reg

    def test_task_aware_strategy_actually_routes_categories(self):
        reg = self._multi_provider_registry()
        policy = RoutingPolicy(
            strategy=RoutingStrategy.TASK_AWARE,
            default_provider="gemini",
            provider_priorities={"openrouter": 10, "gemini": 20, "mock": 100},
            task_category_mapping={
                "coding": "openrouter",
                "reasoning": "openrouter",
                "summarization": "gemini",
                "general_chat": "gemini",
            },
        )
        engine = RouterEngine(reg, policy=policy)

        coding_req = ChatRequest(model="auto", messages=[Message(role="user", content="Write a Python function")])
        p, d = engine.resolve(coding_req)
        assert p.name == "openrouter"
        assert d.matched_rule == "task_category:coding"
        assert coding_req.model == "auto"

        sum_req = ChatRequest(model="auto", messages=[Message(role="user", content="Summarize this document")])
        p2, d2 = engine.resolve(sum_req)
        assert p2.name == "gemini"
        assert d2.matched_rule == "task_category:summarization"

        chat_req = ChatRequest(model="auto", messages=[Message(role="user", content="Hello there")])
        p3, d3 = engine.resolve(chat_req)
        # MockProvider is isolated when real providers are configured; general_chat routes to gemini
        assert p3.name == "gemini"
        assert d3.matched_rule == "task_category:general_chat"

    def test_priority_and_default_strategies_and_tie_break(self):
        reg = self._multi_provider_registry()

        priority_policy = RoutingPolicy(
            strategy=RoutingStrategy.PRIORITY,
            default_provider="gemini",
            provider_priorities={"gemini": 10, "openrouter": 10, "mock": 100},
            task_category_mapping={},
        )
        req = ChatRequest(model="auto", messages=[Message(role="user", content="Hi")])
        p, d = RouterEngine(reg, policy=priority_policy).resolve(req)
        # Tie on priority 10 breaks deterministically by provider name ("gemini" < "openrouter")
        assert p.name == "gemini"
        assert d.matched_rule == "priority_rule"

        default_policy = RoutingPolicy(
            strategy=RoutingStrategy.DEFAULT,
            default_provider="gemini",
            provider_priorities={"openrouter": 10, "gemini": 20, "mock": 100},
        )
        p_def, d_def = RouterEngine(reg, policy=default_policy).resolve(req)
        assert p_def.name == "gemini"
        assert d_def.matched_rule == "default_provider"

    def test_capability_mismatch_and_unconfigured_provider_skipped(self):
        reg = ProviderRegistry()
        reg._providers.clear()
        reg._model_to_provider.clear()
        reg.register(GeminiProvider(api_key=""))  # unconfigured -> skipped
        reg.register(MockProvider(latency=0.0))

        engine = RouterEngine(reg)
        # Restrict mock capability to disallow temperature
        engine._capabilities["mock-1"] = ModelCapability(
            model_id="mock-1",
            provider="mock",
            supported_input_modalities=["text"],
            supported_output_modalities=["text"],
            supported_parameters=["max_tokens"],
        )

        req_ok = ChatRequest(model="auto", messages=[Message(role="user", content="Hi")], max_tokens=10)
        p_ok, _ = engine.resolve(req_ok)
        assert p_ok.name == "mock"

        req_bad = ChatRequest(model="auto", messages=[Message(role="user", content="Hi")], temperature=0.5)
        with pytest.raises(ProviderError) as exc_info:
            engine.resolve(req_bad)
        assert exc_info.value.status_code == 503

    def test_gemini_supported_models_and_openrouter_explicit_before_catalogue(self):
        reg = self._multi_provider_registry()
        engine = RouterEngine(reg)

        # Gemini multi-model resolution
        p_gem, d_gem = engine.resolve(
            ChatRequest(model="gemini-1.5-pro", messages=[Message(role="user", content="Hi")])
        )
        assert p_gem.name == "gemini"
        assert d_gem.selected_model == "gemini-1.5-pro"

        # OpenRouter namespaced resolution BEFORE catalogue fetch
        p_or, d_or = engine.resolve(
            ChatRequest(model="openrouter:anthropic/claude-3-haiku", messages=[Message(role="user", content="Hi")])
        )
        assert p_or.name == "openrouter"
        assert d_or.selected_model == "openrouter:anthropic/claude-3-haiku"

        # Once catalogue IS fetched and populated, unknown model is rejected with 404
        from app.providers.openrouter import OpenRouterModel
        from datetime import datetime
        p_or._catalogue._models["anthropic/claude-3-haiku"] = OpenRouterModel(
            id="anthropic/claude-3-haiku", name="Claude 3 Haiku", context_length=200000
        )
        p_or._catalogue._last_fetch = datetime.now()

        with pytest.raises(ProviderError) as exc_info:
            engine.resolve(
                ChatRequest(model="openrouter:does/not-exist", messages=[Message(role="user", content="Hi")])
            )
        assert exc_info.value.status_code == 404

    async def test_selected_model_reaches_provider_without_mutating_request(self):
        reg = ProviderRegistry()
        reg._providers.clear()
        reg._model_to_provider.clear()

        class CapturingProvider(Provider):
            name = "gemini"
            model_id = "gemini-1.5-flash"
            seen_models: list[str] = []

            async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
                self.seen_models.append(request.model)
                return ChatCompletionResponse(
                    id="chatcmpl-cap",
                    model=request.model,
                    choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="hi"))],
                    usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                )

            async def stream(self, request: ChatRequest) -> AsyncGenerator[ChatCompletionChunk, None]:
                yield ChatCompletionChunk(
                    id="chatcmpl-cap",
                    model=request.model,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(content="hi"), finish_reason="stop")],
                )

            async def health(self) -> bool:
                return True

        cap_provider = CapturingProvider()
        reg.register(cap_provider)
        router = RouterEngine(reg, RoutingPolicy(strategy=RoutingStrategy.DEFAULT, default_provider="gemini"))
        executor = ReliabilityExecutor(reg, router)

        original_req = ChatRequest(model="auto", messages=[Message(role="user", content="Hi")])
        resp = await executor.execute(original_req, lambda p, m, r: p.chat(r))

        assert original_req.model == "auto"
        assert cap_provider.seen_models == ["gemini-1.5-flash"]
        assert resp.model == "gemini-1.5-flash"


# ========================================================================
# Provider Mocked End-to-End, Error Hardening & Lifecycle
# ========================================================================


class TestProviderMockedEndToEndAndLifecycle:
    async def test_gemini_end_to_end_stream_and_malformed_and_no_secret_leak(self):
        secret = "AIzaSy-DUMMY-GEMINI-SECRET-12345"

        async def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "streamGenerateContent" in url:
                sse = (
                    'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}\n\n'
                    'data: {"candidates":[{"content":{"parts":[{"text":" Gemini"}]},"finishReason":"STOP"}]}\n\n'
                ).encode()
                return Response(200, content=sse, headers={"content-type": "text/event-stream"})
            if "bad-json" in url:
                return Response(200, content=b"not-json")
            if "unauth" in url:
                return Response(401, json={"error": {"message": f"Invalid key {secret}", "status": "UNAUTHENTICATED"}})
            return Response(500, json={"error": {"message": "server err"}})

        client = httpx.AsyncClient(transport=_DummyTransport(handler))
        provider = GeminiProvider(api_key=secret, default_model="gemini-1.5-flash", client=client)

        chunks = [
            c async for c in provider.stream(
                ChatRequest(model="gemini-1.5-flash", messages=[Message(role="user", content="hi")], stream=True)
            )
        ]
        assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Hello Gemini"
        assert chunks[-1].choices[0].finish_reason == "stop"

        with pytest.raises(ProviderError) as err_malformed:
            await provider.chat(
                ChatRequest(model="bad-json", messages=[Message(role="user", content="hi")])
            )
        assert err_malformed.value.status_code == 502

        with pytest.raises(ProviderError) as err_auth:
            await provider.chat(
                ChatRequest(model="unauth", messages=[Message(role="user", content="hi")])
            )
        assert err_auth.value.status_code == 401
        assert secret not in err_auth.value.message
        await client.aclose()

    async def test_openrouter_end_to_end_stream_catalogue_dedup_and_no_secret_leak(self):
        secret = "sk-or-v1-DUMMY-OPENROUTER-SECRET-9999"
        catalogue_fetches = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal catalogue_fetches
            url = str(request.url)
            if url.endswith("/models"):
                catalogue_fetches += 1
                return Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "anthropic/claude-3-haiku",
                                "name": "Claude 3 Haiku",
                                "context_length": 200000,
                                "supported_parameters": ["temperature", "max_tokens"],
                            }
                        ]
                    },
                )
            body = json.loads(request.content.decode())
            if body.get("stream"):
                assert body["model"] == "anthropic/claude-3-haiku"
                sse = (
                    b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                    b'data: {"choices":[{"delta":{"content":" there"},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return Response(200, content=sse, headers={"content-type": "text/event-stream"})
            if body.get("model") == "unauth":
                return Response(
                    401,
                    json={"error": {"message": f"Bad key {secret}", "code": 401, "type": "authentication_error"}},
                )
            return Response(200, content=b"{bad")

        client = httpx.AsyncClient(transport=_DummyTransport(handler))
        provider = OpenRouterProvider(api_key=secret, client=client)

        # Concurrent catalogue fetches deduplicate into 1 HTTP request
        r1, r2 = await asyncio.gather(provider.get_catalogue_models(), provider.get_catalogue_models())
        assert "anthropic/claude-3-haiku" in r1
        assert r1 == r2
        assert catalogue_fetches == 1

        chunks = [
            c async for c in provider.stream(
                ChatRequest(
                    model="openrouter:anthropic/claude-3-haiku",
                    messages=[Message(role="user", content="hi")],
                    stream=True,
                )
            )
        ]
        assert chunks[0].model == "openrouter:anthropic/claude-3-haiku"
        assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Hi there"

        with pytest.raises(ProviderError) as err_auth:
            await provider.chat(
                ChatRequest(model="openrouter:unauth", messages=[Message(role="user", content="hi")])
            )
        assert err_auth.value.status_code == 401
        assert secret not in err_auth.value.message
        await client.aclose()

    async def test_provider_client_ownership_and_app_lifespan_cleanup(self):
        external_client = httpx.AsyncClient()
        gem_ext = GeminiProvider(api_key="dummy", client=external_client)
        await gem_ext.close()
        assert external_client.is_closed is False
        await external_client.aclose()

        gem_owned = GeminiProvider(api_key="dummy")
        or_owned = OpenRouterProvider(api_key="dummy")
        assert gem_owned._client.is_closed is False
        assert or_owned._client.is_closed is False

        test_reg = ProviderRegistry()
        test_reg._providers["gem_owned"] = gem_owned
        test_reg._providers["or_owned"] = or_owned
        with patch("app.main.registry", test_reg):
            async with lifespan(app):
                assert gem_owned._client.is_closed is False
            assert gem_owned._client.is_closed is True
            assert or_owned._client.is_closed is True


# ========================================================================
# Endpoint Streaming Integration & OpenAI Python SDK Compatibility
# ========================================================================


class TestStreamingEndpointAndOpenAISDK:
    @pytest.fixture(autouse=True)
    async def _reset_breakers(self):
        await circuit_breaker_registry.reset_all()
        yield
        await circuit_breaker_registry.reset_all()

    def test_endpoint_streaming_pre_chunk_fallback_and_mid_stream_error(self, monkeypatch):
        from app.providers.registry import registry as global_registry

        class FailThenBackup(Provider):
            name = "mock"
            model_id = "mock-1"

            async def chat(self, request: ChatRequest):
                raise ProviderError("unused", status_code=503, retryable=True)

            async def stream(self, request: ChatRequest):
                raise ProviderError("primary stream down", status_code=503, retryable=True)
                yield  # pragma: no cover

            async def health(self) -> bool:
                return True

        class BackupStream(Provider):
            name = "mock-backup"
            model_id = "mock-backup-1"

            async def chat(self, request: ChatRequest):
                raise ProviderError("unused", status_code=503, retryable=True)

            async def stream(self, request: ChatRequest):
                yield ChatCompletionChunk(
                    id="chatcmpl-fb",
                    model=self.model_id,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(role="assistant", content="backup-ok"))],
                )
                yield ChatCompletionChunk(
                    id="chatcmpl-fb",
                    model=self.model_id,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(), finish_reason="stop")],
                )

            async def health(self) -> bool:
                return True

        monkeypatch.setattr(global_registry, "_providers", {"mock": FailThenBackup(), "mock-backup": BackupStream()})
        monkeypatch.setattr(
            global_registry,
            "_model_to_provider",
            {"mock": "mock", "mock-1": "mock", "mock-backup": "mock-backup", "mock-backup-1": "mock-backup"},
        )
        monkeypatch.setattr("app.reliability.config.INITIAL_RETRY_DELAY_SECONDS", 0.01)

        client = TestClient(app)
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert resp.status_code == 200
        assert resp.text.count("backup-ok") == 1
        assert resp.text.count("data: [DONE]") == 1

        # Mid-stream failure after commit: emits error event WITHOUT [DONE]
        class MidFail(Provider):
            name = "mock"
            model_id = "mock-1"

            async def chat(self, request: ChatRequest):
                raise ProviderError("unused")

            async def stream(self, request: ChatRequest):
                yield ChatCompletionChunk(
                    id="chatcmpl-mid",
                    model=self.model_id,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(role="assistant", content="partial"))],
                )
                raise ProviderError("upstream dropped", status_code=502, retryable=True)

            async def health(self) -> bool:
                return True

        monkeypatch.setattr(global_registry, "_providers", {"mock": MidFail()})
        monkeypatch.setattr(global_registry, "_model_to_provider", {"mock": "mock", "mock-1": "mock"})

        resp_mid = client.post(
            "/v1/chat/completions",
            json={"model": "mock-1", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert resp_mid.status_code == 200
        assert "partial" in resp_mid.text
        assert "upstream dropped" in resp_mid.text
        assert "[DONE]" not in resp_mid.text

    async def test_openai_python_sdk_compatibility(self):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http_client:
            sdk = AsyncOpenAI(
                base_url="http://testserver/v1",
                api_key="anything",
                http_client=http_client,
            )

            models = await sdk.models.list()
            model_ids = [m.id for m in models.data]
            assert "auto" in model_ids
            assert "mock-1" in model_ids

            completion = await sdk.chat.completions.create(
                model="auto",
                messages=[{"role": "user", "content": "SDK test"}],
            )
            assert completion.model == "mock-1"
            assert "Mock reply to: SDK test" in completion.choices[0].message.content
            assert completion.usage.total_tokens > 0

            stream = await sdk.chat.completions.create(
                model="auto",
                messages=[{"role": "user", "content": "SDK stream"}],
                stream=True,
            )
            collected = []
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    collected.append(chunk.choices[0].delta.content)
            assert "Mock reply to: SDK stream" in "".join(collected)
