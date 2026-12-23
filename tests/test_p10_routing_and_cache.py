"""Tests for P10: multi-signal routing, telemetry profiling, isolated exact cache, and admin inspection."""

import json
import sqlite3
from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from httpx import Response

import app.auth as auth_module
import app.config as config
import app.storage.sqlite as sqlite_storage
from app.cache.exact import exact_cache
from app.config import _hash_key
from app.errors import ProviderError
from app.main import app
from app.providers.base import Provider
from app.providers.gemini import GeminiProvider
from app.providers.mock import MockProvider
from app.providers.openrouter import OpenRouterProvider
from app.providers.registry import ProviderRegistry, registry as global_registry
from app.reliability.circuit_breaker import circuit_breaker_registry
from app.routing.engine import RouterEngine
from app.routing.models import ModelCapability
from app.routing.policy import RoutingPolicy, RoutingStrategy
from app.routing.profiler import telemetry_profiler
from app.schemas import ChatRequest, Message
from app.storage.sqlite import SQLiteAPIKeyStore
from app.telemetry.metrics import metrics_registry

ADMIN_SECRET = "mm-p10-admin-secret-4242"


class _MockTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler):
        self._handler = handler
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return await self._handler(request)


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t


@pytest.fixture
async def p10_env(tmp_path, monkeypatch):
    """Isolated SQLite DB, reset cache/profiler/metrics/breakers, and clean registry restoration."""
    db_file = tmp_path / "p10_test.db"
    store = SQLiteAPIKeyStore(db_path=str(db_file))
    store.initialize()

    orig_providers = dict(global_registry._providers)
    orig_model_map = dict(global_registry._model_to_provider)

    monkeypatch.setattr(sqlite_storage, "api_key_store", store)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", _hash_key(ADMIN_SECRET))
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    monkeypatch.setattr(config, "CACHE_ENABLED", True)
    monkeypatch.setattr(config, "CACHE_TTL_SECONDS", 60.0)
    monkeypatch.setattr(config, "CACHE_MAX_ENTRIES", 16)
    monkeypatch.setattr(config, "CACHE_ALLOW_NON_ZERO_TEMP", False)
    monkeypatch.setattr(config, "ROUTING_MIN_SAMPLES", 3)
    monkeypatch.setattr(config, "ROUTING_PROFILE_TTL_SECONDS", 0.0)

    exact_cache.reset()
    exact_cache.set_clock(None)
    telemetry_profiler.invalidate()
    metrics_registry.reset()
    await circuit_breaker_registry.reset_all()

    _rec_a, key_a = store.create_key(
        name="tenant-a",
        requests_per_minute=100,
        tokens_per_minute=100000,
        daily_token_limit=500000,
        monthly_token_limit=5000000,
    )
    _rec_b, key_b = store.create_key(
        name="tenant-b",
        requests_per_minute=100,
        tokens_per_minute=100000,
        daily_token_limit=500000,
        monthly_token_limit=5000000,
    )

    try:
        yield store, _rec_a, key_a, _rec_b, key_b, tmp_path
    finally:
        global_registry._providers = orig_providers
        global_registry._model_to_provider = orig_model_map
        global_registry._router_engine._build_capabilities()
        exact_cache.reset()
        exact_cache.set_clock(None)
        telemetry_profiler.invalidate()
        metrics_registry.reset()
        await circuit_breaker_registry.reset_all()


def _admin_hdrs() -> dict[str, str]:
    return {"Authorization": f"Bearer {ADMIN_SECRET}"}


def _gw_hdrs(key: str, extra: dict | None = None) -> dict[str, str]:
    h = {"Authorization": f"Bearer {key}"}
    if extra:
        h.update(extra)
    return h


# ========================================================================
# Provider Availability Contract & Multi-Signal Routing
# ========================================================================


class TestProviderContractAndMultiSignalRouting:
    def test_is_configured_public_contract_without_private_attribute_inspection(self):
        assert MockProvider(latency=0.0).is_configured() is True
        assert GeminiProvider(api_key="").is_configured() is False
        assert GeminiProvider(api_key="dummy-gem").is_configured() is True
        assert OpenRouterProvider(api_key="").is_configured() is False
        assert OpenRouterProvider(api_key="dummy-or").is_configured() is True

        class CustomUnconfigured(Provider):
            name = "custom"
            model_id = "custom-1"

            def is_configured(self) -> bool:
                return False

            async def chat(self, request):
                raise NotImplementedError

            async def stream(self, request):
                yield  # pragma: no cover

            async def health(self) -> bool:
                return False

        reg = ProviderRegistry()
        reg._providers.clear()
        reg._model_to_provider.clear()
        reg.register(CustomUnconfigured())
        engine = RouterEngine(reg, RoutingPolicy(strategy=RoutingStrategy.BALANCED))
        assert engine._is_provider_available("custom") is False

    def test_cheapest_routing_prefers_known_cheapest_and_penalizes_unknown_pricing(self, p10_env):
        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(MockProvider(latency=0.0))
        global_registry.register(GeminiProvider(api_key="dummy-gem", default_model="gemini-1.5-pro"))
        global_registry.register(OpenRouterProvider(api_key="dummy-or", default_model="openrouter:auto"))
        global_registry._router_engine._build_capabilities()

        req = ChatRequest(model="auto:cheapest", messages=[Message(role="user", content="Hello")])
        provider, decision = global_registry._router_engine.resolve(req)

        # gemini-1.5-flash ($0.075/$0.30) is known & cheapest; openrouter:auto (unknown_pricing) is NOT treated as $0
        assert provider.name == "gemini"
        assert decision.selected_model == "gemini-1.5-flash"
        assert decision.strategy == "cheapest"
        assert decision.routing_strategy == "auto"

        or_scores = [s for s in decision.score_breakdown if s["model"] == "openrouter:auto"]
        assert len(or_scores) == 1
        assert or_scores[0]["pricing_known"] is False
        assert or_scores[0]["cost_score"] == pytest.approx(0.15)

    def test_fastest_routing_uses_cold_start_then_sqlite_latency_after_min_samples(self, p10_env):
        store, _ra, _ka, _rb, _kb, _tmp = p10_env
        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(GeminiProvider(api_key="dummy-gem", default_model="gemini-1.5-flash"))
        global_registry.register(OpenRouterProvider(api_key="dummy-or", default_model="openrouter:auto"))
        global_registry._router_engine._build_capabilities()

        req = ChatRequest(model="auto:fastest", messages=[Message(role="user", content="Hello")])

        # Cold start (< ROUTING_MIN_SAMPLES): equal neutral priors -> tie-break deterministically
        _p_cold, d_cold = global_registry._router_engine.resolve(req)
        assert all(s["is_cold_start"] is True for s in d_cold.score_breakdown)

        # Record 4 attempts: openrouter:auto fast (45ms), gemini-1.5-flash slow (800ms)
        now_iso = datetime.now(timezone.utc).isoformat()
        for i in range(4):
            store.record_request_telemetry(
                request_log={
                    "request_id": f"hist-fast-{i}",
                    "requested_model": "openrouter:auto",
                    "selected_provider": "openrouter",
                    "selected_model": "openrouter:auto",
                    "status_code": 200,
                    "outcome": "success",
                    "latency_ms": 45.0,
                    "usage_source": "unknown",
                    "cost_source": "unknown_usage",
                    "created_at": now_iso,
                },
                attempts=[{
                    "attempt_number": 1,
                    "provider": "openrouter",
                    "model": "openrouter:auto",
                    "is_fallback": False,
                    "outcome": "success",
                    "status_code": 200,
                    "latency_ms": 45.0,
                    "created_at": now_iso,
                }],
            )
            store.record_request_telemetry(
                request_log={
                    "request_id": f"hist-slow-{i}",
                    "requested_model": "gemini-1.5-flash",
                    "selected_provider": "gemini",
                    "selected_model": "gemini-1.5-flash",
                    "status_code": 200,
                    "outcome": "success",
                    "latency_ms": 800.0,
                    "usage_source": "unknown",
                    "cost_source": "unknown_usage",
                    "created_at": now_iso,
                },
                attempts=[{
                    "attempt_number": 1,
                    "provider": "gemini",
                    "model": "gemini-1.5-flash",
                    "is_fallback": False,
                    "outcome": "success",
                    "status_code": 200,
                    "latency_ms": 800.0,
                    "created_at": now_iso,
                }],
            )

        telemetry_profiler.invalidate()
        provider_fast, d_fast = global_registry._router_engine.resolve(req)
        assert provider_fast.name == "openrouter"
        assert d_fast.selected_model == "openrouter:auto"
        assert d_fast.strategy == "fastest"

    async def test_reliable_and_balanced_routing_and_open_circuit_filtering(self, p10_env):
        store, _ra, _ka, _rb, _kb, _tmp = p10_env
        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(MockProvider(latency=0.0))
        global_registry.register(GeminiProvider(api_key="dummy-gem", default_model="gemini-1.5-flash"))
        global_registry.register(OpenRouterProvider(api_key="dummy-or", default_model="openrouter:auto"))
        global_registry._router_engine._build_capabilities()

        # Give openrouter poor reliability (1/4 successes), gemini 4/4 successes
        now_iso = datetime.now(timezone.utc).isoformat()
        for i in range(4):
            store.record_request_telemetry(
                request_log={
                    "request_id": f"rel-or-{i}",
                    "requested_model": "openrouter:auto",
                    "selected_provider": "openrouter",
                    "selected_model": "openrouter:auto",
                    "status_code": 200 if i == 0 else 503,
                    "outcome": "success" if i == 0 else "provider_error",
                    "latency_ms": 100.0,
                    "usage_source": "unknown",
                    "cost_source": "unknown_usage",
                    "created_at": now_iso,
                },
                attempts=[{
                    "attempt_number": 1,
                    "provider": "openrouter",
                    "model": "openrouter:auto",
                    "is_fallback": False,
                    "outcome": "success" if i == 0 else "error",
                    "status_code": 200 if i == 0 else 503,
                    "latency_ms": 100.0,
                    "created_at": now_iso,
                }],
            )
            store.record_request_telemetry(
                request_log={
                    "request_id": f"rel-gem-{i}",
                    "requested_model": "gemini-1.5-flash",
                    "selected_provider": "gemini",
                    "selected_model": "gemini-1.5-flash",
                    "status_code": 200,
                    "outcome": "success",
                    "latency_ms": 100.0,
                    "usage_source": "unknown",
                    "cost_source": "unknown_usage",
                    "created_at": now_iso,
                },
                attempts=[{
                    "attempt_number": 1,
                    "provider": "gemini",
                    "model": "gemini-1.5-flash",
                    "is_fallback": False,
                    "outcome": "success",
                    "status_code": 200,
                    "latency_ms": 100.0,
                    "created_at": now_iso,
                }],
            )

        telemetry_profiler.invalidate()

        p_rel, d_rel = global_registry._router_engine.resolve(
            ChatRequest(model="auto:reliable", messages=[Message(role="user", content="check")])
        )
        assert p_rel.name == "gemini"
        assert d_rel.strategy == "reliable"

        p_bal, d_bal = global_registry._router_engine.resolve(
            ChatRequest(model="auto:balanced", messages=[Message(role="user", content="check")])
        )
        assert p_bal.name == "gemini"
        assert d_bal.strategy == "balanced"

        # Trip BOTH real providers' breakers -> MUST raise 503 and NEVER fall back to MockProvider!
        for pname in ("gemini", "openrouter"):
            br = await circuit_breaker_registry.get_breaker(pname)
            for _ in range(br.failure_threshold):
                await br.record_failure(ProviderError("down", status_code=503, retryable=True))

        with pytest.raises(ProviderError) as exc_info:
            global_registry._router_engine.resolve(
                ChatRequest(model="auto:balanced", messages=[Message(role="user", content="hello")])
            )
        assert exc_info.value.status_code == 503

    def test_context_window_and_streaming_capability_filtering_and_explicit_preservation(self, p10_env):
        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(GeminiProvider(api_key="dummy-gem", default_model="gemini-1.5-flash"))
        global_registry._router_engine._build_capabilities()

        # Restrict gemini-1.5-flash context_window to 20 tokens and disable streaming on gemini-1.5-pro
        global_registry._router_engine._capabilities["gemini-1.5-flash"] = ModelCapability(
            model_id="gemini-1.5-flash",
            provider="gemini",
            context_window=20,
            supported_input_modalities=["text"],
            supported_output_modalities=["text"],
            supports_streaming=True,
        )
        global_registry._router_engine._capabilities["gemini-1.5-pro"] = ModelCapability(
            model_id="gemini-1.5-pro",
            provider="gemini",
            context_window=100_000,
            supported_input_modalities=["text"],
            supported_output_modalities=["text"],
            supports_streaming=False,
        )

        # Long prompt + streaming excludes both small-window flash and non-streaming pro -> selects 2.0-flash
        long_msg = "word " * 80
        _p, d = global_registry._router_engine.resolve(
            ChatRequest(model="auto:balanced", messages=[Message(role="user", content=long_msg)], stream=True)
        )
        assert d.selected_model in ("gemini-2.0-flash-exp", "gemini-2.0-flash-thinking-exp")
        reasons = {f["model"]: f["reason"] for f in d.filtered_out}
        assert reasons["gemini-1.5-flash"] == "context_window_exceeded"
        assert reasons["gemini-1.5-pro"] == "streaming_unsupported"

        # Explicit model selection is preserved unchanged
        p_exp, d_exp = global_registry._router_engine.resolve(
            ChatRequest(model="gemini-1.5-flash", messages=[Message(role="user", content="short")])
        )
        assert p_exp.name == "gemini"
        assert d_exp.selected_model == "gemini-1.5-flash"
        assert d_exp.routing_strategy == "explicit"


# ========================================================================
# Exact-Response Cache, Isolation, TTL/LRU, Quota & Headers
# ========================================================================


class TestExactResponseCache:
    def test_cache_hit_skips_provider_sets_headers_and_zeroes_upstream_tokens(self, p10_env):
        store, rec_a, key_a, _rb, _kb, _tmp = p10_env

        calls = 0

        class CountingMock(MockProvider):
            async def chat(self, request: ChatRequest):
                nonlocal calls
                calls += 1
                return await super().chat(request)

        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(CountingMock(latency=0.0, seed=1))
        global_registry._router_engine._build_capabilities()

        client = TestClient(app)
        payload = {"model": "auto:balanced", "messages": [{"role": "user", "content": "What is 2+2?"}], "temperature": 0.0}

        # 1st call: MISS -> hits provider
        r1 = client.post("/v1/chat/completions", json=payload, headers=_gw_hdrs(key_a))
        assert r1.status_code == 200
        assert r1.headers["X-ModelMesh-Cache"] == "MISS"
        assert r1.headers["X-ModelMesh-Provider"] == "mock"
        assert r1.headers["X-ModelMesh-Model"] == "mock-1"
        assert r1.headers["X-ModelMesh-Routing-Strategy"] == "balanced"
        assert calls == 1

        # 2nd call: HIT -> skips provider, reconciles token reservation to 0, records 0 attempts
        r2 = client.post("/v1/chat/completions", json=payload, headers=_gw_hdrs(key_a))
        assert r2.status_code == 200
        assert r2.headers["X-ModelMesh-Cache"] == "HIT"
        assert r2.json()["choices"][0]["message"]["content"] == r1.json()["choices"][0]["message"]["content"]
        assert calls == 1

        total, logs = store.list_request_logs(include_attempts=True)
        assert total == 2
        hit_log = logs[0]
        assert hit_log["outcome"] == "cache_hit"
        assert hit_log["cache_status"] == "hit"
        assert hit_log["estimated_cost_usd"] == 0.0
        assert hit_log["cost_source"] == "cache_hit"
        assert hit_log["attempts"] == []

        # P8 usage windows: 2 RPM requests counted, tokens only from the 1 MISS (cache hit added 0 tokens)
        win = store.get_usage_summary(rec_a.id)
        assert win["minute"]["request_count"] == 2
        assert win["minute"]["actual_tokens"] == r1.json()["usage"]["total_tokens"]

    def test_strict_tenant_isolation_between_api_keys(self, p10_env):
        _store, _ra, key_a, _rb, key_b, _tmp = p10_env
        calls = 0

        class CountingMock(MockProvider):
            async def chat(self, request: ChatRequest):
                nonlocal calls
                calls += 1
                return await super().chat(request)

        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(CountingMock(latency=0.0, seed=1))
        global_registry._router_engine._build_capabilities()

        client = TestClient(app)
        payload = {"model": "mock-1", "messages": [{"role": "user", "content": "Shared prompt"}], "temperature": 0.0}

        ra = client.post("/v1/chat/completions", json=payload, headers=_gw_hdrs(key_a))
        assert ra.headers["X-ModelMesh-Cache"] == "MISS"

        # Tenant B sending the exact same payload MUST NOT get Tenant A's cached response!
        rb = client.post("/v1/chat/completions", json=payload, headers=_gw_hdrs(key_b))
        assert rb.headers["X-ModelMesh-Cache"] == "MISS"
        assert calls == 2

    def test_cache_eligibility_and_bypass_rules(self, p10_env):
        _store, _ra, key_a, _rb, _kb, _tmp = p10_env
        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(MockProvider(latency=0.0, seed=1))
        global_registry._router_engine._build_capabilities()

        client = TestClient(app)

        # stream=true -> BYPASS
        r_stream = client.post(
            "/v1/chat/completions",
            json={"model": "mock-1", "messages": [{"role": "user", "content": "a"}], "stream": True},
            headers=_gw_hdrs(key_a),
        )
        assert r_stream.headers["X-ModelMesh-Cache"] == "BYPASS"

        # temperature > 0 -> BYPASS
        r_temp = client.post(
            "/v1/chat/completions",
            json={"model": "mock-1", "messages": [{"role": "user", "content": "b"}], "temperature": 0.7},
            headers=_gw_hdrs(key_a),
        )
        assert r_temp.headers["X-ModelMesh-Cache"] == "BYPASS"

        # Cache-Control: no-store -> BYPASS
        r_cc = client.post(
            "/v1/chat/completions",
            json={"model": "mock-1", "messages": [{"role": "user", "content": "c"}]},
            headers=_gw_hdrs(key_a, {"Cache-Control": "no-store"}),
        )
        assert r_cc.headers["X-ModelMesh-Cache"] == "BYPASS"

        # X-ModelMesh-Cache: bypass -> BYPASS
        r_hdr = client.post(
            "/v1/chat/completions",
            json={"model": "mock-1", "messages": [{"role": "user", "content": "c"}]},
            headers=_gw_hdrs(key_a, {"X-ModelMesh-Cache": "bypass"}),
        )
        assert r_hdr.headers["X-ModelMesh-Cache"] == "BYPASS"

    def test_cache_ttl_expiration_and_lru_eviction(self, p10_env, monkeypatch):
        _store, _ra, key_a, _rb, _kb, _tmp = p10_env
        clock = _FakeClock(100.0)
        exact_cache.set_clock(clock)
        monkeypatch.setattr(config, "CACHE_TTL_SECONDS", 10.0)
        monkeypatch.setattr(config, "CACHE_MAX_ENTRIES", 2)

        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(MockProvider(latency=0.0, seed=1))
        global_registry._router_engine._build_capabilities()

        client = TestClient(app)

        # Populate item 1 & item 2
        for msg in ("item-1", "item-2"):
            r = client.post(
                "/v1/chat/completions",
                json={"model": "mock-1", "messages": [{"role": "user", "content": msg}]},
                headers=_gw_hdrs(key_a),
            )
            assert r.headers["X-ModelMesh-Cache"] == "MISS"

        # Touch item-1 -> item-2 becomes LRU
        assert (
            client.post(
                "/v1/chat/completions",
                json={"model": "mock-1", "messages": [{"role": "user", "content": "item-1"}]},
                headers=_gw_hdrs(key_a),
            ).headers["X-ModelMesh-Cache"]
            == "HIT"
        )

        # Insert item-3 -> evicts LRU item-2
        assert (
            client.post(
                "/v1/chat/completions",
                json={"model": "mock-1", "messages": [{"role": "user", "content": "item-3"}]},
                headers=_gw_hdrs(key_a),
            ).headers["X-ModelMesh-Cache"]
            == "MISS"
        )
        assert exact_cache.stats()["entries"] == 2

        # item-2 was evicted -> MISS
        assert (
            client.post(
                "/v1/chat/completions",
                json={"model": "mock-1", "messages": [{"role": "user", "content": "item-2"}]},
                headers=_gw_hdrs(key_a),
            ).headers["X-ModelMesh-Cache"]
            == "MISS"
        )

        # Advance clock past TTL (10s) -> remaining entries expire
        clock.advance(11.0)
        assert (
            client.post(
                "/v1/chat/completions",
                json={"model": "mock-1", "messages": [{"role": "user", "content": "item-2"}]},
                headers=_gw_hdrs(key_a),
            ).headers["X-ModelMesh-Cache"]
            == "MISS"
        )

    def test_rpm_still_enforced_on_cache_hits(self, p10_env):
        store, _ra, _ka, _rb, _kb, _tmp = p10_env
        _r, tight_key = store.create_key(name="tight-cache-rpm", requests_per_minute=2)

        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(MockProvider(latency=0.0, seed=1))
        global_registry._router_engine._build_capabilities()

        client = TestClient(app)
        payload = {"model": "mock-1", "messages": [{"role": "user", "content": "rpm cache"}]}

        assert client.post("/v1/chat/completions", json=payload, headers=_gw_hdrs(tight_key)).headers["X-ModelMesh-Cache"] == "MISS"
        assert client.post("/v1/chat/completions", json=payload, headers=_gw_hdrs(tight_key)).headers["X-ModelMesh-Cache"] == "HIT"
        # 3rd identical request MUST still hit 429 RPM limit!
        r3 = client.post("/v1/chat/completions", json=payload, headers=_gw_hdrs(tight_key))
        assert r3.status_code == 429


# ========================================================================
# Admin Inspection Endpoints, Metrics & SQLite Migration
# ========================================================================


class TestAdminRoutingCacheEndpointsAndMigration:
    def test_admin_routing_and_cache_endpoints_auth_and_behavior(self, p10_env):
        _store, rec_a, key_a, _rb, _kb, _tmp = p10_env
        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(GeminiProvider(api_key="dummy-gem", default_model="gemini-1.5-flash"))
        global_registry._router_engine._build_capabilities()

        client = TestClient(app)

        # Fail-closed auth on all 4 new admin endpoints
        for method, path, body in [
            ("GET", "/admin/v1/routing/profiles", None),
            ("POST", "/admin/v1/routing/explain", {"model": "auto:cheapest", "messages": [{"role": "user", "content": "hi"}]}),
            ("GET", "/admin/v1/cache/stats", None),
            ("POST", "/admin/v1/cache/invalidate", {}),
        ]:
            if method == "GET":
                assert client.get(path).status_code == 401
                assert client.get(path, headers=_gw_hdrs(key_a)).status_code == 401
            else:
                assert client.post(path, json=body).status_code == 401
                assert client.post(path, json=body, headers=_gw_hdrs(key_a)).status_code == 401

        # Profiles endpoint
        prof_resp = client.get("/admin/v1/routing/profiles", headers=_admin_hdrs())
        assert prof_resp.status_code == 200
        models = {item["model"]: item for item in prof_resp.json()["data"]}
        assert "gemini-1.5-flash" in models
        assert models["gemini-1.5-flash"]["pricing"]["known"] is True
        assert models["gemini-1.5-flash"]["is_configured"] is True

        # Explain endpoint (dry-run, no provider call)
        exp_resp = client.post(
            "/admin/v1/routing/explain",
            json={"model": "auto:cheapest", "messages": [{"role": "user", "content": "Write python code"}]},
            headers=_admin_hdrs(),
        )
        assert exp_resp.status_code == 200
        exp_data = exp_resp.json()
        assert exp_data["selected_model"] == "gemini-1.5-flash"
        assert exp_data["strategy"] == "cheapest"
        assert len(exp_data["score_breakdown"]) >= 1

        # Populate cache via mock and verify /cache/stats, /metrics, and /cache/invalidate
        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(MockProvider(latency=0.0, seed=1))
        global_registry._router_engine._build_capabilities()

        client.post(
            "/v1/chat/completions",
            json={"model": "auto:balanced", "messages": [{"role": "user", "content": "cache me"}]},
            headers=_gw_hdrs(key_a),
        )
        client.post(
            "/v1/chat/completions",
            json={"model": "auto:balanced", "messages": [{"role": "user", "content": "cache me"}]},
            headers=_gw_hdrs(key_a),
        )

        stats = client.get("/admin/v1/cache/stats", headers=_admin_hdrs()).json()
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["entries"] == 1

        prom_text = client.get("/metrics").text
        assert 'modelmesh_cache_requests_total{status="hit"} 1' in prom_text
        assert 'modelmesh_cache_requests_total{status="miss"} 1' in prom_text
        assert 'modelmesh_routing_decisions_total{model="mock-1",provider="mock",strategy="balanced"} 1' in prom_text

        inv = client.post(
            "/admin/v1/cache/invalidate",
            json={"key_id": rec_a.id},
            headers=_admin_hdrs(),
        )
        assert inv.status_code == 200
        assert inv.json()["removed"] == 1
        assert client.get("/admin/v1/cache/stats", headers=_admin_hdrs()).json()["entries"] == 0

    def test_backward_compatible_sqlite_migration_on_p9_database(self, tmp_path):
        db_file = tmp_path / "legacy_p9.db"
        conn = sqlite3.connect(str(db_file))
        conn.execute(
            """
            CREATE TABLE request_logs (
                request_id TEXT PRIMARY KEY,
                key_id TEXT NULL,
                key_prefix TEXT NULL,
                requested_model TEXT NOT NULL,
                selected_provider TEXT NULL,
                selected_model TEXT NULL,
                routing_strategy TEXT NULL,
                task_type TEXT NULL,
                is_streaming INTEGER NOT NULL DEFAULT 0,
                status_code INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                ttft_ms REAL NULL,
                prompt_tokens INTEGER NULL,
                completion_tokens INTEGER NULL,
                total_tokens INTEGER NULL,
                usage_source TEXT NOT NULL,
                estimated_cost_usd REAL NULL,
                cost_source TEXT NOT NULL,
                retry_count INTEGER NOT NULL DEFAULT 0,
                fallback_used INTEGER NOT NULL DEFAULT 0,
                error_code TEXT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO request_logs (
                request_id, requested_model, status_code, outcome, latency_ms, usage_source, cost_source, created_at
            ) VALUES ('legacy-req-1', 'mock-1', 200, 'success', 12.0, 'provider_reported', 'mock_zero', '2026-12-21T00:00:00+00:00')
            """
        )
        conn.commit()
        conn.close()

        store = SQLiteAPIKeyStore(db_path=str(db_file))
        store.initialize()

        total, items = store.list_request_logs()
        assert total == 1
        assert items[0]["request_id"] == "legacy-req-1"
        assert items[0]["cache_status"] is None
