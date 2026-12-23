"""Tests for P9: usage/cost tracking, correlation IDs, structured logging, /metrics, analytics APIs, and benchmarks."""

import json
import logging
from io import StringIO

import httpx
import pytest
from fastapi.testclient import TestClient
from httpx import Response

import app.auth as auth_module
import app.config as config
import app.storage.sqlite as sqlite_storage
from app.config import _hash_key
from app.main import app
from app.providers.gemini import GeminiProvider
from app.providers.mock import MockProvider
from app.providers.openrouter import OpenRouterProvider
from app.providers.registry import registry as global_registry
from app.reliability.circuit_breaker import circuit_breaker_registry
from app.storage.sqlite import SQLiteAPIKeyStore
from app.telemetry.logging import JsonLogFormatter, sanitize_request_id
from app.telemetry.metrics import metrics_registry
from app.telemetry.pricing import calculate_cost, load_pricing_table
from benchmarks.run import main as benchmark_main, run_offline_benchmark

ADMIN_SECRET = "mm-p9-admin-secret-5555"


class _MockAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler):
        self._handler = handler

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._handler(request)


@pytest.fixture
async def p9_env(tmp_path, monkeypatch):
    """Isolated temporary SQLite DB, reset metrics/breakers, and deterministic MockProvider."""
    db_file = tmp_path / "p9_test.db"
    store = SQLiteAPIKeyStore(db_path=str(db_file))
    store.initialize()

    orig_providers = dict(global_registry._providers)
    orig_model_map = dict(global_registry._model_to_provider)

    monkeypatch.setattr(sqlite_storage, "api_key_store", store)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", _hash_key(ADMIN_SECRET))
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    metrics_registry.reset()
    await circuit_breaker_registry.reset_all()

    global_registry._providers.clear()
    global_registry._model_to_provider.clear()
    global_registry.register(MockProvider(latency=0.0, seed=1))
    global_registry._router_engine._build_capabilities()

    _rec, gw_key = store.create_key(
        name="p9-test-key",
        requests_per_minute=100,
        tokens_per_minute=100000,
        daily_token_limit=500000,
        monthly_token_limit=5000000,
    )

    try:
        yield store, _rec, gw_key, tmp_path
    finally:
        global_registry._providers = orig_providers
        global_registry._model_to_provider = orig_model_map
        global_registry._router_engine._build_capabilities()
        metrics_registry.reset()
        await circuit_breaker_registry.reset_all()


def _admin_hdrs() -> dict[str, str]:
    return {"Authorization": f"Bearer {ADMIN_SECRET}"}


def _gw_hdrs(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


# ========================================================================
# X-Request-ID & Structured JSON Logging
# ========================================================================


class TestCorrelationAndStructuredLogging:
    def test_sanitize_request_id_accepts_safe_and_rejects_unsafe(self):
        assert sanitize_request_id("trace-abc_123.xyz:1") == "trace-abc_123.xyz:1"
        assert sanitize_request_id("bad id with spaces").startswith("req-")
        assert sanitize_request_id("x" * 65).startswith("req-")
        assert sanitize_request_id("bad\nnewline").startswith("req-")
        assert sanitize_request_id(None).startswith("req-")

    def test_x_request_id_on_json_streaming_and_error_responses(self, p9_env):
        _store, _rec, gw_key, _tmp = p9_env
        client = TestClient(app)

        # Propagates valid incoming header on JSON success
        r_ok = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hello"}]},
            headers={**_gw_hdrs(gw_key), "X-Request-ID": "client-trace-42"},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers["X-Request-ID"] == "client-trace-42"

        # Generates safe ID when incoming header is oversized/unsafe on streaming
        r_stream = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "stream"}], "stream": True},
            headers={**_gw_hdrs(gw_key), "X-Request-ID": "unsafe header\r\ninject"},
        )
        assert r_stream.status_code == 200
        assert r_stream.headers["X-Request-ID"].startswith("req-")

        # Present on 401 and 422 errors
        r_401 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "x"}]},
            headers={"X-Request-ID": "err-401-id"},
        )
        assert r_401.status_code == 401
        assert r_401.headers["X-Request-ID"] == "err-401-id"

        r_422 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": []},
            headers={**_gw_hdrs(gw_key), "X-Request-ID": "err-422-id"},
        )
        assert r_422.status_code == 422
        assert r_422.headers["X-Request-ID"] == "err-422-id"

    def test_structured_json_logs_contain_telemetry_and_never_leak_secrets_or_prompts(self, p9_env):
        _store, rec, gw_key, _tmp = p9_env
        secret_prompt = "CONFIDENTIAL_USER_PROMPT_PAYLOAD_ABC"

        stream = StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JsonLogFormatter())
        app_logger = logging.getLogger("app.main")
        app_logger.addHandler(handler)
        orig_level = app_logger.level
        app_logger.setLevel(logging.INFO)

        try:
            client = TestClient(app)
            resp = client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": secret_prompt}]},
                headers={**_gw_hdrs(gw_key), "X-Request-ID": "log-check-1"},
            )
            assert resp.status_code == 200
        finally:
            app_logger.removeHandler(handler)
            app_logger.setLevel(orig_level)

        raw_logs = stream.getvalue()
        assert gw_key not in raw_logs
        assert ADMIN_SECRET not in raw_logs
        assert secret_prompt not in raw_logs

        parsed_lines = [json.loads(line) for line in raw_logs.strip().splitlines() if line.strip()]
        chat_logs = [p for p in parsed_lines if p.get("request_id") == "log-check-1"]
        assert len(chat_logs) == 1
        entry = chat_logs[0]
        assert entry["key_id"] == rec.id
        assert entry["key_prefix"] == rec.key_prefix
        assert entry["provider"] == "mock"
        assert entry["outcome"] == "success"
        assert "latency_ms" in entry


# ========================================================================
# Pricing & Honest Cost Semantics
# ========================================================================


class TestPricingAndCostCalculation:
    def test_known_unknown_mock_and_split_cost_semantics(self):
        # Mock explicit $0.00
        r_mock = calculate_cost("mock-1", "mock", 100, 50, 150, "provider_reported")
        assert r_mock.estimated_cost_usd == 0.0
        assert r_mock.cost_source == "mock_zero"

        # Known Gemini model with reported usage
        r_gem = calculate_cost("gemini-1.5-flash", "gemini", 1_000_000, 1_000_000, 2_000_000, "provider_reported")
        assert r_gem.estimated_cost_usd == pytest.approx(0.375)
        assert r_gem.cost_source == "calculated"

        # Namespaced openrouter model matches canonical pricing
        r_or = calculate_cost("openrouter:anthropic/claude-3-haiku", "openrouter", 1_000_000, 0, 1_000_000, "estimated")
        assert r_or.estimated_cost_usd == pytest.approx(0.25)
        assert r_or.cost_source == "estimated_usage"

        # Unknown model pricing returns None + 'unknown_pricing' (never $0.00)
        r_unk = calculate_cost("openrouter:unknown/custom-model", "openrouter", 100, 100, 200, "provider_reported")
        assert r_unk.estimated_cost_usd is None
        assert r_unk.cost_source == "unknown_pricing"

        # Total-only without input/output split when input != output price -> unknown_split
        r_split = calculate_cost("gemini-1.5-pro", "gemini", None, None, 500, "provider_reported")
        assert r_split.estimated_cost_usd is None
        assert r_split.cost_source == "unknown_split"

    def test_pricing_override_via_json_and_file(self, tmp_path, monkeypatch):
        price_file = tmp_path / "prices.json"
        price_file.write_text(
            json.dumps({"openrouter:custom/model-a": {"input_per_1m": 2.0, "output_per_1m": 4.0}}),
            encoding="utf-8",
        )
        override_json = json.dumps({"custom/model-b": {"input_per_1m": 1.0, "output_per_1m": 3.0}})

        table = load_pricing_table(pricing_json=override_json, pricing_file=str(price_file))
        res_a = calculate_cost("openrouter:custom/model-a", "openrouter", 500_000, 250_000, 750_000, "provider_reported", table)
        assert res_a.estimated_cost_usd == pytest.approx(2.0)
        res_b = calculate_cost("openrouter:custom/model-b", "openrouter", 1_000_000, 1_000_000, 2_000_000, "provider_reported", table)
        assert res_b.estimated_cost_usd == pytest.approx(4.0)


# ========================================================================
# Logical vs Attempt Telemetry, Streaming Usage Extraction & Error Logs
# ========================================================================


class TestTelemetryAccountingAndStreamingUsage:
    def test_logical_request_vs_multi_attempt_retry_and_fallback(self, p9_env, monkeypatch):
        store, _rec, gw_key, _tmp = p9_env

        failing_primary = MockProvider(latency=0.0, error_rate=1.0, seed=1)
        backup = MockProvider(latency=0.0, error_rate=0.0, seed=2)
        backup.name = "mock-backup"
        backup.model_id = "mock-backup-1"

        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(failing_primary)
        global_registry.register(backup)
        global_registry._router_engine._build_capabilities()
        monkeypatch.setattr("app.reliability.config.INITIAL_RETRY_DELAY_SECONDS", 0.002)

        client = TestClient(app)
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "retry test"}]},
            headers={**_gw_hdrs(gw_key), "X-Request-ID": "multi-attempt-1"},
        )
        assert resp.status_code == 200

        total, items = store.list_request_logs(include_attempts=True)
        assert total == 1
        req_log = items[0]
        assert req_log["request_id"] == "multi-attempt-1"
        assert req_log["retry_count"] == 2
        assert req_log["fallback_used"] is True
        assert req_log["selected_provider"] == "mock-backup"
        assert len(req_log["attempts"]) == 4  # 3 failed attempts on mock + 1 success on mock-backup
        assert [a["outcome"] for a in req_log["attempts"]] == ["error", "error", "error", "success"]

    def test_non_streaming_provider_reported_usage_and_cost(self, p9_env):
        store, _rec, gw_key, _tmp = p9_env

        async def handler(request: httpx.Request) -> httpx.Response:
            return Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "Hi from Gemini"}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 500, "totalTokenCount": 1500},
                },
            )

        gem = GeminiProvider(
            api_key="dummy-gem",
            default_model="gemini-1.5-flash",
            client=httpx.AsyncClient(transport=_MockAsyncTransport(handler)),
        )
        global_registry.register(gem)

        client = TestClient(app)
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-1.5-flash", "messages": [{"role": "user", "content": "hi"}]},
            headers={**_gw_hdrs(gw_key), "X-Request-ID": "gem-cost-1"},
        )
        assert resp.status_code == 200
        _, items = store.list_request_logs()
        row = items[0]
        assert row["usage_source"] == "provider_reported"
        assert row["prompt_tokens"] == 1000
        assert row["completion_tokens"] == 500
        assert row["total_tokens"] == 1500
        assert row["cost_source"] == "calculated"
        # 1000 * 0.075 / 1e6 + 500 * 0.30 / 1e6 = 0.000075 + 0.00015 = 0.000225
        assert row["estimated_cost_usd"] == pytest.approx(0.000225)

    def test_streaming_ttft_reported_usage_extraction_and_estimated_fallback(self, p9_env):
        store, _rec, gw_key, _tmp = p9_env

        async def or_handler(request: httpx.Request) -> httpx.Response:
            sse = (
                b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":" OpenRouter"},"finish_reason":"stop"}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":400,"completion_tokens":200,"total_tokens":600}}\n\n'
                b"data: [DONE]\n\n"
            )
            return Response(200, content=sse, headers={"content-type": "text/event-stream"})

        or_prov = OpenRouterProvider(
            api_key="dummy-or",
            client=httpx.AsyncClient(transport=_MockAsyncTransport(or_handler)),
        )
        global_registry.register(or_prov)

        client = TestClient(app)

        # 1. Standard client without stream_options: SSE hides trailer usage chunk, telemetry STILL extracts it
        s_or = client.post(
            "/v1/chat/completions",
            json={
                "model": "openrouter:anthropic/claude-3-haiku",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
            headers={**_gw_hdrs(gw_key), "X-Request-ID": "stream-or-reported"},
        )
        assert s_or.status_code == 200
        assert '"usage":' not in s_or.text  # Existing SSE contract preserved

        # 2. Mock streaming without usage metadata -> falls back to usage_source='estimated'
        s_mock = client.post(
            "/v1/chat/completions",
            json={"model": "mock-1", "messages": [{"role": "user", "content": "hello world"}], "stream": True},
            headers={**_gw_hdrs(gw_key), "X-Request-ID": "stream-mock-est"},
        )
        assert s_mock.status_code == 200

        _, logs = store.list_request_logs()
        by_id = {l["request_id"]: l for l in logs}

        or_log = by_id["stream-or-reported"]
        assert or_log["ttft_ms"] is not None and or_log["ttft_ms"] >= 0
        assert or_log["usage_source"] == "provider_reported"
        assert or_log["total_tokens"] == 600
        assert or_log["cost_source"] == "calculated"
        assert or_log["estimated_cost_usd"] == pytest.approx(0.00035)

        mock_log = by_id["stream-mock-est"]
        assert mock_log["ttft_ms"] is not None and mock_log["ttft_ms"] >= 0
        assert mock_log["usage_source"] == "estimated"
        assert mock_log["total_tokens"] > 0
        assert mock_log["cost_source"] == "mock_zero"

    def test_failed_timed_out_and_rate_limited_requests_logged_accurately(self, p9_env, monkeypatch):
        store, _rec, _gw_key, _tmp = p9_env
        _r2, limited_key = store.create_key(name="tight-rpm", requests_per_minute=1)

        failing = MockProvider(latency=0.0, error_rate=1.0, seed=1)
        global_registry._providers.clear()
        global_registry._model_to_provider.clear()
        global_registry.register(failing)
        global_registry._router_engine._build_capabilities()
        monkeypatch.setattr("app.reliability.config.INITIAL_RETRY_DELAY_SECONDS", 0.002)

        client = TestClient(app)

        # 1st call fails at provider (503) -> logged as provider_error with usage_source='unknown'
        r_fail = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "fail"}]},
            headers={**_gw_hdrs(limited_key), "X-Request-ID": "err-provider-1"},
        )
        assert r_fail.status_code == 503

        # 2nd call hits RPM limit (429) -> logged as rate_limited
        r_429 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "blocked"}]},
            headers={**_gw_hdrs(limited_key), "X-Request-ID": "err-429-1"},
        )
        assert r_429.status_code == 429

        _, logs = store.list_request_logs()
        by_id = {l["request_id"]: l for l in logs}
        assert by_id["err-provider-1"]["outcome"] == "provider_error"
        assert by_id["err-provider-1"]["usage_source"] == "unknown"
        assert by_id["err-provider-1"]["total_tokens"] is None
        assert by_id["err-429-1"]["outcome"] == "rate_limited"
        assert by_id["err-429-1"]["error_code"] == "rate_limit_exceeded"


# ========================================================================
# Prometheus /metrics, /health & Admin Analytics Endpoints
# ========================================================================


class TestMetricsAndAdminAnalytics:
    def test_metrics_exposition_and_health_circuit_breakers(self, p9_env, monkeypatch):
        _store, _rec, gw_key, _tmp = p9_env
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "metrics check"}]},
            headers=_gw_hdrs(gw_key),
        )
        assert resp.status_code == 200

        m_resp = client.get("/metrics")
        assert m_resp.status_code == 200
        assert "text/plain; version=0.0.4" in m_resp.headers["content-type"]
        text = m_resp.text
        assert "modelmesh_gateway_requests_total" in text
        assert "modelmesh_provider_attempts_total" in text
        assert "modelmesh_request_duration_seconds_bucket" in text
        assert "modelmesh_tokens_total" in text
        assert 'modelmesh_circuit_breaker_state{provider="mock",state="closed"} 1' in text

        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        h_data = h_resp.json()
        assert h_data["status"] == "ok"
        assert h_data["providers"]["mock"] is True
        assert h_data["circuit_breakers"]["mock"]["state"] == "closed"

        # When METRICS_PUBLIC=false, /metrics enforces admin auth
        monkeypatch.setattr(config, "METRICS_PUBLIC", False)
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers=_admin_hdrs()).status_code == 200

    def test_admin_usage_and_requests_endpoints_auth_aggregations_and_pagination(self, p9_env):
        _store, rec, gw_key, _tmp = p9_env
        client = TestClient(app)

        # Fail-closed / rejects unauthenticated and ordinary gateway keys
        for path in [
            "/admin/v1/usage/summary",
            f"/admin/v1/usage/keys/{rec.id}",
            "/admin/v1/requests",
        ]:
            assert client.get(path).status_code == 401
            assert client.get(path, headers=_gw_hdrs(gw_key)).status_code == 401

        # Generate 3 requests (2 non-streaming, 1 streaming)
        secret_prompt = "DO_NOT_EXPOSE_PROMPT_TEXT"
        for i in range(2):
            assert (
                client.post(
                    "/v1/chat/completions",
                    json={"model": "auto", "messages": [{"role": "user", "content": f"{secret_prompt} {i}"}]},
                    headers=_gw_hdrs(gw_key),
                ).status_code
                == 200
            )
        assert (
            client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": secret_prompt}], "stream": True},
                headers=_gw_hdrs(gw_key),
            ).status_code
            == 200
        )

        # Summary endpoint
        sum_resp = client.get("/admin/v1/usage/summary", headers=_admin_hdrs())
        assert sum_resp.status_code == 200
        s_data = sum_resp.json()
        assert s_data["total_requests"] == 3
        assert s_data["success_count"] == 3
        assert "mock" in s_data["by_provider"]
        assert "mock-1" in s_data["by_model"]
        assert rec.id in s_data["by_key"]

        # Per-key endpoint
        key_resp = client.get(f"/admin/v1/usage/keys/{rec.id}", headers=_admin_hdrs())
        assert key_resp.status_code == 200
        k_data = key_resp.json()
        assert k_data["key_id"] == rec.id
        assert k_data["usage_summary"]["total_requests"] == 3
        assert k_data["quotas"]["requests_per_minute"]["used"] == 3
        assert k_data["quotas"]["requests_per_minute"]["remaining"] == 97

        # Pagination + attempt inclusion + no prompts/secrets leaked
        req_resp = client.get(
            "/admin/v1/requests?limit=2&offset=0&include_attempts=true",
            headers=_admin_hdrs(),
        )
        assert req_resp.status_code == 200
        assert secret_prompt not in req_resp.text
        assert gw_key not in req_resp.text
        r_data = req_resp.json()
        assert r_data["total"] == 3
        assert len(r_data["data"]) == 2
        assert len(r_data["data"][0]["attempts"]) == 1

        # Validation: bad date range and missing key_id
        bad_range = client.get(
            "/admin/v1/usage/summary?start=2026-12-22T00:00:00Z&end=2026-12-20T00:00:00Z",
            headers=_admin_hdrs(),
        )
        assert bad_range.status_code == 422
        assert client.get("/admin/v1/usage/keys/key_missing999", headers=_admin_hdrs()).status_code == 404


# ========================================================================
# Offline Benchmark Runner
# ========================================================================


class TestBenchmarkRunner:
    async def test_offline_benchmark_runner_produces_structured_metrics(self, tmp_path):
        report = await run_offline_benchmark(
            num_requests=4,
            concurrency=2,
            mock_latency=0.0,
            with_fallback=True,
        )
        assert report["mode"] == "offline"
        names = {s["scenario"] for s in report["scenarios"]}
        assert names == {"non_streaming_mock", "streaming_mock", "retry_and_fallback"}
        for s in report["scenarios"]:
            assert s["success_rate"] == 1.0
            assert s["avg_latency_ms"] >= 0
            assert s["tokens_per_sec"] > 0

        stream_sc = next(s for s in report["scenarios"] if s["scenario"] == "streaming_mock")
        assert stream_sc["avg_ttft_ms"] is not None

        fb_sc = next(s for s in report["scenarios"] if s["scenario"] == "retry_and_fallback")
        assert fb_sc["fallback_count"] == 4
        assert fb_sc["retry_count"] == 8

    def test_offline_benchmark_cli_saves_json_report(self, tmp_path):
        out_file = tmp_path / "bench_out.json"
        exit_code = benchmark_main(
            ["--requests", "2", "--concurrency", "2", "--latency", "0.0", "--output", str(out_file)]
        )
        assert exit_code == 0
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert saved["mode"] == "offline"
        assert len(saved["scenarios"]) == 2
