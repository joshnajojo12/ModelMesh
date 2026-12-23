"""Tests for P12: production config validation, /ready probe, limits, concurrency guard, security headers, migrations/backup, and load verification."""

import asyncio
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

import app.auth as auth_module
import app.config as config
import app.reliability.config as reliability_cfg
import app.storage.sqlite as sqlite_storage
from app.cache.exact import exact_cache
from app.config import _hash_key
from app.main import _concurrency_guard, app
from app.providers.base import Provider
from app.providers.gemini import GeminiProvider
from app.providers.registry import registry as global_registry
from app.reliability.circuit_breaker import circuit_breaker_registry
from app.routing.models import ModelCapability
from app.schemas import ChatCompletionMessage, ChatCompletionResponse, ChatRequest, Choice, Usage
from app.storage.sqlite import SQLiteAPIKeyStore
from app.telemetry.metrics import metrics_registry
from benchmarks.load_verify import run_load_verification

STRONG_ADMIN_SECRET = "mm-p12-production-admin-secret-2026"


class _BlockingProvider(Provider):
    """Deterministic async provider controlled via asyncio.Event to test concurrency saturation."""

    name = "mock"
    model_id = "mock-1"

    def __init__(self, release_event: asyncio.Event):
        self.release_event = release_event
        self.started_count = 0
        self.both_entered = asyncio.Event()

    def is_configured(self) -> bool:
        return True

    def get_capabilities(self):
        return [
            ModelCapability(
                model_id=self.model_id,
                provider=self.name,
                context_window=8192,
                supports_streaming=True,
                supported_parameters=["temperature", "top_p", "max_tokens"],
                task_suitability={"general_chat": 1.0},
                is_available=True,
                source="configured",
            )
        ]

    async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
        self.started_count += 1
        if self.started_count >= 2:
            self.both_entered.set()
        await self.release_event.wait()
        return ChatCompletionResponse(
            id="chatcmpl-blocking",
            created=123456,
            model=request.model,
            choices=[
                Choice(
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content="released"),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
        )

    async def stream(self, request: ChatRequest):
        if False:
            yield  # pragma: no cover

    async def health(self) -> bool:
        return True


@pytest.fixture
async def p12_env(tmp_path, monkeypatch):
    """Isolated SQLite DB and clean global registry/cache/breaker state."""
    db_file = tmp_path / "p12_test.db"
    store = SQLiteAPIKeyStore(db_path=str(db_file))
    store.initialize()

    orig_providers = dict(global_registry._providers)
    orig_model_map = dict(global_registry._model_to_provider)

    monkeypatch.setattr(sqlite_storage, "api_key_store", store)
    monkeypatch.setattr(config, "ADMIN_API_KEY", STRONG_ADMIN_SECRET)
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(STRONG_ADMIN_SECRET))
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", _hash_key(STRONG_ADMIN_SECRET))
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    monkeypatch.setattr(config, "APP_ENV", "development")
    monkeypatch.setattr(config, "DEV_MODE", False)
    monkeypatch.setattr(config, "REQUIRE_AUTH", True)
    monkeypatch.setattr(config, "MAX_REQUEST_BODY_BYTES", 1_048_576)
    monkeypatch.setattr(config, "MAX_CONCURRENT_REQUESTS", 100)
    monkeypatch.setattr(config, "CACHE_ENABLED", False)

    exact_cache.reset()
    metrics_registry.reset()
    await circuit_breaker_registry.reset_all()

    key_rec, raw_gw_key = store.create_key(
        name="p12-key",
        requests_per_minute=200,
        tokens_per_minute=200000,
        daily_token_limit=2000000,
        monthly_token_limit=20000000,
    )

    try:
        yield store, key_rec, raw_gw_key, tmp_path
    finally:
        global_registry._providers = orig_providers
        global_registry._model_to_provider = orig_model_map
        global_registry._router_engine._build_capabilities()
        exact_cache.reset()
        metrics_registry.reset()
        await circuit_breaker_registry.reset_all()


def test_production_config_validation_fails_fast_and_passes_when_hardened(p12_env, monkeypatch):
    """APP_ENV=production fails fast on insecure dev defaults and passes when hardened."""
    monkeypatch.setattr(config, "APP_ENV", "production")
    monkeypatch.setattr(config, "DEV_MODE", False)
    monkeypatch.setattr(config, "REQUIRE_AUTH", True)
    monkeypatch.setattr(config, "ADMIN_API_KEY", STRONG_ADMIN_SECRET)
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(STRONG_ADMIN_SECRET))
    monkeypatch.setattr(reliability_cfg, "ALLOW_MOCK_FALLBACK", False)
    monkeypatch.setattr(config, "ROUTING_ALLOW_MOCK", False)
    monkeypatch.setattr(config, "PRODUCTION_ALLOW_MOCK", False)
    monkeypatch.setattr(config, "ALLOWED_ORIGINS", ["https://console.example.com"])
    monkeypatch.setattr(config, "ALLOW_INSECURE_CORS_WILDCARD", False)

    # Hardened configuration validates cleanly
    config.validate_production_config()

    # Reject DEV_MODE=true
    monkeypatch.setattr(config, "DEV_MODE", True)
    with pytest.raises(ValueError, match="DEV_MODE"):
        config.validate_production_config()
    monkeypatch.setattr(config, "DEV_MODE", False)

    # Reject REQUIRE_AUTH=false
    monkeypatch.setattr(config, "REQUIRE_AUTH", False)
    with pytest.raises(ValueError, match="REQUIRE_AUTH"):
        config.validate_production_config()
    monkeypatch.setattr(config, "REQUIRE_AUTH", True)

    # Reject missing or weak ADMIN_API_KEY
    monkeypatch.setattr(config, "ADMIN_API_KEY", "change-me")
    with pytest.raises(ValueError, match="too weak"):
        config.validate_production_config()
    monkeypatch.setattr(config, "ADMIN_API_KEY", "")
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", None)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", None)
    with pytest.raises(ValueError, match="ADMIN_API_KEY"):
        config.validate_production_config()
    monkeypatch.setattr(config, "ADMIN_API_KEY", STRONG_ADMIN_SECRET)
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(STRONG_ADMIN_SECRET))
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", _hash_key(STRONG_ADMIN_SECRET))

    # Reject ALLOW_MOCK_FALLBACK=true
    monkeypatch.setattr(reliability_cfg, "ALLOW_MOCK_FALLBACK", True)
    with pytest.raises(ValueError, match="ALLOW_MOCK_FALLBACK"):
        config.validate_production_config()
    monkeypatch.setattr(reliability_cfg, "ALLOW_MOCK_FALLBACK", False)

    # Reject ROUTING_ALLOW_MOCK=true without PRODUCTION_ALLOW_MOCK
    monkeypatch.setattr(config, "ROUTING_ALLOW_MOCK", True)
    with pytest.raises(ValueError, match="ROUTING_ALLOW_MOCK"):
        config.validate_production_config()
    monkeypatch.setattr(config, "PRODUCTION_ALLOW_MOCK", True)
    config.validate_production_config()
    monkeypatch.setattr(config, "PRODUCTION_ALLOW_MOCK", False)
    monkeypatch.setattr(config, "ROUTING_ALLOW_MOCK", False)

    # Reject wildcard CORS without override
    monkeypatch.setattr(config, "ALLOWED_ORIGINS", ["*"])
    with pytest.raises(ValueError, match="ALLOWED_ORIGINS"):
        config.validate_production_config()
    monkeypatch.setattr(config, "ALLOWED_ORIGINS", ["https://console.example.com"])

    # In hardened production, /dev/api-key returns 404
    with TestClient(app) as client:
        assert client.get("/dev/api-key").status_code == 404


def test_readiness_probe_healthy_and_degraded(p12_env, monkeypatch):
    """GET /ready is public and checks SQLite health and provider readiness."""
    store, _rec, _raw, _tmp = p12_env

    with TestClient(app) as client:
        r_ok = client.get("/ready")
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["status"] == "ready"
        assert body["checks"]["database"] == "ok"
        assert body["checks"]["providers"] == "ok"
        assert body["schema_version"] >= 4

        # Simulated DB failure -> 503
        monkeypatch.setattr(store, "check_health", lambda: False)
        r_db_fail = client.get("/ready")
        assert r_db_fail.status_code == 503
        assert r_db_fail.json()["checks"]["database"] == "error"
        monkeypatch.undo()

        # Re-bind patched attributes lost by full monkeypatch.undo if any, or use dedicated test
        monkeypatch.setattr(sqlite_storage, "api_key_store", store)
        monkeypatch.setattr(config, "APP_ENV", "production")
        monkeypatch.setattr(config, "DEV_MODE", False)
        monkeypatch.setattr(config, "REQUIRE_AUTH", True)
        monkeypatch.setattr(config, "ADMIN_API_KEY", STRONG_ADMIN_SECRET)
        monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(STRONG_ADMIN_SECRET))
        monkeypatch.setattr(config, "ROUTING_ALLOW_MOCK", False)
        monkeypatch.setattr(config, "PRODUCTION_ALLOW_MOCK", False)

        # In production with only MockProvider and no real provider -> 503 not_ready
        r_no_real = client.get("/ready")
        assert r_no_real.status_code == 503
        assert r_no_real.json()["checks"]["providers"] == "none_configured"

        # Register a configured GeminiProvider (no live call) -> 200 ready
        global_registry.register(GeminiProvider(api_key="dummy-readiness-key"))
        r_prod_ok = client.get("/ready")
        assert r_prod_ok.status_code == 200
        assert r_prod_ok.json()["status"] == "ready"


def test_request_body_size_limit_and_security_headers(p12_env, monkeypatch):
    """Oversized requests return normalized 413 and security headers appear on responses."""
    _store, _rec, raw_gw_key, _tmp = p12_env
    monkeypatch.setattr(config, "MAX_REQUEST_BODY_BYTES", 1024)

    with TestClient(app) as client:
        # Security headers on public and authenticated responses
        rh = client.get("/health")
        assert rh.status_code == 200
        assert rh.headers.get("X-Content-Type-Options") == "nosniff"
        assert rh.headers.get("X-Frame-Options") == "DENY"
        assert rh.headers.get("Referrer-Policy") == "no-referrer"
        assert rh.headers.get("X-Request-ID")

        r_ok = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_gw_key}"},
            json={"model": "mock-1", "messages": [{"role": "user", "content": "ok"}]},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers.get("Cache-Control") == "no-store"
        assert r_ok.headers.get("X-Content-Type-Options") == "nosniff"

        # Oversized payload -> 413
        oversized = "x" * 2048
        r_big = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {raw_gw_key}"},
            json={"model": "mock-1", "messages": [{"role": "user", "content": oversized}]},
        )
        assert r_big.status_code == 413
        err = r_big.json()["error"]
        assert err["code"] == "request_too_large"
        assert r_big.headers.get("X-Content-Type-Options") == "nosniff"


async def test_concurrency_backpressure_guard_and_slot_release(p12_env, monkeypatch):
    """Exceeding MAX_CONCURRENT_REQUESTS returns 503 Retry-After and releases slots afterward."""
    _store, _rec, raw_gw_key, _tmp = p12_env
    monkeypatch.setattr(config, "MAX_CONCURRENT_REQUESTS", 2)

    release_ev = asyncio.Event()
    blocking = _BlockingProvider(release_ev)
    global_registry._providers = {"mock": blocking}
    global_registry._model_to_provider = {"mock": "mock", "mock-1": "mock"}
    global_registry._router_engine._build_capabilities()

    hdrs = {"Authorization": f"Bearer {raw_gw_key}"}
    payload = {"model": "mock-1", "messages": [{"role": "user", "content": "hold"}]}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://p12conc") as client:
        t1 = asyncio.create_task(client.post("/v1/chat/completions", headers=hdrs, json=payload))
        t2 = asyncio.create_task(client.post("/v1/chat/completions", headers=hdrs, json=payload))
        await asyncio.wait_for(blocking.both_entered.wait(), timeout=2.0)

        # 3rd simultaneous request hits MAX_CONCURRENT_REQUESTS=2 -> immediate 503
        r3 = await client.post("/v1/chat/completions", headers=hdrs, json=payload)
        assert r3.status_code == 503
        assert r3.headers.get("Retry-After") == "1"
        assert r3.json()["error"]["code"] == "server_overloaded"

        # Health & readiness stay responsive while chat slots are saturated
        r_ready = await client.get("/ready")
        assert r_ready.status_code == 200

        # Release the 2 in-flight requests
        release_ev.set()
        res1, res2 = await asyncio.gather(t1, t2)
        assert res1.status_code == 200
        assert res2.status_code == 200
        assert _concurrency_guard.in_flight() == 0

        # Subsequent request succeeds cleanly
        r4 = await client.post("/v1/chat/completions", headers=hdrs, json=payload)
        assert r4.status_code == 200
        assert _concurrency_guard.in_flight() == 0


def test_sqlite_migrations_upgrade_and_online_backup(tmp_path):
    """Schema migrations upgrade legacy DBs idempotently and backup_to() creates a valid WAL-safe copy."""
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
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
    conn.commit()
    conn.close()

    store = SQLiteAPIKeyStore(db_path=str(legacy_db))
    store.initialize()
    # Second initialize() call is strictly idempotent
    store.initialize()

    assert store.get_schema_version() == 4
    migrations = store.get_applied_migrations()
    assert [m["version"] for m in migrations] == [1, 2, 3, 4]
    assert store.check_health() is True

    created_rec, _raw = store.create_key(name="backup-check-key")

    backup_file = tmp_path / "backup" / "modelmesh_backup.db"
    backup_info = store.backup_to(str(backup_file))
    assert backup_info["integrity"] == "ok"
    assert backup_info["schema_version"] == 4
    assert backup_file.is_file()

    # Open backup copy independently and verify data & schema survived
    restored_store = SQLiteAPIKeyStore(db_path=str(backup_file))
    restored_store.initialize()
    fetched = restored_store.get_key(created_rec.id)
    assert fetched is not None
    assert fetched.name == "backup-check-key"


async def test_offline_load_and_concurrency_verification():
    """Run offline concurrency, quota atomicity, streaming cleanup, cache, and memory verification."""
    report = await run_load_verification()
    assert report["quota_atomicity"]["admitted_200"] == 15
    assert report["quota_atomicity"]["rejected_429"] == 15
    assert report["quota_atomicity"]["provider_calls"] == 15
    assert report["mixed_streaming_and_cleanup"]["streams_closed"] == 15
    assert report["mixed_streaming_and_cleanup"]["leaked_concurrency_slots"] == 0
    assert report["cache_throughput"]["hits"] == 25
    assert report["cache_throughput"]["provider_calls"] == 1
    assert report["circuit_breaker_storm"]["final_short_circuit_status"] == 503
