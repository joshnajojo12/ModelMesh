"""Tests for P11: self-hosted Developer Dashboard SPA, admin control-plane APIs, and Playground."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.auth as auth_module
import app.config as config
import app.storage.sqlite as sqlite_storage
from app.cache.exact import exact_cache
from app.config import _hash_key
from app.main import app
from app.providers.gemini import GeminiProvider
from app.providers.registry import registry as global_registry
from app.reliability.circuit_breaker import circuit_breaker_registry
from app.routing.profiler import telemetry_profiler
from app.storage.sqlite import SQLiteAPIKeyStore
from app.telemetry.metrics import metrics_registry

ADMIN_SECRET = "mm-p11-admin-secret-9876"


@pytest.fixture
async def p11_env(tmp_path, monkeypatch):
    """Isolated SQLite store, admin secret, gateway key, and clean global state."""
    db_file = tmp_path / "p11_test.db"
    store = SQLiteAPIKeyStore(db_path=str(db_file))
    store.initialize()

    orig_providers = dict(global_registry._providers)
    orig_model_map = dict(global_registry._model_to_provider)

    monkeypatch.setattr(sqlite_storage, "api_key_store", store)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", _hash_key(ADMIN_SECRET))
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    monkeypatch.setattr(config, "DASHBOARD_ENABLED", True)
    monkeypatch.setattr(config, "CACHE_ENABLED", True)
    monkeypatch.setattr(config, "CACHE_TTL_SECONDS", 60.0)
    monkeypatch.setattr(config, "CACHE_MAX_ENTRIES", 32)
    monkeypatch.setattr(config, "CACHE_ALLOW_NON_ZERO_TEMP", False)

    exact_cache.reset()
    exact_cache.set_clock(None)
    telemetry_profiler.invalidate()
    metrics_registry.reset()
    await circuit_breaker_registry.reset_all()

    key_rec, raw_gw_key = store.create_key(
        name="p11-gateway-key",
        requests_per_minute=100,
        tokens_per_minute=100000,
        daily_token_limit=500000,
        monthly_token_limit=5000000,
    )

    try:
        yield store, key_rec, raw_gw_key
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


def _gw_hdrs(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def test_dashboard_static_serving_and_toggle(p11_env, monkeypatch):
    """Dashboard HTML & assets load without auth, contain no secrets/CDNs, and honor DASHBOARD_ENABLED."""
    with TestClient(app) as client:
        resp = client.get("/dashboard")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        html = resp.text
        assert "ModelMesh" in html
        assert ADMIN_SECRET not in html

        # Ensure zero external CDN links in index.html
        assert "https://" not in html and "http://" not in html

        # Load referenced JS/CSS bundle files cleanly without auth
        asset_paths = re.findall(r'(?:src|href)="(/dashboard/assets/[^"]+)"', html)
        assert asset_paths, "Expected built Vite assets referenced in dashboard index.html"
        for asset_path in asset_paths:
            aresp = client.get(asset_path)
            assert aresp.status_code == 200
            assert ADMIN_SECRET not in aresp.text

        # Directory traversal (URL-encoded .. reaching handler) and missing asset protection
        assert client.get("/dashboard/%2e%2e/%2e%2e/app/config.py").status_code == 404
        assert client.get("/dashboard/assets/nonexistent-bundle.js").status_code == 404

        # Toggle DASHBOARD_ENABLED=False returns 404
        monkeypatch.setattr(config, "DASHBOARD_ENABLED", False)
        assert client.get("/dashboard").status_code == 404
        assert client.get("/dashboard/").status_code == 404


def test_static_bundle_contains_no_external_cdns_or_secrets():
    """Verify the built static dashboard assets on disk have no embedded secrets or CDN scripts."""
    static_dir = Path(__file__).resolve().parent.parent / "app" / "static" / "dashboard"
    index_html = static_dir / "index.html"
    assert index_html.is_file()
    for file_path in static_dir.rglob("*"):
        if not file_path.is_file():
            continue
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        assert "ADMIN_API_KEY_SECRET" not in text
        assert "AIzaSy" not in text
        assert "sk-or-v1-" not in text
        assert "<script src=\"http" not in text.lower()


def test_admin_endpoints_fail_closed_and_isolate_gateway_keys(p11_env, monkeypatch):
    """All new P11 /admin/v1/* endpoints reject missing auth, unconfigured admin, and gateway keys."""
    _store, _key_rec, raw_gw_key = p11_env
    endpoints = [
        ("GET", "/admin/v1/overview"),
        ("GET", "/admin/v1/providers"),
        ("GET", "/admin/v1/routing/config"),
        ("POST", "/admin/v1/playground/chat"),
    ]
    sample_body = {"model": "mock-gpt-4", "messages": [{"role": "user", "content": "hi"}]}

    with TestClient(app) as client:
        for method, path in endpoints:
            r_unauth = client.request(method, path, json=sample_body if method == "POST" else None)
            assert r_unauth.status_code == 401

            r_gw = client.request(
                method,
                path,
                headers=_gw_hdrs(raw_gw_key),
                json=sample_body if method == "POST" else None,
            )
            assert r_gw.status_code == 401

        monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", None)
        monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", None)
        monkeypatch.setattr(config, "ADMIN_API_KEY", "")
        for method, path in endpoints:
            r_unconf = client.request(
                method,
                path,
                headers=_admin_hdrs(),
                json=sample_body if method == "POST" else None,
            )
            assert r_unconf.status_code == 503


def test_admin_overview_kpis_and_timeseries(p11_env):
    """GET /admin/v1/overview aggregates real gateway + cache telemetry and time-series buckets."""
    _store, _key_rec, raw_gw_key = p11_env

    with TestClient(app) as client:
        # 1st gateway call -> cache miss
        r1 = client.post(
            "/v1/chat/completions",
            headers=_gw_hdrs(raw_gw_key),
            json={
                "model": "mock-1",
                "messages": [{"role": "user", "content": "Overview test prompt"}],
                "temperature": 0.0,
            },
        )
        assert r1.status_code == 200
        assert r1.headers.get("X-ModelMesh-Cache") == "MISS"

        # 2nd identical gateway call -> cache hit
        r2 = client.post(
            "/v1/chat/completions",
            headers=_gw_hdrs(raw_gw_key),
            json={
                "model": "mock-1",
                "messages": [{"role": "user", "content": "Overview test prompt"}],
                "temperature": 0.0,
            },
        )
        assert r2.status_code == 200
        assert r2.headers.get("X-ModelMesh-Cache") == "HIT"

        ov_resp = client.get("/admin/v1/overview?hours=24", headers=_admin_hdrs())
        assert ov_resp.status_code == 200
        ov = ov_resp.json()

        kpis = ov["kpis"]
        assert kpis["total_requests"] == 2
        assert kpis["success_count"] == 2
        assert kpis["failure_count"] == 0
        assert kpis["success_rate"] == 1.0
        assert kpis["cache_hits"] == 1
        assert kpis["cache_misses"] == 1
        assert kpis["cache_hit_rate"] == 0.5
        assert kpis["active_keys_count"] == 1
        assert kpis["total_keys_count"] == 1
        assert ov["window"]["bucket_minutes"] == 60
        assert len(ov["timeseries"]) >= 1
        assert sum(b["requests"] for b in ov["timeseries"]) == 2
        assert sum(b["cache_hits"] for b in ov["timeseries"]) == 1
        assert len(ov["recent_requests"]) == 2
        assert ov["providers"]["total"] >= 1
        assert ov["cache"]["enabled"] is True


def test_admin_providers_and_routing_config_no_secret_leak(p11_env):
    """GET /admin/v1/providers returns capabilities, pricing, and breakers without leaking provider API keys."""
    dummy_gemini_secret = "dummy-gemini-secret-do-not-leak-xyz"
    global_registry.register(GeminiProvider(api_key=dummy_gemini_secret))

    with TestClient(app) as client:
        p_resp = client.get("/admin/v1/providers", headers=_admin_hdrs())
        assert p_resp.status_code == 200
        assert dummy_gemini_secret not in p_resp.text

        payload = p_resp.json()
        prov_map = {p["name"]: p for p in payload["providers"]}
        assert "mock" in prov_map
        assert "gemini" in prov_map
        assert prov_map["gemini"]["configured"] is True
        assert prov_map["gemini"]["circuit_breaker"]["state"].lower() == "closed"

        models = payload["models"]
        assert any(m["provider"] == "mock" and m["model"] == "mock-1" for m in models)
        gemini_models = [m for m in models if m["provider"] == "gemini"]
        assert gemini_models
        assert "pricing" in gemini_models[0]

        rc_resp = client.get("/admin/v1/routing/config", headers=_admin_hdrs())
        assert rc_resp.status_code == 200
        rc = rc_resp.json()
        assert "routing" in rc and "strategy" in rc["routing"]
        assert "reliability" in rc and "max_retry_attempts" in rc["reliability"]
        assert "cache" in rc and rc["cache"]["enabled"] is True


def test_playground_chat_non_streaming_cache_isolation_and_bypass(p11_env):
    """Playground non-streaming runs through RouterEngine + Cache + Executor with isolated cache scope."""
    store, key_rec, raw_gw_key = p11_env

    with TestClient(app) as client:
        req_body = {
            "model": "auto:balanced",
            "messages": [{"role": "user", "content": "Hello playground cache"}],
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 64,
        }

        # 1st playground call -> MISS
        r1 = client.post("/admin/v1/playground/chat", headers=_admin_hdrs(), json=req_body)
        assert r1.status_code == 200
        assert r1.headers.get("X-ModelMesh-Cache") == "MISS"
        d1 = r1.json()
        assert d1["response"]["choices"][0]["message"]["content"]
        tel1 = d1["telemetry"]
        assert tel1["request_id"] == r1.headers.get("X-Request-ID")
        assert tel1["cache_status"] == "miss"
        assert tel1["provider"] == "mock"
        assert tel1["routing_decision"] is not None
        assert tel1["usage"]["total_tokens"] > 0
        assert tel1["estimated_cost_usd"] == 0.0
        assert len(tel1["attempts"]) == 1

        # Gateway key making same exact request must NOT hit admin_playground cache (strict isolation)
        r_gw = client.post(
            "/v1/chat/completions",
            headers=_gw_hdrs(raw_gw_key),
            json={
                "model": "auto:balanced",
                "messages": [{"role": "user", "content": "Hello playground cache"}],
                "temperature": 0.0,
                "max_tokens": 64,
            },
        )
        assert r_gw.status_code == 200
        assert r_gw.headers.get("X-ModelMesh-Cache") == "MISS"

        # 2nd identical playground call -> HIT
        r2 = client.post("/admin/v1/playground/chat", headers=_admin_hdrs(), json=req_body)
        assert r2.status_code == 200
        assert r2.headers.get("X-ModelMesh-Cache") == "HIT"
        d2 = r2.json()
        assert d2["telemetry"]["cache_status"] == "hit"
        assert d2["telemetry"]["attempts"] == []

        # bypass_cache=True -> BYPASS
        r3 = client.post(
            "/admin/v1/playground/chat",
            headers=_admin_hdrs(),
            json={**req_body, "bypass_cache": True},
        )
        assert r3.status_code == 200
        assert r3.headers.get("X-ModelMesh-Cache") == "BYPASS"
        assert r3.json()["telemetry"]["cache_status"] == "bypass"
        assert len(r3.json()["telemetry"]["attempts"]) == 1

        # Optional key_id validation and revoked rejection
        r_bad_key = client.post(
            "/admin/v1/playground/chat",
            headers=_admin_hdrs(),
            json={**req_body, "key_id": "missing_key_999"},
        )
        assert r_bad_key.status_code == 404

        store.revoke_key(key_rec.id)
        r_revoked = client.post(
            "/admin/v1/playground/chat",
            headers=_admin_hdrs(),
            json={**req_body, "key_id": key_rec.id},
        )
        assert r_revoked.status_code == 401


def test_playground_chat_streaming_emits_chunks_telemetry_and_done(p11_env):
    """Playground streaming SSE emits standard delta chunks, telemetry event, and [DONE]."""
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/admin/v1/playground/chat",
            headers=_admin_hdrs(),
            json={
                "model": "mock-1",
                "messages": [{"role": "user", "content": "Stream playground test"}],
                "stream": True,
                "temperature": 0.2,
                "max_tokens": 64,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            assert resp.headers.get("X-ModelMesh-Provider") == "mock"
            assert resp.headers.get("X-ModelMesh-Model") == "mock-1"
            raw_body = "".join(resp.iter_text())

        assert "data: [DONE]" in raw_body
        blocks = [b for b in raw_body.strip().split("\n\n") if b.strip()]
        chunk_texts: list[str] = []
        telemetry_events: list[dict] = []

        for block in blocks:
            lines = block.splitlines()
            evt = "message"
            data_str = ""
            for line in lines:
                if line.startswith("event:"):
                    evt = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_str = line.split(":", 1)[1].strip()
            if not data_str or data_str == "[DONE]":
                continue
            payload = json.loads(data_str)
            if evt == "telemetry":
                telemetry_events.append(payload)
            elif "choices" in payload:
                for ch in payload["choices"]:
                    piece = ch.get("delta", {}).get("content")
                    if piece:
                        chunk_texts.append(piece)

        assert "".join(chunk_texts).strip()
        assert len(telemetry_events) == 1
        tel = telemetry_events[0]
        assert tel["provider"] == "mock"
        assert tel["model"] == "mock-1"
        assert tel["latency_ms"] >= 0
        assert tel["ttft_ms"] is not None
        assert tel["routing_decision"] is not None
        assert tel["usage"]["total_tokens"] > 0
        assert tel["cost_source"] == "mock_zero"
