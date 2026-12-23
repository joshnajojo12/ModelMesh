"""Tests for P8: SQLite API-key management, separate admin auth, and atomic traffic control."""

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import AsyncGenerator

import httpx
import pytest
from fastapi.testclient import TestClient

import app.auth as auth_module
import app.storage.sqlite as sqlite_storage
from app.config import _hash_key
from app.errors import ProviderError
from app.main import app, lifespan
from app.providers.base import Provider
from app.providers.mock import MockProvider
from app.providers.registry import registry as global_registry
from app.reliability.circuit_breaker import circuit_breaker_registry
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionResponse,
    ChatRequest,
    Choice,
    ChunkChoice,
    DeltaMessage,
    Usage,
)
from app.storage.sqlite import SQLiteAPIKeyStore

ADMIN_SECRET = "mm-admin-test-secret-xyz-9876"


class _FakeClock:
    """Deterministic injectable UTC clock for quota window and expiration tests."""

    def __init__(self, initial: datetime):
        self.current = initial

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


@pytest.fixture
def temp_store(tmp_path, monkeypatch):
    """Isolated temporary SQLite store with injectable UTC clock."""
    db_file = tmp_path / "modelmesh_test.db"
    clock = _FakeClock(datetime(2026, 12, 21, 12, 0, 10, tzinfo=timezone.utc))
    store = SQLiteAPIKeyStore(db_path=str(db_file), clock=clock)
    store.initialize()
    monkeypatch.setattr(sqlite_storage, "api_key_store", store)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", _hash_key(ADMIN_SECRET))
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    return store, clock, db_file


def _admin_headers(secret: str = ADMIN_SECRET) -> dict[str, str]:
    return {"Authorization": f"Bearer {secret}"}


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


# ========================================================================
# Administrative Auth & Key Lifecycle Tests
# ========================================================================


class TestAdminAuthAndLifecycle:
    def test_admin_endpoints_fail_closed_when_unconfigured(self, tmp_path, monkeypatch):
        store = SQLiteAPIKeyStore(db_path=str(tmp_path / "unconf.db"))
        store.initialize()
        monkeypatch.setattr(sqlite_storage, "api_key_store", store)
        monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", None)
        monkeypatch.setattr("app.config.ADMIN_API_KEY_HASH", None)
        monkeypatch.setattr("app.config.ADMIN_API_KEY", "")

        client = TestClient(app)
        resp = client.get("/admin/v1/api-keys", headers=_admin_headers("anything"))
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "admin_auth_not_configured"

        # Even with REQUIRE_AUTH=False, admin endpoints remain fail-closed
        monkeypatch.setattr(auth_module, "REQUIRE_AUTH", False)
        resp_post = client.post("/admin/v1/api-keys", json={"name": "test"})
        assert resp_post.status_code == 503

    def test_admin_auth_rejects_missing_malformed_invalid_and_gateway_keys(self, temp_store):
        store, _clock, _db = temp_store
        _rec, gw_raw_key = store.create_key(name="gateway-user")
        client = TestClient(app)

        # Missing header
        assert client.get("/admin/v1/api-keys").status_code == 401
        # Malformed header
        assert client.get("/admin/v1/api-keys", headers={"Authorization": "Basic abc"}).status_code == 401
        # Invalid admin token
        assert client.get("/admin/v1/api-keys", headers=_admin_headers("wrong-admin")).status_code == 401
        # Ordinary persistent gateway key cannot access admin endpoints
        assert client.get("/admin/v1/api-keys", headers=_bearer(gw_raw_key)).status_code == 401
        assert client.post("/admin/v1/api-keys", json={"name": "escalate"}, headers=_bearer(gw_raw_key)).status_code == 401

    def test_admin_credential_cannot_bypass_gateway_auth(self, temp_store):
        client = TestClient(app)
        for path, method in [("/v1/models", "GET"), ("/v1/chat/completions", "POST")]:
            if method == "GET":
                resp = client.get(path, headers=_admin_headers())
            else:
                resp = client.post(
                    path,
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
                    headers=_admin_headers(),
                )
            assert resp.status_code == 401
            assert resp.json()["error"]["type"] == "authentication_error"

    def test_create_list_get_no_raw_key_or_hash_stored_or_exposed(self, temp_store):
        _store, _clock, db_file = temp_store
        client = TestClient(app)

        create_resp = client.post(
            "/admin/v1/api-keys",
            json={
                "name": "service-alpha",
                "requests_per_minute": 10,
                "tokens_per_minute": 2000,
                "daily_token_limit": 10000,
                "monthly_token_limit": 50000,
                "metadata": {"env": "staging", "team": "core"},
            },
            headers=_admin_headers(),
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        raw_key = created["api_key"]
        key_id = created["id"]
        assert raw_key.startswith("mm-")
        assert created["key_prefix"] == raw_key[:11]
        assert created["is_active"] is True
        assert created["metadata"] == {"env": "staging", "team": "core"}
        assert "key_hash" not in created

        # Raw key must NOT appear in SQLite database; only SHA-256 hash stored
        conn = sqlite3.connect(str(db_file))
        rows = conn.execute("SELECT key_hash, key_prefix FROM api_keys WHERE id = ?", (key_id,)).fetchall()
        conn.close()
        assert len(rows) == 1
        stored_hash, stored_prefix = rows[0]
        assert stored_hash == _hash_key(raw_key)
        assert raw_key not in stored_hash
        assert raw_key not in stored_prefix

        # List and GET never return raw key or hash
        list_resp = client.get("/admin/v1/api-keys", headers=_admin_headers())
        assert list_resp.status_code == 200
        assert raw_key not in list_resp.text
        assert stored_hash not in list_resp.text
        item = list_resp.json()["data"][0]
        assert "api_key" not in item
        assert "key_hash" not in item

        get_resp = client.get(f"/admin/v1/api-keys/{key_id}", headers=_admin_headers())
        assert get_resp.status_code == 200
        assert raw_key not in get_resp.text
        assert stored_hash not in get_resp.text

    def test_update_revoke_rotate_and_persistence_across_restart(self, temp_store):
        store, clock, db_file = temp_store
        client = TestClient(app)

        created = client.post(
            "/admin/v1/api-keys",
            json={"name": "rotatable-key", "requests_per_minute": 5},
            headers=_admin_headers(),
        ).json()
        key_id = created["id"]
        raw_v1 = created["api_key"]

        # Update limits & metadata
        patch_resp = client.patch(
            f"/admin/v1/api-keys/{key_id}",
            json={"name": "updated-name", "requests_per_minute": 12, "metadata": {"tier": "pro"}},
            headers=_admin_headers(),
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["name"] == "updated-name"
        assert patch_resp.json()["requests_per_minute"] == 12
        assert patch_resp.json()["metadata"] == {"tier": "pro"}

        # Rotate key: old key immediately invalidated, new key issued once
        rotate_resp = client.post(f"/admin/v1/api-keys/{key_id}/rotate", headers=_admin_headers())
        assert rotate_resp.status_code == 200
        rotated = rotate_resp.json()
        raw_v2 = rotated["api_key"]
        key_v2_id = rotated["id"]
        assert raw_v2 != raw_v1
        assert rotated["rotated_from_id"] == key_id
        assert rotated["requests_per_minute"] == 12

        # Old key rejected immediately
        old_use = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            headers=_bearer(raw_v1),
        )
        assert old_use.status_code == 401
        assert old_use.json()["error"]["code"] == "key_revoked"

        # New key authenticates
        new_use = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            headers=_bearer(raw_v2),
        )
        assert new_use.status_code == 200

        # Persistence across storage-instance restart (new store instance pointing at same DB file)
        restarted_store = SQLiteAPIKeyStore(db_path=str(db_file), clock=clock)
        restarted_store.initialize()
        persisted = restarted_store.get_key(key_v2_id)
        assert persisted is not None
        assert persisted.name == "updated-name"
        assert persisted.requests_per_minute == 12
        assert persisted.last_used_at is not None

        # Revoke new key and verify immediate rejection
        revoke_resp = client.post(f"/admin/v1/api-keys/{key_v2_id}/revoke", headers=_admin_headers())
        assert revoke_resp.status_code == 200
        assert revoke_resp.json()["is_active"] is False
        assert revoke_resp.json()["revoked_at"] is not None

        revoked_use = client.get("/v1/models", headers=_bearer(raw_v2))
        assert revoked_use.status_code == 401
        assert revoked_use.json()["error"]["code"] == "key_revoked"

    def test_admin_validation_errors(self, temp_store):
        client = TestClient(app)
        # Missing key -> 404
        assert client.get("/admin/v1/api-keys/key_doesnotexist", headers=_admin_headers()).status_code == 404
        # Invalid key_id format -> 422
        assert client.get("/admin/v1/api-keys/bad$id!", headers=_admin_headers()).status_code == 422
        # Invalid limits -> 422
        assert client.post(
            "/admin/v1/api-keys",
            json={"name": "bad", "requests_per_minute": 0},
            headers=_admin_headers(),
        ).status_code == 422
        # Past expiration -> 422
        past = (datetime(2020, 1, 1, tzinfo=timezone.utc)).isoformat()
        assert client.post(
            "/admin/v1/api-keys",
            json={"name": "expired-create", "expires_at": past},
            headers=_admin_headers(),
        ).status_code == 422

    def test_expired_key_rejected_before_provider_execution(self, temp_store, monkeypatch):
        store, clock, _db = temp_store
        exp_time = clock() + timedelta(minutes=5)
        _rec, raw_key = store.create_key(name="short-lived", expires_at=exp_time)

        provider_calls = 0

        async def fail_if_called(*args, **kwargs):
            nonlocal provider_calls
            provider_calls += 1
            raise AssertionError("Provider must not execute for expired key")

        monkeypatch.setattr("app.main.reliability_executor.execute", fail_if_called)
        client = TestClient(app)

        # Advance clock past expiration
        clock.advance(minutes=6)
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            headers=_bearer(raw_key),
        )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "key_expired"
        assert provider_calls == 0

    def test_legacy_env_compat_key_preserved_alongside_persistent_keys(self, temp_store, monkeypatch):
        monkeypatch.setattr(auth_module, "API_KEY_HASHES", {_hash_key("mm-legacy-compat-key")})
        client = TestClient(app)
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "compat"}]},
            headers=_bearer("mm-legacy-compat-key"),
        )
        assert resp.status_code == 200


# ========================================================================
# Atomic Rate Limits, Quotas, Concurrency & Token Reconciliation
# ========================================================================


class TestRateLimitsQuotasAndConcurrency:
    @pytest.fixture(autouse=True)
    async def _reset_breakers(self):
        await circuit_breaker_registry.reset_all()
        yield
        await circuit_breaker_registry.reset_all()

    async def test_requests_per_minute_atomic_under_concurrency(self, temp_store, monkeypatch):
        store, clock, _db = temp_store
        _rec, raw_key = store.create_key(
            name="rpm-limited",
            requests_per_minute=3,
            tokens_per_minute=100000,
            daily_token_limit=500000,
            monthly_token_limit=1000000,
        )

        provider_calls = 0

        class CountingMock(MockProvider):
            async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
                nonlocal provider_calls
                provider_calls += 1
                return await super().chat(request)

        monkeypatch.setattr(global_registry, "_providers", {"mock": CountingMock(latency=0.0, seed=1)})
        monkeypatch.setattr(global_registry, "_model_to_provider", {"mock": "mock", "mock-1": "mock"})

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            async def send_one():
                return await client.post(
                    "/v1/chat/completions",
                    json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10},
                    headers=_bearer(raw_key),
                )

            responses = await asyncio.gather(*[send_one() for _ in range(6)])

        statuses = [r.status_code for r in responses]
        assert statuses.count(200) == 3
        assert statuses.count(429) == 3
        assert provider_calls == 3

        rejected = [r for r in responses if r.status_code == 429]
        for r in rejected:
            assert r.json()["error"]["code"] == "rate_limit_exceeded"
            assert int(r.headers["Retry-After"]) == 50  # clock at :10 -> 50s until next UTC minute

        # Advance past minute boundary -> window resets
        clock.advance(seconds=51)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            after_reset = await client.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10},
                headers=_bearer(raw_key),
            )
        assert after_reset.status_code == 200

    async def test_tokens_per_minute_atomic_under_concurrency(self, temp_store, monkeypatch):
        store, _clock, _db = temp_store
        # Each request with "hi" + max_tokens=20 reserves ~5 + 20 = 25 tokens; limit=60 -> max 2 admitted concurrently
        _rec, raw_key = store.create_key(
            name="tpm-limited",
            requests_per_minute=100,
            tokens_per_minute=60,
            daily_token_limit=500000,
            monthly_token_limit=1000000,
        )

        provider_calls = 0

        class SlowCountingMock(MockProvider):
            async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
                nonlocal provider_calls
                provider_calls += 1
                await asyncio.sleep(0.02)
                return ChatCompletionResponse(
                    id="chatcmpl-tpm",
                    model="mock-1",
                    choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="ok"))],
                    usage=Usage(prompt_tokens=5, completion_tokens=20, total_tokens=25),
                )

        monkeypatch.setattr(global_registry, "_providers", {"mock": SlowCountingMock(latency=0.0, seed=1)})
        monkeypatch.setattr(global_registry, "_model_to_provider", {"mock": "mock", "mock-1": "mock"})

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            responses = await asyncio.gather(
                *[
                    client.post(
                        "/v1/chat/completions",
                        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20},
                        headers=_bearer(raw_key),
                    )
                    for _ in range(5)
                ]
            )

        statuses = [r.status_code for r in responses]
        assert statuses.count(200) == 2
        assert statuses.count(429) == 3
        assert provider_calls == 2

    def test_daily_and_monthly_quotas_and_window_resets(self, temp_store, monkeypatch):
        store, clock, _db = temp_store
        # Day limit allows 1 request (~25 tokens), blocks 2nd until next day; month limit allows 2 days total
        rec, raw_key = store.create_key(
            name="quota-key",
            requests_per_minute=100,
            tokens_per_minute=10000,
            daily_token_limit=30,
            monthly_token_limit=50,
        )

        class ExactUsageMock(MockProvider):
            async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
                return ChatCompletionResponse(
                    id="chatcmpl-q",
                    model="mock-1",
                    choices=[Choice(index=0, message=ChatCompletionMessage(role="assistant", content="ok"))],
                    usage=Usage(prompt_tokens=10, completion_tokens=15, total_tokens=25),
                )

        monkeypatch.setattr(global_registry, "_providers", {"mock": ExactUsageMock(latency=0.0, seed=1)})
        monkeypatch.setattr(global_registry, "_model_to_provider", {"mock": "mock", "mock-1": "mock"})

        client = TestClient(app)

        # Day 1: 1st request succeeds (25 tokens used)
        r1 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20},
            headers=_bearer(raw_key),
        )
        assert r1.status_code == 200

        # Day 1: 2nd request exceeds daily_token_limit (25 + 25 = 50 > 30)
        r2 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20},
            headers=_bearer(raw_key),
        )
        assert r2.status_code == 429
        assert r2.json()["error"]["code"] == "quota_exceeded"
        assert int(r2.headers["Retry-After"]) > 0

        # Advance to next UTC day (Dec 22): daily resets, 2nd request succeeds (month total becomes 50)
        clock.advance(days=1)
        r3 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20},
            headers=_bearer(raw_key),
        )
        assert r3.status_code == 200

        # Advance to Dec 23: daily is 0, but monthly is 50 -> 50 + 25 > 50 -> monthly quota exceeded!
        clock.advance(days=1)
        r4 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20},
            headers=_bearer(raw_key),
        )
        assert r4.status_code == 429
        assert r4.json()["error"]["code"] == "quota_exceeded"
        assert "monthly" in r4.json()["error"]["message"].lower()

        # Advance to Jan 1 2027 -> monthly window resets -> succeeds!
        clock.advance(days=10)
        r5 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20},
            headers=_bearer(raw_key),
        )
        assert r5.status_code == 200

        summary = store.get_usage_summary(rec.id)
        assert summary["month"]["actual_tokens"] == 25
        assert summary["month"]["estimated_tokens"] == 0

    def test_streaming_enforces_quotas_and_retry_counts_as_one_logical_request(self, temp_store, monkeypatch):
        store, _clock, _db = temp_store
        rec, raw_key = store.create_key(
            name="stream-quota-key",
            requests_per_minute=2,
            tokens_per_minute=1000,
            daily_token_limit=5000,
            monthly_token_limit=10000,
        )

        # Primary fails once then backup succeeds -> must count as ONE logical request against RPM
        class FailOnceProvider(Provider):
            name = "mock"
            model_id = "mock-1"
            calls = 0

            async def chat(self, request: ChatRequest):
                raise ProviderError("unused")

            async def stream(self, request: ChatRequest) -> AsyncGenerator[ChatCompletionChunk, None]:
                self.calls += 1
                raise ProviderError("transient", status_code=503, retryable=True)
                yield  # pragma: no cover

            async def health(self) -> bool:
                return True

        class BackupProvider(Provider):
            name = "mock-backup"
            model_id = "mock-backup-1"

            async def chat(self, request: ChatRequest):
                raise ProviderError("unused")

            async def stream(self, request: ChatRequest) -> AsyncGenerator[ChatCompletionChunk, None]:
                yield ChatCompletionChunk(
                    id="chatcmpl-s",
                    model=self.model_id,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(role="assistant", content="hello stream"))],
                )
                yield ChatCompletionChunk(
                    id="chatcmpl-s",
                    model=self.model_id,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(), finish_reason="stop")],
                )

            async def health(self) -> bool:
                return True

        fail_p = FailOnceProvider()
        backup_p = BackupProvider()
        monkeypatch.setattr(global_registry, "_providers", {"mock": fail_p, "mock-backup": backup_p})
        monkeypatch.setattr(
            global_registry,
            "_model_to_provider",
            {"mock": "mock", "mock-1": "mock", "mock-backup": "mock-backup", "mock-backup-1": "mock-backup"},
        )
        monkeypatch.setattr("app.reliability.config.INITIAL_RETRY_DELAY_SECONDS", 0.005)

        client = TestClient(app)

        # Request 1 (streaming with 3 retries + 1 fallback) -> succeeds and counts as 1 request
        s1 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 50},
            headers=_bearer(raw_key),
        )
        assert s1.status_code == 200
        assert "hello stream" in s1.text
        assert fail_p.calls == 3

        summary = store.get_usage_summary(rec.id)
        assert summary["minute"]["request_count"] == 1

        # Request 2 (streaming) -> succeeds, counts as 2nd request
        s2 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 50},
            headers=_bearer(raw_key),
        )
        assert s2.status_code == 200

        # Request 3 (streaming) -> rejected with 429 BEFORE provider stream executes
        calls_before_reject = fail_p.calls
        s3 = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 50},
            headers=_bearer(raw_key),
        )
        assert s3.status_code == 429
        assert s3.json()["error"]["code"] == "rate_limit_exceeded"
        assert fail_p.calls == calls_before_reject

    def test_failed_provider_request_retains_reservation_no_unsafe_refund(self, temp_store, monkeypatch):
        store, _clock, _db = temp_store
        rec, raw_key = store.create_key(
            name="fail-retain-key",
            requests_per_minute=10,
            tokens_per_minute=1000,
            daily_token_limit=1000,
            monthly_token_limit=5000,
        )

        failing = MockProvider(latency=0.0, error_rate=1.0, seed=42)
        monkeypatch.setattr(global_registry, "_providers", {"mock": failing})
        monkeypatch.setattr(global_registry, "_model_to_provider", {"mock": "mock", "mock-1": "mock"})
        monkeypatch.setattr("app.reliability.config.INITIAL_RETRY_DELAY_SECONDS", 0.005)

        client = TestClient(app)
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 30},
            headers=_bearer(raw_key),
        )
        assert resp.status_code == 503

        # Reservation is retained (not refunded to 0)
        summary = store.get_usage_summary(rec.id)
        assert summary["minute"]["request_count"] == 1
        assert summary["minute"]["estimated_tokens"] > 0
        assert summary["minute"]["total_tokens"] > 0

    def test_default_limits_are_finite_and_enforced(self, temp_store):
        store, _clock, _db = temp_store
        rec, _raw = store.create_key(name="defaults-check")
        assert rec.requests_per_minute >= 1
        assert rec.tokens_per_minute >= 1
        assert rec.daily_token_limit >= 1
        assert rec.monthly_token_limit >= 1

    def test_streaming_cancellation_retains_reservation(self, temp_store):
        store, _clock, _db = temp_store
        rec, _raw = store.create_key(
            name="cancel-retain",
            requests_per_minute=10,
            tokens_per_minute=1000,
            daily_token_limit=5000,
            monthly_token_limit=10000,
        )
        res_id = store.check_and_reserve(rec.id, reserved_tokens=120)
        store.reconcile_reservation(res_id, actual_tokens=None, accounting_source="cancelled_retained")
        summary = store.get_usage_summary(rec.id)
        assert summary["minute"]["total_tokens"] == 120
        assert summary["minute"]["estimated_tokens"] == 120
        assert summary["minute"]["actual_tokens"] == 0

    async def test_lifespan_initializes_sqlite_schema(self, tmp_path, monkeypatch):
        db_file = tmp_path / "lifespan_init.db"
        store = SQLiteAPIKeyStore(db_path=str(db_file))
        monkeypatch.setattr(sqlite_storage, "api_key_store", store)

        async with lifespan(app):
            assert db_file.exists()
            conn = sqlite3.connect(str(db_file))
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            conn.close()
            assert {"api_keys", "usage_windows", "token_reservations"}.issubset(tables)
