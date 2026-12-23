"""Offline tests for admin auth loading, normalization, startup warnings, and dashboard checks."""

import hashlib
import logging
from pathlib import Path

from dotenv import dotenv_values
from fastapi.testclient import TestClient
import httpx

import app.auth as auth_module
import app.config as config
import app.storage.sqlite as sqlite_storage
from app.config import _hash_key
from app.main import app
from app.storage.sqlite import SQLiteAPIKeyStore

TEST_ADMIN_KEY = "mm-test-admin-secret-value-12345678"
STALE_SHELL_KEY = "mm-stale-shell-secret-value-99999999"


def _isolated_store(tmp_path, monkeypatch) -> SQLiteAPIKeyStore:
    db_file = tmp_path / "admin_auth_diag.db"
    store = SQLiteAPIKeyStore(db_path=str(db_file))
    store.initialize()
    monkeypatch.setattr(sqlite_storage, "api_key_store", store)
    return store


def test_admin_route_status_codes_200_401_503(tmp_path, monkeypatch):
    """Admin route returns 200 with right key, 401 with wrong/empty bearer, and 503 when unconfigured."""
    _isolated_store(tmp_path, monkeypatch)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", None)
    monkeypatch.setattr(config, "ADMIN_API_KEY", TEST_ADMIN_KEY)
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(TEST_ADMIN_KEY))

    with TestClient(app) as client:
        assert (
            client.get(
                "/admin/v1/overview?hours=24",
                headers={"Authorization": f"Bearer {TEST_ADMIN_KEY}"},
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/admin/v1/overview?hours=24",
                headers={"Authorization": "Bearer wrong-admin-secret"},
            ).status_code
            == 401
        )
        assert (
            client.get(
                "/admin/v1/overview?hours=24",
                headers={"Authorization": "Bearer "},
            ).status_code
            == 401
        )
        assert (
            client.get(
                "/admin/v1/overview?hours=24",
                headers={"Authorization": "Bearer    \r\n"},
            ).status_code
            == 401
        )

        monkeypatch.setattr(config, "ADMIN_API_KEY", "")
        monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", None)
        assert (
            client.get(
                "/admin/v1/overview?hours=24",
                headers={"Authorization": f"Bearer {TEST_ADMIN_KEY}"},
            ).status_code
            == 503
        )


def test_admin_key_whitespace_bom_cr_normalization_and_empty_hash(tmp_path, monkeypatch):
    """Surrounding whitespace, BOM, CR, and empty ADMIN_API_KEY_HASH do not break admin auth."""
    _isolated_store(tmp_path, monkeypatch)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", "   ")
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", "")
    monkeypatch.setattr(config, "ADMIN_API_KEY", f"\ufeff  {TEST_ADMIN_KEY} \r\n")

    # Also verify UTF-8 BOM .env parsing preserves line 1 ADMIN_API_KEY cleanly
    bom_env = tmp_path / ".env.bom"
    bom_env.write_bytes(f"\ufeffADMIN_API_KEY=  {TEST_ADMIN_KEY} \r\nADMIN_API_KEY_HASH=   \r\n".encode("utf-8"))
    parsed = dotenv_values(bom_env, encoding="utf-8-sig")
    assert config.clean_secret_value(parsed.get("ADMIN_API_KEY")) == TEST_ADMIN_KEY
    assert config.clean_secret_value(parsed.get("ADMIN_API_KEY_HASH")) == ""

    with TestClient(app) as client:
        # Clean key succeeds even with BOM/whitespace/CR in stored settings and empty hash
        r1 = client.get(
            "/admin/v1/overview?hours=24",
            headers={"Authorization": f"Bearer {TEST_ADMIN_KEY}"},
        )
        assert r1.status_code == 200

        # Surrounding whitespace/CR in Bearer token also normalized cleanly
        r2 = client.get(
            "/admin/v1/overview?hours=24",
            headers={"Authorization": f"Bearer  {TEST_ADMIN_KEY} \r"},
        )
        assert r2.status_code == 200


def test_admin_and_gateway_key_separation(tmp_path, monkeypatch):
    """Gateway keys are rejected on admin routes, and admin keys are rejected on gateway routes."""
    store = _isolated_store(tmp_path, monkeypatch)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", None)
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    monkeypatch.setattr(config, "ADMIN_API_KEY", TEST_ADMIN_KEY)
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(TEST_ADMIN_KEY))

    _rec, raw_gw_key = store.create_key(name="isolation-test-gw")

    with TestClient(app) as client:
        # Gateway key rejected on admin
        assert (
            client.get(
                "/admin/v1/overview?hours=24",
                headers={"Authorization": f"Bearer {raw_gw_key}"},
            ).status_code
            == 401
        )
        # Admin key rejected on gateway
        assert (
            client.get(
                "/v1/models",
                headers={"Authorization": f"Bearer {TEST_ADMIN_KEY}"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_ADMIN_KEY}"},
                json={"model": "mock-1", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 401
        )


def test_startup_warning_when_env_differs_from_dotenv_no_secret_logged(tmp_path, monkeypatch, caplog):
    """Startup warns in development when shell env overrides .env and never logs any secret."""
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(f"ADMIN_API_KEY={TEST_ADMIN_KEY}\n", encoding="utf-8")

    monkeypatch.setattr(config, "APP_ENV", "development")
    monkeypatch.setattr(config, "ADMIN_API_KEY", STALE_SHELL_KEY)
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(STALE_SHELL_KEY))
    monkeypatch.setattr(config, "_RAW_ADMIN_KEY_HASH", "")
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", None)

    pre_hashes = {
        "ADMIN_API_KEY": hashlib.sha256(STALE_SHELL_KEY.encode()).hexdigest(),
        "ADMIN_API_KEY_HASH": None,
    }

    caplog.set_level(logging.INFO, logger="app.config")
    mode = config.log_admin_auth_startup_diagnostics(
        startup_logger=logging.getLogger("app.config"),
        env_file=str(dotenv_path),
        pre_env_hashes=pre_hashes,
    )

    assert mode == "key"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]

    assert any("ADMIN_API_KEY" in w and "overrides" in w for w in warnings)
    assert "admin auth: key configured" in infos

    all_logs = "\n".join(r.getMessage() for r in caplog.records)
    assert TEST_ADMIN_KEY not in all_logs
    assert STALE_SHELL_KEY not in all_logs

    # Also check hash mode and unconfigured mode log lines cleanly
    caplog.clear()
    monkeypatch.setattr(config, "ADMIN_API_KEY", "")
    monkeypatch.setattr(config, "_RAW_ADMIN_KEY_HASH", _hash_key(TEST_ADMIN_KEY))
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(TEST_ADMIN_KEY))
    assert (
        config.log_admin_auth_startup_diagnostics(
            startup_logger=logging.getLogger("app.config"),
            env_file=str(dotenv_path),
            pre_env_hashes={},
        )
        == "hash"
    )
    assert any(r.getMessage() == "admin auth: hash configured" for r in caplog.records)

    caplog.clear()
    monkeypatch.setattr(config, "_RAW_ADMIN_KEY_HASH", "")
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", None)
    assert (
        config.log_admin_auth_startup_diagnostics(
            startup_logger=logging.getLogger("app.config"),
            env_file=str(dotenv_path),
            pre_env_hashes={},
        )
        == "none"
    )
    assert any(
        r.getMessage() == "admin auth: NOT configured (admin API returns 503)"
        for r in caplog.records
    )


def test_dashboard_source_and_bundle_auth_behavior():
    """Verify dashboard trims typed key, sends Bearer header, and clears sessionStorage on 401."""
    root = Path(__file__).resolve().parent.parent
    app_tsx = (root / "dashboard" / "src" / "App.tsx").read_text(encoding="utf-8")
    api_ts = (root / "dashboard" / "src" / "api.ts").read_text(encoding="utf-8")

    assert "tokenInput.trim()" in app_tsx
    assert "sessionStorage.removeItem(SESSION_TOKEN_KEY)" in app_tsx
    assert "err.status === 401" in app_tsx
    assert "Lock / Sign Out" in app_tsx
    assert "`Bearer ${token}`" in api_ts

    # Verify built static bundle also contains Bearer prefix, trim, and removeItem
    js_files = list((root / "app" / "static" / "dashboard" / "assets").glob("*.js"))
    assert js_files, "Expected built dashboard JS bundle"
    bundle_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in js_files)
    assert "Bearer " in bundle_text
    assert "modelmesh_admin_token" in bundle_text
    assert "removeItem" in bundle_text


async def test_local_dev_dashboard_bypass_works_and_isolates_gateway_auth(tmp_path, monkeypatch):
    """Unproxied localhost requests in APP_ENV=development bypass dashboard/admin login without affecting /v1/*."""
    store = _isolated_store(tmp_path, monkeypatch)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", None)
    monkeypatch.setattr(auth_module, "REQUIRE_AUTH", True)
    monkeypatch.setattr(config, "APP_ENV", "development")
    monkeypatch.setattr(config, "HOST", "127.0.0.1")
    monkeypatch.setattr(config, "DASHBOARD_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_LOCAL_NO_AUTH", True)
    monkeypatch.setattr(config, "ADMIN_API_KEY", TEST_ADMIN_KEY)
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(TEST_ADMIN_KEY))

    _rec, raw_gw_key = store.create_key(name="local-dev-gw")

    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 51234))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as client:
        status_resp = await client.get("/dashboard/auth-status")
        assert status_resp.status_code == 200
        assert status_resp.json() == {"local_dev_no_auth": True, "environment": "development"}

        # Dashboard HTML served with Cache-Control: no-store
        dash_resp = await client.get("/dashboard")
        assert dash_resp.status_code == 200
        assert dash_resp.headers.get("cache-control") == "no-store"

        # All admin/dashboard API endpoints succeed without an Authorization header locally
        for method, path, body in (
            ("GET", "/admin/v1/overview?hours=24", None),
            ("GET", "/admin/v1/providers", None),
            ("GET", "/admin/v1/api-keys", None),
            ("GET", "/admin/v1/usage/summary", None),
            ("GET", "/admin/v1/requests", None),
            ("GET", "/admin/v1/routing/config", None),
            ("GET", "/admin/v1/routing/profiles", None),
            ("GET", "/admin/v1/cache/stats", None),
            (
                "POST",
                "/admin/v1/playground/chat",
                {"model": "mock-1", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            ),
        ):
            r = await client.request(method, path, json=body)
            assert r.status_code == 200, f"Expected 200 for {method} {path}, got {r.status_code}"

        # Explicit wrong token or gateway token still rejected even locally
        assert (
            await client.get("/admin/v1/overview", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        assert (
            await client.get("/admin/v1/overview", headers={"Authorization": f"Bearer {raw_gw_key}"})
        ).status_code == 401

        # Gateway /v1/* authentication remains strictly enforced and independent
        assert (await client.get("/v1/models")).status_code == 401
        assert (
            await client.post(
                "/v1/chat/completions",
                json={"model": "mock-1", "messages": [{"role": "user", "content": "hi"}]},
            )
        ).status_code == 401
        assert (
            await client.get("/v1/models", headers={"Authorization": f"Bearer {raw_gw_key}"})
        ).status_code == 200


async def test_local_dev_bypass_blocked_in_production_and_unsafe_public_configs(tmp_path, monkeypatch):
    """Production, staging, non-loopback bind/client/Host/Origin, or proxy headers block bypass."""
    _isolated_store(tmp_path, monkeypatch)
    monkeypatch.setattr(auth_module, "ADMIN_API_KEY_HASH", None)
    monkeypatch.setattr(config, "ADMIN_API_KEY", TEST_ADMIN_KEY)
    monkeypatch.setattr(config, "ADMIN_API_KEY_HASH", _hash_key(TEST_ADMIN_KEY))
    monkeypatch.setattr(config, "DASHBOARD_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_LOCAL_NO_AUTH", True)

    local_transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 51234))

    # 1. APP_ENV=production & APP_ENV=staging block bypass even on 127.0.0.1
    for env_mode in ("production", "staging"):
        monkeypatch.setattr(config, "APP_ENV", env_mode)
        monkeypatch.setattr(config, "HOST", "127.0.0.1")
        async with httpx.AsyncClient(
            transport=local_transport, base_url="http://127.0.0.1:8080"
        ) as client:
            st = await client.get("/dashboard/auth-status")
            assert st.status_code == 200
            assert st.json()["local_dev_no_auth"] is False
            assert (await client.get("/admin/v1/overview?hours=24")).status_code == 401
            assert (
                await client.get(
                    "/admin/v1/overview?hours=24",
                    headers={"Authorization": f"Bearer {TEST_ADMIN_KEY}"},
                )
            ).status_code == 200

    # Restore development for public-exposure checks
    monkeypatch.setattr(config, "APP_ENV", "development")

    # 2. Public bind HOST=0.0.0.0 blocks bypass
    monkeypatch.setattr(config, "HOST", "0.0.0.0")
    async with httpx.AsyncClient(
        transport=local_transport, base_url="http://127.0.0.1:8080"
    ) as client:
        assert (await client.get("/dashboard/auth-status")).json()["local_dev_no_auth"] is False
        assert (await client.get("/admin/v1/overview?hours=24")).status_code == 401

    monkeypatch.setattr(config, "HOST", "127.0.0.1")

    # 3. DASHBOARD_LOCAL_NO_AUTH=false blocks bypass
    monkeypatch.setattr(config, "DASHBOARD_LOCAL_NO_AUTH", False)
    async with httpx.AsyncClient(
        transport=local_transport, base_url="http://127.0.0.1:8080"
    ) as client:
        assert (await client.get("/dashboard/auth-status")).json()["local_dev_no_auth"] is False
        assert (await client.get("/admin/v1/overview?hours=24")).status_code == 401
    monkeypatch.setattr(config, "DASHBOARD_LOCAL_NO_AUTH", True)

    # 4. Proxy forwarding headers and non-loopback Host/Origin block bypass
    async with httpx.AsyncClient(
        transport=local_transport, base_url="http://127.0.0.1:8080"
    ) as client:
        for hdrs in (
            {"X-Forwarded-For": "203.0.113.10"},
            {"Forwarded": "for=203.0.113.10"},
            {"X-Real-IP": "203.0.113.10"},
            {"CF-Connecting-IP": "203.0.113.10"},
            {"Host": "public.example.com:8080"},
            {"Origin": "https://evil.example.com"},
        ):
            assert (await client.get("/dashboard/auth-status", headers=hdrs)).json()[
                "local_dev_no_auth"
            ] is False
            assert (await client.get("/admin/v1/overview?hours=24", headers=hdrs)).status_code == 401

    # 5. Remote TCP peer client IP blocks bypass even when HOST=127.0.0.1
    remote_transport = httpx.ASGITransport(app=app, client=("203.0.113.10", 44444))
    async with httpx.AsyncClient(
        transport=remote_transport, base_url="http://127.0.0.1:8080"
    ) as client:
        assert (await client.get("/dashboard/auth-status")).json()["local_dev_no_auth"] is False
        assert (await client.get("/admin/v1/overview?hours=24")).status_code == 401

