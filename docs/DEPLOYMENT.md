# ModelMesh Deployment & Operations Runbook

This guide covers deploying ModelMesh v1.0 cleanly in single-node production environments, validating hardened settings, backing up SQLite state online, and optionally running via Docker.

## 1. Production Environment Configuration

Set `APP_ENV=production` in your environment. ModelMesh will **fail fast at startup** if any insecure development defaults remain enabled:

- `DEV_MODE=false` (never auto-generate unconfigured dev keys)
- `REQUIRE_AUTH=true` (enforce bearer authentication on `/v1/*`)
- `ADMIN_API_KEY` (minimum 16 non-placeholder characters) or `ADMIN_API_KEY_HASH` (64-char SHA-256 hex digest)
- `ALLOW_MOCK_FALLBACK=false` (prevent silent fallback from real providers to `MockProvider`)
- `ROUTING_ALLOW_MOCK=false` (set `PRODUCTION_ALLOW_MOCK=true` only for intentional staging smoke tests without real provider keys)
- `ALLOWED_ORIGINS` (explicit comma-separated HTTPS origins; `"*"` is disallowed unless `ALLOW_INSECURE_CORS_WILDCARD=true`)

Generate strong credentials in PowerShell (without printing them to logs):

```powershell
# Generate a 32-byte hex ADMIN_API_KEY
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"

# Compute a SHA-256 ADMIN_API_KEY_HASH (preferred if you want no raw admin key in env)
.\.venv\Scripts\python.exe -c "import hashlib, getpass; k = getpass.getpass('Admin key: '); print(hashlib.sha256(k.encode()).hexdigest())"
```

## 2. Capacity Limits & Probes

- `MAX_REQUEST_BODY_BYTES=1048576`: Rejects oversized HTTP payloads with OpenAI-compatible `413` (`request_too_large`) prior to downstream JSON parsing.
- `MAX_CONCURRENT_REQUESTS=100`: Non-blocking in-flight slot limit guarding `/v1/chat/completions` and `/admin/v1/playground/chat` (returns `503` + `Retry-After: 1` when saturated).
- **Liveness (`GET /health`):** Fast process + provider/circuit-breaker summary.
- **Readiness (`GET /ready`):** Verifies SQLite database health (`SELECT 1`), schema version (`schema_migrations`), and configured provider availability (`503` if degraded).

## 3. Running with Uvicorn (Primary Local / Single-Node Runtime)

```powershell
$env:APP_ENV = "production"
$env:DEV_MODE = "false"
$env:REQUIRE_AUTH = "true"
$env:ROUTING_ALLOW_MOCK = "false"
$env:ALLOW_MOCK_FALLBACK = "false"
# Set ADMIN_API_KEY or ADMIN_API_KEY_HASH and GEMINI_API_KEY / OPENROUTER_API_KEY in .env or secret manager
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8080 --workers 1
```

> **Note on `--workers 1`:** `ExactResponseCache`, in-process Prometheus metrics (`GET /metrics`), and in-memory `CircuitBreakerRegistry` are process-local, and SQLite WAL targets single-node concurrency cleanly. Use a single Uvicorn worker for consistent cache/breaker state.

## 4. SQLite WAL Online Backup & Restore

ModelMesh tracks idempotent migrations in `schema_migrations` (`v1`–`v4`) and uses SQLite WAL mode (`busy_timeout=5000ms`). **Never copy an active `.db` file blindly without `.db-wal`**, or use the built-in online backup command (backed by `sqlite3.Connection.backup()` + `PRAGMA integrity_check`):

```powershell
# Online WAL-safe backup while ModelMesh is running
.\.venv\Scripts\python.exe -m app.storage.sqlite backup .\backups\modelmesh-backup.db --db .\data\modelmesh.db
```

To restore:

1. Stop the ModelMesh service gracefully (`SIGTERM` / `Ctrl+C`, allowing `lifespan` to checkpoint WAL and close provider clients).
2. Move any existing `data/modelmesh.db*` (`-wal`, `-shm`) aside.
3. Copy the verified backup file to `data/modelmesh.db` and start ModelMesh (`initialize()` runs `PRAGMA integrity_check`-safe startup checks and verifies `schema_migrations`).

## 5. Optional Docker Deployment

Docker is **not required** for local development, but an optional non-root Python 3.13 `Dockerfile` and `.dockerignore` are provided:

```powershell
docker build -t modelmesh:v1.0 .
docker run --rm -p 8080:8080 `
  -e APP_ENV=production `
  -e DEV_MODE=false `
  -e REQUIRE_AUTH=true `
  -e ROUTING_ALLOW_MOCK=false `
  -e ALLOW_MOCK_FALLBACK=false `
  -e ADMIN_API_KEY_HASH=<sha256-hex> `
  -e GEMINI_API_KEY=<your-gemini-key> `
  -v ${PWD}\data:/app/data `
  modelmesh:v1.0
```

## 6. Production Pre-Flight Checklist

- [ ] `APP_ENV=production`, `DEV_MODE=false`, `REQUIRE_AUTH=true`
- [ ] Strong `ADMIN_API_KEY` or `ADMIN_API_KEY_HASH` set (and never committed to Git)
- [ ] `ALLOW_MOCK_FALLBACK=false`, `ROUTING_ALLOW_MOCK=false`
- [ ] Real upstream key(s) configured (`GEMINI_API_KEY` and/or `OPENROUTER_API_KEY`)
- [ ] Place ModelMesh behind a TLS-terminating reverse proxy (Caddy/Nginx/Cloudflare) if exposed beyond `127.0.0.1`
- [ ] Decide `METRICS_PUBLIC=false` if `/metrics` should require `ADMIN_API_KEY`
- [ ] Schedule periodic `python -m app.storage.sqlite backup ...` snapshots

## 7. Troubleshooting Dashboard Admin Sign-In (HTTP 401)

Admin authentication follows strict precedence:
1. Real OS/shell environment variables override `.env` (`python-dotenv` preserves existing environment variables).
2. Non-empty `ADMIN_API_KEY_HASH` (64-char SHA-256 hex digest) takes precedence over `ADMIN_API_KEY`. Empty/whitespace values are treated as unset.

If `/dashboard` returns `Invalid ADMIN_API_KEY (HTTP 401)`:
- **Local development auto-access:** When `APP_ENV=development` (default), `HOST` is loopback (`127.0.0.1` / `localhost` / `::1`), and `DASHBOARD_LOCAL_NO_AUTH=true` (default), unproxied localhost requests open `/dashboard` directly without login. In `staging`/`production`, when `HOST` is public (`0.0.0.0`), or when proxy headers (`X-Forwarded-For`, `Forwarded`) are present, `ADMIN_API_KEY` authentication is strictly enforced.
- **Stale shell variable:** Check `[Environment]::GetEnvironmentVariable("ADMIN_API_KEY", "Process")` (or `"ADMIN_API_KEY_HASH"`). In development (`APP_ENV=development`), ModelMesh logs a startup `WARNING` if a shell variable differs from `.env`. Clear stale PowerShell variables (`Remove-Item Env:ADMIN_API_KEY -ErrorAction SilentlyContinue; Remove-Item Env:ADMIN_API_KEY_HASH -ErrorAction SilentlyContinue`) and restart Uvicorn.
- **`.env` edits under `--reload`:** `uvicorn --reload` watches Python files, not `.env`. Fully stop and restart the server after editing `.env`.
- **Stale browser `sessionStorage`:** Click **Lock / Sign Out** or refresh and re-enter the exact key from `.env` (without quotes or `Bearer ` prefix).
