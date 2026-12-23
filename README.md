# ModelMesh

An OpenAI-compatible, single-node multi-provider LLM gateway built with FastAPI, Pydantic v2, HTTPX, and SQLite.

ModelMesh routes `/v1/chat/completions` and `/v1/models` requests across **Google Gemini**, **OpenRouter**, and an offline **MockProvider** with persistent API-key lifecycle management, atomic rate limits and token quotas, deterministic multi-signal routing, automatic retries, circuit breakers, fallback, bounded exact-response caching, Prometheus metrics, and a self-hosted Developer Control Plane & Playground.

---

## Architecture

```text
OpenAI SDK / HTTP Client
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ ObservabilityMiddleware (X-Request-ID, Security Headers, JSON Logs)     │
│  └─▶ RequestBodySizeMiddleware (MAX_REQUEST_BODY_BYTES ─▶ 413)          │
│       └─▶ CORSMiddleware (explicit ALLOWED_ORIGINS allowlist)           │
│            └─▶ AuthMiddleware (Admin Auth vs. Gateway Keys)             │
└─────────────────────────────────────────────────────────────────────────┘
         │                                       │
         ▼ (/v1/chat/completions)                ▼ (/admin/v1/* & /dashboard)
┌────────────────────────────────────┐  ┌─────────────────────────────────┐
│ 1. Concurrency Guard (503 limit)   │  │ Self-Hosted Control Plane       │
│ 2. SQLite Atomic Quota Reserve     │  │  • Overview & Time-Series       │
│ 3. ExactResponseCache (Per-Key)    │  │  • API Key Lifecycle & Quotas   │
│ 4. RouterEngine (Multi-Signal)     │  │  • Providers, Usage & Logs      │
│ 5. ReliabilityExecutor             │  │  • Routing Explainer & Cache    │
│    • Retries & Retry-After         │  │  • Live SSE Playground          │
│    • Monotonic Circuit Breakers    │  └─────────────────────────────────┘
│    • Deduplicated Fallback         │
└────────────────────────────────────┘
         │
         ├──▶ MockProvider (offline dev & deterministic testing)
         ├──▶ GeminiProvider (Google Generative AI REST & SSE)
         └──▶ OpenRouterProvider (dynamic /models catalogue & SSE)
```

---

## Core Features

- **OpenAI SDK Drop-In Compatibility:** Supports non-streaming JSON and Server-Sent Events (`stream=true`) responses compatible with the official `openai` Python SDK.
- **Multi-Provider Adapters:** Unified interface over `MockProvider`, `GeminiProvider` (including `usageMetadata` extraction), and `OpenRouterProvider` (`openrouter:<model>` namespacing with TTL-cached model discovery).
- **Deterministic Multi-Signal Routing:** Supports `explicit` models and `auto` / `auto:<strategy>` aliases (`balanced`, `cheapest`, `fastest`, `reliable`, `task_aware`, `priority`, `capability`, `default`) backed by context-window/parameter filtering, live circuit-breaker state, configurable pricing, and bounded SQLite telemetry (`TelemetryProfiler`), with strict `MockProvider` isolation.
- **Reliability & Resilience:** Single authoritative execution path (`ReliabilityExecutor`) coordinating bounded retries (`Retry-After` aware), monotonic circuit breakers (`CLOSED` / `OPEN` / `HALF_OPEN` with bounded probes), request deadlines (`504`), deduplicated fallback (`ALLOW_MOCK_FALLBACK=false` default), and pre-first-chunk streaming safety.
- **Persistent API Keys & Atomic Quotas:** SQLite WAL + `BEGIN IMMEDIATE` persistence for hashed gateway keys (`SHA-256`, never storing raw keys), one-time display, rotation/revocation/expiration, and atomic UTC `requests_per_minute`, `tokens_per_minute`, daily, and monthly token quotas with pre-execution reservation/reconciliation.
- **Tenant-Isolated Exact-Response Cache:** Bounded in-memory LRU + TTL cache (`CACHE_ENABLED=false` default) strictly scoped per authenticated key (`key:<id>`), releasing upstream token reservations on cache hits (`X-ModelMesh-Cache: HIT`).
- **Observability & CLI Benchmarking:** `X-Request-ID` propagation, secret/prompt-redacted structured JSON logs, Prometheus `/metrics`, logical vs. upstream attempt telemetry (`request_logs` / `provider_attempts`), honest pricing (`unknown_pricing` rather than silent `$0.00`), and offline CLI benchmarks (`python -m benchmarks.run`, `python -m benchmarks.load_verify`).
- **Self-Hosted Control Plane & Playground:** Zero-CDN React + TypeScript SPA served directly from FastAPI at `/dashboard` with automatic localhost dev access (`APP_ENV=development` on unproxied loopback) and fail-closed `ADMIN_API_KEY` protection everywhere else.
- **Production Hardening:** Fail-fast `APP_ENV=production` config checks, public `/health` & `/ready` probes, body-size (`413`) and concurrency (`503`) guards, security headers, idempotent SQLite `schema_migrations` (`v1`–`v4`), WAL online backup CLI, optional non-root `Dockerfile`, and GitHub Actions CI.

---

## Quick Start

### 1. Setup & Local Run (PowerShell)

```powershell
# Clone and create virtual environment
git clone https://github.com/joshnajojo12/ModelMesh.git
cd ModelMesh
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: copy example configuration
Copy-Item .env.example .env

# Start the gateway locally
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
```

- **Dashboard & Playground:** Open `http://127.0.0.1:8080/dashboard` (opens directly without a login prompt when running unproxied on localhost with `APP_ENV=development`).
- **OpenAPI Docs:** `http://127.0.0.1:8080/docs`
- **Health / Readiness / Metrics:** `http://127.0.0.1:8080/health`, `/ready`, `/metrics`

### 2. Using the OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="your-gateway-key",  # or any string when REQUIRE_AUTH=false in dev
)

# Automatic multi-signal routing
response = client.chat.completions.create(
    model="auto:balanced",
    messages=[{"role": "user", "content": "Explain circuit breakers concisely."}],
)
print(response.choices[0].message.content)

# Streaming SSE completion
stream = client.chat.completions.create(
    model="mock-1",  # or "gemini-1.5-flash", "openrouter:anthropic/claude-3-haiku"
    messages=[{"role": "user", "content": "Stream a short haiku."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

### 3. Using `curl`

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <gateway-api-key>" \
  -d '{
    "model": "auto:cheapest",
    "messages": [{"role": "user", "content": "Hello, ModelMesh!"}]
  }'
```

---

## API Endpoints

| Group | Endpoint | Auth Policy | Purpose |
| :--- | :--- | :--- | :--- |
| **Gateway** | `POST /v1/chat/completions` | Gateway Key (when `REQUIRE_AUTH=true`) | OpenAI-compatible chat & SSE streaming |
| **Gateway** | `GET /v1/models` | Gateway Key (when `REQUIRE_AUTH=true`) | Registered provider & `auto` model IDs |
| **Operations** | `GET /health` | Public | Liveness & live circuit-breaker summary |
| **Operations** | `GET /ready` | Public | SQLite & configured-provider readiness probe |
| **Operations** | `GET /metrics` | Public (`METRICS_PUBLIC=true`) or Admin | Prometheus `0.0.4` telemetry exposition |
| **Control Plane** | `GET /dashboard` | Public static SPA (API calls use Admin auth) | Self-hosted Developer Dashboard & Playground |
| **Admin** | `GET /admin/v1/overview` | `ADMIN_API_KEY` (or localhost dev bypass) | KPIs, time-series buckets, breaker & cache state |
| **Admin** | `GET / POST / PATCH /admin/v1/api-keys*` | `ADMIN_API_KEY` (or localhost dev bypass) | Create, list, update, rotate, and revoke keys |
| **Admin** | `GET /admin/v1/providers` | `ADMIN_API_KEY` (or localhost dev bypass) | Configured providers, capabilities & pricing |
| **Admin** | `GET /admin/v1/usage/summary`, `.../keys/{id}` | `ADMIN_API_KEY` (or localhost dev bypass) | Token/USD cost breakdowns & UTC quota status |
| **Admin** | `GET /admin/v1/requests` | `ADMIN_API_KEY` (or localhost dev bypass) | Paginated `request_logs` & `provider_attempts` |
| **Admin** | `GET /admin/v1/routing/config`, `.../profiles`, `POST .../explain` | `ADMIN_API_KEY` (or localhost dev bypass) | Active policies, telemetry profiles & dry-run routing |
| **Admin** | `GET /admin/v1/cache/stats`, `POST .../invalidate` | `ADMIN_API_KEY` (or localhost dev bypass) | Exact-cache telemetry & scoped invalidation |
| **Admin** | `POST /admin/v1/playground/chat` | `ADMIN_API_KEY` (or localhost dev bypass) | Playground chat with Routing & Telemetry Inspector |

> Admin credentials (`ADMIN_API_KEY` / `ADMIN_API_KEY_HASH`) and gateway API keys are strictly isolated: gateway keys cannot access `/admin/v1/*`, and admin credentials cannot authenticate `/v1/*`.

---

## Configuration & Deployment

All settings are documented in [`.env.example`](.env.example). Key groups include:

- **Providers:** `GEMINI_API_KEY`, `GEMINI_DEFAULT_MODEL`, `OPENROUTER_API_KEY`, `OPENROUTER_DEFAULT_MODEL`, `MOCK_LATENCY_SECONDS`
- **Auth & Control Plane:** `REQUIRE_AUTH`, `DEV_MODE`, `ADMIN_API_KEY`, `ADMIN_API_KEY_HASH`, `DASHBOARD_ENABLED`, `DASHBOARD_LOCAL_NO_AUTH`, `DATABASE_PATH`
- **Routing & Cache:** `ROUTING_STRATEGY`, `ROUTING_ALLOW_MOCK`, `ROUTING_LOOKBACK_HOURS`, `ROUTING_MIN_SAMPLES`, `CACHE_ENABLED`, `CACHE_TTL_SECONDS`, `CACHE_MAX_ENTRIES`, `EXPOSE_ROUTING_HEADERS`
- **Reliability & Limits:** `RELIABILITY_ENABLED`, `MAX_RETRY_ATTEMPTS`, `CIRCUIT_BREAKER_FAILURE_THRESHOLD`, `CIRCUIT_BREAKER_RECOVERY_SECONDS`, `ALLOW_MOCK_FALLBACK`, `REQUEST_DEADLINE_SECONDS`, `MAX_REQUEST_BODY_BYTES`, `MAX_CONCURRENT_REQUESTS`
- **Production Mode:** Setting `APP_ENV=production` enforces fail-fast startup validation (rejecting `DEV_MODE=true`, `REQUIRE_AUTH=false`, missing/weak admin secrets, `ALLOW_MOCK_FALLBACK=true`, unapproved mock routing, or wildcard CORS) and disables `/dev/api-key`.

See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for production startup commands, credential generation, SQLite WAL online backup/restore (`python -m app.storage.sqlite backup <dest>`), troubleshooting, and optional [`Dockerfile`](Dockerfile) instructions.

---

## Testing & Measured Offline Benchmarks

Run all verification completely offline (zero external LLM API calls):

```powershell
# Full automated test suite
.\.venv\Scripts\python.exe -m pytest -q --tb=short

# Offline CLI latency/throughput benchmark
.\.venv\Scripts\python.exe -m benchmarks.run --requests 20 --concurrency 4 --with-fallback

# Concurrent quota atomicity, streaming disconnect & memory verification
.\.venv\Scripts\python.exe -m benchmarks.load_verify
```

Measured baseline results on Python 3.13 (Windows, in-process ASGI + `MockProvider` + temporary WAL SQLite DB):

- **Automated Test Suite:** `291 collected, 291 passed, 0 failed, 0 skipped, 0 warnings`.
- **CLI Benchmark (`benchmarks.run`):** `non_streaming_mock` (`20/20` OK, `197.83 ms` p50), `streaming_mock` (`20/20` OK, `250.05 ms` avg TTFT, `426.2 tok/s`), `retry_and_fallback` (`5/5` OK, `10` retries, `5` fallbacks).
- **Concurrency & Atomicity (`benchmarks.load_verify`):** `15/15` admitted and `15/15` HTTP `429` rejected at `RPM=15` across `30` concurrent requests; `15/15` streams (including `5` mid-stream aborts) closed with `0` leaked concurrency slots; `25/25` concurrent cache hits with `0` extra provider calls; `tracemalloc` peak `3,896.6 KiB`.

---

## Repository Structure

```text
ModelMesh/
├── app/
│   ├── main.py              # FastAPI app, lifespan, probes, limits, chat & playground routes
│   ├── config.py            # Dotenv loading, credential normalization, production validation
│   ├── auth.py              # Admin/gateway auth isolation & unproxied localhost dev bypass
│   ├── admin.py             # /admin/v1/* control-plane APIs
│   ├── schemas.py           # OpenAI-compatible Pydantic v2 models
│   ├── errors.py            # Normalized OpenAI error formatting
│   ├── providers/           # BaseProvider, MockProvider, GeminiProvider, OpenRouterProvider, Registry
│   ├── routing/             # RouterEngine, TaskClassifier, RoutingPolicy, TelemetryProfiler
│   ├── reliability/         # ReliabilityExecutor, RetryPolicy, CircuitBreaker, FallbackManager
│   ├── storage/             # SQLite WAL persistence, quotas, telemetry logs, migrations & backup CLI
│   ├── cache/               # Bounded tenant-isolated ExactResponseCache
│   ├── telemetry/           # Pricing table, Prometheus metrics registry, redacted JSON logging
│   └── static/dashboard/    # Prebuilt offline React + Vite SPA assets
├── dashboard/               # Dashboard React + Vite + TypeScript source
├── benchmarks/              # Offline benchmark (run.py) & concurrency verification (load_verify.py)
├── docs/                    # DEPLOYMENT.md & PHASES.md
├── tests/                   # 291 offline unit, reliability, integration, security & SDK tests
├── Dockerfile               # Optional non-root Python 3.13 container image
└── .github/workflows/ci.yml # Automated pytest & hygiene CI workflow
```

---

## Optional Frontend Rebuild

Prebuilt static assets are already included in `app/static/dashboard/`. To edit and rebuild the UI:

```powershell
cd dashboard
npm install
npm run build
```

---

## Known Limitations & Post-v1 Roadmap

- **Live External API Smoke Verification:** `GeminiProvider` and `OpenRouterProvider` adapters are verified offline against mocked HTTPX transports; live upstream calls require user-supplied API keys and are excluded from automated offline tests and CI.
- **Single-Node Scope:** SQLite WAL persistence, in-process Prometheus `/metrics`, `CircuitBreakerRegistry`, and `ExactResponseCache` assume a single-worker (`--workers 1`) instance.
- **Post-v1 Candidates:** Distributed Redis/PostgreSQL state, semantic similarity caching, tool/function calling, and multimodal inputs.
