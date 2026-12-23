# ModelMesh

OpenAI-compatible, single-node multi-provider LLM gateway written in Python (FastAPI, Pydantic v2, HTTPX, SQLite). ModelMesh provides a unified `/v1/chat/completions` and `/v1/models` API with persistent gateway API keys, atomic rate limits and token quotas, deterministic multi-signal routing, retries/circuit-breakers/fallback, bounded exact-response caching, Prometheus telemetry, and a self-hosted Developer Dashboard & Playground.

## Architecture Overview

```text
OpenAI SDK / HTTP Client
         |
         v
+-----------------------------------------------------------------------+
| ObservabilityMiddleware (X-Request-ID, Security Headers, JSON Logs)   |
|  -> RequestBodySizeMiddleware (MAX_REQUEST_BODY_BYTES -> 413)         |
|  -> CORSMiddleware (explicit ALLOWED_ORIGINS allowlist)               |
|  -> AuthMiddleware (Fail-closed ADMIN_API_KEY vs Gateway Keys)        |
+-----------------------------------------------------------------------+
         |                                      |
         v (/v1/chat/completions)               v (/admin/v1/* & /dashboard)
+----------------------------------+   +--------------------------------+
| 1. Concurrency Guard (503 limit) |   | Control Plane & SPA Dashboard  |
| 2. SQLite Atomic Quota Reserve   |   |  - Overview, Keys, Usage/Cost  |
| 3. ExactResponseCache (Per-Key)  |   |  - Logs, Routing, Playground   |
| 4. RouterEngine (Multi-Signal)   |   +--------------------------------+
| 5. ReliabilityExecutor           |
|    - Retries, Deadlines, Breakers|
|    - Deduplicated Fallback       |
+----------------------------------+
         |
         +--> MockProvider (Offline/Dev)
         +--> GeminiProvider (Google Generative AI)
         +--> OpenRouterProvider (OpenRouter Catalogue & SSE)
```

## Core Engineering Highlights (v1.0 — P0–P12)
- **OpenAI SDK Drop-In Compatibility:** Non-streaming JSON and SSE streaming (`stream=true`) verified with the official `openai` Python SDK (`AsyncOpenAI` / `OpenAI`).
- **Multi-Provider Abstraction:** `MockProvider`, `GeminiProvider` (REST + SSE translation + `usageMetadata`), and `OpenRouterProvider` (dynamic `/models` TTL catalogue + namespaced routing).
- **Persistent API Management & Atomic Quotas (`P8`):** SQLite WAL + `BEGIN IMMEDIATE` transactions with SHA-256 key hashing, one-time secret display, rotation/revocation/expiration, separate fail-closed `ADMIN_API_KEY`, atomic RPM/TPM/daily/monthly windows, and pre-execution token reservation/reconciliation.
- **Usage, Cost & Observability (`P9`):** Separated `request_logs` and `provider_attempts` telemetry, configurable pricing table with honest `unknown_pricing` handling, streaming TTFT, secret-safe JSON logs, `X-Request-ID`, Prometheus `/metrics`, and offline CLI benchmark runner (`python -m benchmarks.run`).
- **Multi-Signal Routing & Isolated Exact Cache (`P10`):** Deterministic `cheapest`, `fastest`, `reliable`, `balanced`, `task_aware`, `priority`, `capability`, `default` strategies (`auto:<strategy>` aliases), bounded SQLite `TelemetryProfiler`, live circuit-breaker/context filtering, strict `MockProvider` isolation, and bounded TTL+LRU per-key `ExactResponseCache`.
- **Self-Hosted Control Plane & Playground (`P11`):** Offline-capable React + Vite + TypeScript SPA served at `/dashboard` (zero CDNs, `sessionStorage` admin token) covering Overview, API Keys, Providers & Models, Usage & Cost, Request Logs, Routing & Reliability (dry-run Explain + cache invalidation), and live SSE Playground.
- **Production Hardening (`P12`):** Fail-fast `APP_ENV=production` config checks, public `/health` & `/ready` probes, body-size (`413`) and concurrency (`503`) guards, security headers, idempotent SQLite `schema_migrations` (`v1`–`v4`) + WAL online backup, optional non-root `Dockerfile`, and GitHub Actions CI.

## Quick Start (PowerShell)

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run local development server
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8080

# 3. Run full offline test suite
.\.venv\Scripts\python.exe -m pytest -q --tb=short

# 4. Run offline concurrency, quota atomicity & memory verification
.\.venv\Scripts\python.exe -m benchmarks.load_verify
```

## Test with OpenAI SDK (Non-Streaming)

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="anything")
print(client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Hello"}]) )
```

## Test with OpenAI SDK (Streaming)

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="anything")

stream = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello world"}],
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

## Authentication (P3)

ModelMesh uses virtual API keys to authenticate clients. These are gateway API keys (for clients calling ModelMesh), NOT provider API keys.

### With authentication disabled (default, `REQUIRE_AUTH=false`)
All endpoints work without authentication.

### With authentication enabled (`REQUIRE_AUTH=true`)
- `/health` - Public, no auth required
- `/dev/api-key` - Public, returns dev API key for local testing
- `/v1/models` - Requires `Authorization: Bearer <key>`
- `/v1/chat/completions` - Requires `Authorization: Bearer <key>`

### Getting a dev API key
When `DEV_MODE=true` and no keys are configured, a dev key is auto-generated:

```bash
# Get the dev key
curl http://localhost:8080/dev/api-key
# {"api_key": "mm-abc123...", "prefix": "Bearer "}

# Use it with curl
curl -H "Authorization: Bearer mm-abc123..." \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Hello"}]}' \
  http://localhost:8080/v1/chat/completions
```

### Using with OpenAI SDK (with auth)

```python
from openai import OpenAI

# Get the dev key from /dev/api-key or set MODELMESH_API_KEYS in .env
DEV_KEY = "mm-your-generated-key"

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key=DEV_KEY
)

# Non-streaming
response = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello"}]
)

# Streaming
stream = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello world"}],
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Configuring production keys
Set `MODELMESH_API_KEYS` in your `.env` file (comma-separated):
```env
REQUIRE_AUTH=true
MODELMESH_API_KEYS=mm-key1...,mm-key2...
```

Or use a file with pre-hashed keys (one per line):
```env
REQUIRE_AUTH=true
API_KEYS_FILE=/etc/modelmesh/api_keys.txt
```

## Gemini Integration (P4)

ModelMesh supports Google's Gemini models through the Generative AI API.

### Configuration

Set your Gemini API key in `.env`:

```env
# Required for Gemini
GEMINI_API_KEY=your-google-api-key

# Default model (optional, defaults to gemini-1.5-flash)
GEMINI_DEFAULT_MODEL=gemini-1.5-flash

# Timeout in seconds (optional, defaults to 30)
GEMINI_TIMEOUT_SECONDS=30.0
```

Get an API key from: https://makersuite.google.com/app/apikey

### Using Gemini Models

Select a Gemini model in your chat request:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-1.5-flash",
    "messages": [{"role": "user", "content": "Hello, Gemini!"}]
  }'
```

Or with OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="anything"  # or your ModelMesh gateway key if auth enabled
)

response = client.chat.completions.create(
    model="gemini-1.5-flash",
    messages=[{"role": "user", "content": "Hello, Gemini!"}]
)
print(response.choices[0].message.content)
```

### Streaming with Gemini

```python
stream = client.chat.completions.create(
    model="gemini-1.5-flash",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Supported Gemini Models

| Model | Use Case |
|-------|----------|
| `gemini-1.5-flash` | Fast, cost-effective (default) |
| `gemini-1.5-pro` | More capable, complex tasks |
| `gemini-2.0-flash-exp` | Experimental, faster |
| `gemini-2.0-flash-thinking-exp` | Experimental, reasoning mode |

### Features Supported

- [x] Non-streaming chat completions
- [x] Streaming chat completions (SSE)
- [x] System instructions
- [x] Conversation history
- [x] Temperature, top_p, max_tokens
- [x] Error handling (auth, rate limit, timeout, etc.)

### Features Not Yet Supported

- [ ] Tool calling / function calling
- [ ] Multi-modal inputs (images, audio)
- [ ] Cached content
- [ ] Fine-tuned models

## OpenRouter Integration (P5)

ModelMesh supports OpenRouter's model catalogue, providing access to hundreds of models through a single API.

### Configuration

Set your OpenRouter API key in `.env`:

```env
# Required for OpenRouter
OPENROUTER_API_KEY=your-openrouter-api-key

# Optional: Base URL (defaults to https://openrouter.ai/api/v1)
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1

# Optional: Default model namespace (defaults to openrouter:auto)
OPENROUTER_DEFAULT_MODEL=openrouter:auto

# Optional: Timeout in seconds (defaults to 30)
OPENROUTER_TIMEOUT_SECONDS=30.0

# Optional: Model catalogue cache TTL in seconds (defaults to 3600)
OPENROUTER_CATALOG_CACHE_TTL_SECONDS=3600.0
```

Get an API key from: https://openrouter.ai/keys

### Using OpenRouter Models

OpenRouter models are accessed through the `openrouter:` namespace prefix:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openrouter:anthropic/claude-3-haiku",
    "messages": [{"role": "user", "content": "Hello, OpenRouter!"}]
  }'
```

Or with OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="anything"  # or your ModelMesh gateway key if auth enabled
)

response = client.chat.completions.create(
    model="openrouter:anthropic/claude-3-haiku",
    messages=[{"role": "user", "content": "Hello, OpenRouter!"}]
)
print(response.choices[0].message.content)
```

### Model Namespace

All OpenRouter models are exposed with the `openrouter:` prefix:

- `openrouter:anthropic/claude-3-haiku`
- `openrouter:google/gemini-pro`
- `openrouter:meta-llama/llama-3-70b-instruct`
- `openrouter:mistralai/mixtral-8x7b-instruct`

The prefix is stripped when sending requests to OpenRouter's API.

### Dynamic Model Catalogue

OpenRouter models are fetched dynamically from OpenRouter's `/models` endpoint and cached. The catalogue includes:

- Model ID and name
- Context length
- Supported parameters
- Pricing information
- Architecture details
- Input/output modalities

List available models:

```bash
curl http://localhost:8080/v1/models
```

### Streaming with OpenRouter

```python
stream = client.chat.completions.create(
    model="openrouter:anthropic/claude-3-haiku",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Features Supported

- [x] Non-streaming chat completions
- [x] Streaming chat completions (SSE)
- [x] Dynamic model catalogue with caching
- [x] Temperature, top_p, max_tokens
- [x] Error handling (auth, rate limit, timeout, insufficient credits, etc.)
- [x] Usage metadata preservation

### Features Not Yet Supported

- [ ] Tool calling / function calling
- [ ] Multi-modal inputs (images, audio)
- [ ] Cost-aware routing
- [ ] Automatic model fallback

## Intelligent Routing (P6)

ModelMesh supports intelligent rule-based routing when `model="auto"` is requested.

### Configuration

Configure routing behavior in `.env`:

```env
# Routing strategy: default | priority | capability | task_aware (default)
ROUTING_STRATEGY=task_aware

# Default provider for auto routing (used as fallback)
ROUTING_DEFAULT_PROVIDER=mock

# Provider priorities (comma-separated key=value pairs, lower = higher priority)
ROUTING_PROVIDER_PRIORITIES=openrouter=10,gemini=20,mock=100

# Task category to provider mapping (comma-separated key=value pairs)
ROUTING_TASK_MAPPING=coding=openrouter,reasoning=openrouter,summarization=gemini,general_chat=mock
```

### How Auto Routing Works

When `model="auto"` is requested, the router:

1. **Classifies the task** based on message content (coding, reasoning, summarization, general_chat)
2. **Checks task mapping** - if a task category maps to an available provider, use it
3. **Falls back to priority** - selects highest priority available provider
4. **Uses default provider** - configured `ROUTING_DEFAULT_PROVIDER` as final fallback

### Task Classification

The classifier uses simple keyword matching on user messages:

| Category | Keywords |
|----------|----------|
| `coding` | code, function, class, debug, python, api, database, test, refactor |
| `reasoning` | reason, logic, deduce, analyze, step by step, explain why, hypothesis |
| `summarization` | summarize, summary, tl;dr, key points, abstract, recap |
| `general_chat` | Default fallback |

### Explicit Model Selection

Explicit model selection is **always preserved**:

```bash
# These work exactly as before - no routing applied
curl -d '{"model": "gemini-1.5-flash", "messages": [...]}'
curl -d '{"model": "openrouter:anthropic/claude-3-haiku", "messages": [...]}'
curl -d '{"model": "mock-1", "messages": [...]}'
```

### Routing Decision Transparency

Each auto-routed request returns a structured routing decision (available in logs):

```json
{
  "requested_model": "auto",
  "selected_provider": "openrouter",
  "selected_model": "openrouter:anthropic/claude-3-haiku",
  "routing_strategy": "auto",
  "matched_rule": "task_category:coding",
  "reason": "Task classified as 'coding' (confidence: 0.80)",
  "task_category": "coding"
}
```

### Provider Availability

Providers must be configured with valid API keys to be available for routing:

- Mock: Always available (no API key needed)
- Gemini: Requires `GEMINI_API_KEY`
- OpenRouter: Requires `OPENROUTER_API_KEY`

Unconfigured providers are skipped during routing.

### Examples

```bash
# Auto route with task classification
curl -d '{"model": "auto", "messages": [{"role": "user", "content": "Write a Python function to sort a list"}]}'

# Explicit model selection (bypasses routing)
curl -d '{"model": "gemini-1.5-pro", "messages": [...]}'

# With authentication
curl -H "Authorization: Bearer mm-your-key" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Summarize this article"}]}'
```

### Limitations

- Task classification is keyword-based, not semantic
- No cost-aware routing (future phase)
- No LLM-based routing

## Reliability & Automatic Fallback (P7)

ModelMesh P7 adds resilience to provider failures through automatic retries, circuit breakers, and intelligent fallback.

### Retry Mechanism

Automatic retries with exponential backoff for transient failures:

```env
# Retry configuration
RELIABILITY_ENABLED=true
MAX_RETRY_ATTEMPTS=3
INITIAL_RETRY_DELAY_SECONDS=0.5
MAX_RETRY_DELAY_SECONDS=10.0
RETRY_JITTER=0.2
```

**Retried errors:**
- HTTP 429 (rate limited)
- HTTP 502, 503, 504 (server errors)
- Network errors and connection timeouts
- Respects `Retry-After` headers from providers

**Never retried:**
- Authentication errors (401)
- Invalid requests (400)
- Not found / unsupported models (404)
- Permission errors (403)

### Circuit Breaker

Per-provider circuit breakers prevent cascading failures:

```env
# Circuit breaker configuration
CIRCUIT_BREAKER_FAILURE_THRESHOLD=5
CIRCUIT_BREAKER_RECOVERY_SECONDS=30.0
CIRCUIT_BREAKER_HALF_OPEN_PROBES=3
```

**States:**
- **CLOSED** (normal): Requests pass through, failures counted
- **OPEN** (blocked): Too many failures, requests fail fast
- **HALF_OPEN** (testing): Limited probe requests allowed

Client errors (4xx) don't count as provider failures.

### Automatic Fallback

When a provider fails, ModelMesh can automatically try eligible alternative providers:

```env
# Fallback configuration
MAX_FALLBACK_ATTEMPTS=3
FALLBACK_ON_EXPLICIT=false
ALLOW_MOCK_FALLBACK=false
```

**Behavior:**
- Integrates with P6 routing engine for ordered, deduplicated alternative selection
- Skips providers whose circuit breaker is OPEN without calling them
- Preserves explicit model selection by default (`FALLBACK_ON_EXPLICIT=false`)
- Never falls back silently from real providers (`gemini`/`openrouter`) to `mock` unless `ALLOW_MOCK_FALLBACK=true`
- No fallback for authentication errors or non-retryable errors

**Enable fallback for explicit models:**
```env
FALLBACK_ON_EXPLICIT=true
```

### Retry, Circuit Breaker & Deadline Semantics

- **Retries (`MAX_RETRY_ATTEMPTS`):** Total attempts per provider target (default `3` = 1 initial attempt + up to 2 retries). Respects `Retry-After` headers within remaining deadline budget.
- **Circuit Breakers:** Track exhausted logical provider executions using monotonic time (`time.monotonic()`). Client/validation errors and request cancellations do not trip breakers. `HALF_OPEN` recovery probes are concurrency-bounded and released if cancelled.
- **Request Deadlines (`REQUEST_DEADLINE_SECONDS`):** Enforced across routing, attempts, retries, backoff sleeps, and fallbacks via `asyncio.wait_for`. Returns `504` when exceeded.
- **Streaming Reliability:** Retries and fallback happen **only before the first chunk** is obtained (prior to committing HTTP 200 SSE headers). After output begins, ModelMesh never switches providers; mid-stream failures emit an SSE error payload without `data: [DONE]`, and client disconnects close upstream streams cleanly without penalizing circuit breakers.

### Verification Notes

- Automated tests exercise `MockProvider`, FastAPI endpoints, `AuthMiddleware`, SQLite key management & quotas, routing, reliability, and `AsyncOpenAI` SDK compatibility offline.
- `GeminiProvider` and `OpenRouterProvider` are verified end-to-end against mocked `httpx` transports; live external API verification requires valid provider credentials and is not run in automated tests.

## Persistent API Management & Traffic Control (P8)

ModelMesh stores persistent virtual gateway keys and per-key rate/quota counters in SQLite (`DATABASE_PATH`, default `data/modelmesh.db`, using WAL mode and `BEGIN IMMEDIATE` transactions).

### Separate Administrative Authentication

Configure an administrative secret in `.env` (leave empty to keep `/admin/v1/*` fail-closed):

```env
ADMIN_API_KEY=your-separate-admin-secret
DATABASE_PATH=data/modelmesh.db
```

- `/admin/v1/api-keys*` **always** enforces `ADMIN_API_KEY` (even when `REQUIRE_AUTH=false`), failing closed (`503`) if unset.
- Ordinary gateway API keys cannot access `/admin/*`, and `ADMIN_API_KEY` cannot authenticate `/v1/*` gateway requests.

### Administrative API-Key Endpoints

- `POST /admin/v1/api-keys` — Create key with optional `expires_at`, `metadata`, and finite limits (`requests_per_minute`, `tokens_per_minute`, `daily_token_limit`, `monthly_token_limit`). Returns the raw key **once**; only a SHA-256 hash is persisted.
- `GET /admin/v1/api-keys` & `GET /admin/v1/api-keys/{key_id}` — Inspect metadata and limits (never exposes raw keys or hashes).
- `PATCH /admin/v1/api-keys/{key_id}` — Update name, expiration, limits, or metadata.
- `POST /admin/v1/api-keys/{key_id}/revoke` — Immediately revoke a key.
- `POST /admin/v1/api-keys/{key_id}/rotate` — Atomically revoke the old key and issue a new key once (preserving limits/metadata).

### Gateway Auth Precedence, Rate Limits & Token Accounting

- **Precedence:** On `/v1/*`, ModelMesh rejects `ADMIN_API_KEY`, checks persistent SQLite keys first (rejecting revoked/expired keys with `401`), and falls back to `MODELMESH_API_KEYS` / `API_KEYS_FILE` / `DEV_API_KEY` compatibility hashes.
- **UTC Windows:** `requests_per_minute` and `tokens_per_minute` reset at UTC minute boundaries (`:00`); `daily_token_limit` resets at `00:00Z`; `monthly_token_limit` resets on the 1st of the next UTC month. Rejections return HTTP `429` (`rate_limit_exceeded` or `quota_exceeded`) with `Retry-After` before any routing or provider call executes.
- **Token Reservation & Reconciliation:** Before execution, ModelMesh atomically reserves `prompt_estimate + (max_tokens or DEFAULT_RESERVED_COMPLETION_TOKENS)` once per logical request (retries and fallback do not double-count). Non-streaming completions reconcile to provider-reported `usage.total_tokens`; streaming completions reconcile to prompt + streamed character estimate; failed or cancelled requests retain the reservation (`failed_retained` / `cancelled_retained`) to prevent quota-bypass abuse.
- **SQLite Scope:** Suitable for single-node local or single-instance deployments; multi-node distributed deployments are deferred to post-v1.

## Usage, Cost Tracking, Observability & Benchmarking (P9)

### Usage & Cost Accounting Semantics
- **Logical vs. Attempt Telemetry:** Each `/v1/chat/completions` call persists one logical row in `request_logs` (`latency_ms`, `ttft_ms`, `retry_count`, `fallback_used`, `outcome`) and one row per upstream attempt in `provider_attempts`.
- **Token Usage Sources:** `provider_reported` (from upstream `usage` / Gemini `usageMetadata` in JSON or streaming responses), `estimated` (deterministic character-based fallback for streams lacking upstream usage), or `unknown` (failed/timed-out/cancelled requests—never assumed zero).
- **Pricing & Cost Sources:** Reference USD per-1M pricing is defined in `app/telemetry/pricing.py` and overridable via `MODEL_PRICING_JSON` or `MODEL_PRICING_FILE`. Cost states are tracked explicitly as `calculated`, `estimated_usage`, `mock_zero`, `unknown_pricing` (`null` cost for unconfigured real models), `unknown_usage`, or `unknown_split`.

### Correlation IDs, Structured Logging & Prometheus Metrics
- **Correlation IDs:** `ObservabilityMiddleware` propagates valid incoming `X-Request-ID` headers (max 64 safe chars) or generates `req-<hex>`, returning `X-Request-ID` on every JSON, SSE, and error response.
- **Structured JSON Logging (`LOG_FORMAT=json`):** Emits request/completion telemetry JSON without logging `Authorization` headers, raw keys, or user prompts.
- **Prometheus `/metrics` & `/health`:** `GET /metrics` exposes `text/plain; version=0.0.4` counters/histograms (requests, attempts, retries, fallbacks, rejections, tokens, cost, latency, TTFT, and per-provider circuit-breaker states). Public by default (`METRICS_PUBLIC=true`), or protected by `ADMIN_API_KEY` when `METRICS_PUBLIC=false`. `GET /health` includes `circuit_breakers` state summaries.

### Administrative Analytics Endpoints (Fail-Closed `ADMIN_API_KEY`)
- `GET /admin/v1/usage/summary` — Aggregated usage, cost, latency, and retry/fallback rates with optional `start`, `end`, `key_id`, `provider`, and `model` filters and `by_provider`/`by_model`/`by_key` breakdowns.
- `GET /admin/v1/usage/keys/{key_id}` — Per-key usage, cost summary, and live UTC minute/day/month quota consumption and remaining limits.
- `GET /admin/v1/requests` — Paginated `request_logs` (`limit`, `offset`, `include_attempts=true/false`), excluding prompts and raw credentials.

### Offline CLI Benchmark Runner

Run deterministic offline benchmarks against the in-process FastAPI app (`MockProvider` + temporary SQLite DB, zero external network calls):

```powershell
.\.venv\Scripts\python.exe -m benchmarks.run
.\.venv\Scripts\python.exe -m benchmarks.run --requests 30 --concurrency 4 --with-fallback --output benchmarks/reports/latest.benchmark.json
```

Use `--live --base-url <url>` only when intentionally benchmarking a running server with `GATEWAY_API_KEY` set.

## Intelligent Multi-Signal Routing & Exact-Response Cache (P10)

### Multi-Signal Routing Strategies & `auto:<strategy>` Aliases
- Supported strategies (`ROUTING_STRATEGY` or per-request `model="auto:<strategy>"`): `task_aware`, `cheapest`, `fastest`, `reliable`, `balanced`, `priority`, `capability`, `default`.
- **Pipeline:** Classifies task -> filters configured (`is_configured()`), context-window, streaming, and parameter-compatible models -> excludes `OPEN` circuit breakers (preferring `CLOSED` over `HALF_OPEN`) -> scores deterministically using P9 pricing (`unknown_pricing` penalized conservatively, never treated as `$0.00`), bounded SQLite telemetry (`TelemetryProfiler` with `ROUTING_MIN_SAMPLES` cold-start smoothing), live breaker health, and task suitability -> breaks ties deterministically.
- **Mock Isolation:** `MockProvider` is never selected by automatic strategies when any real provider is configured (if all real providers are `OPEN` or incompatible, `503` is returned). Automatic routing to `MockProvider` occurs only when zero real providers are configured and `ROUTING_ALLOW_MOCK=true`, or when explicitly requested (`model="mock-1"`).

### Isolated Exact-Response Cache
- Configured via `CACHE_ENABLED` (default `false`), `CACHE_TTL_SECONDS` (`300`), `CACHE_MAX_ENTRIES` (`512`), and `CACHE_ALLOW_NON_ZERO_TEMP` (`false`).
- **Strict Per-Key Isolation:** Every cache key hashes the authenticated caller scope (`key:<id>` / `compat:<hash>` / `dev:unauthenticated`) plus canonical request parameters so responses never leak across API keys.
- **Eligibility & Bypass:** Skips caching on `stream=true`, `temperature > 0` (unless `CACHE_ALLOW_NON_ZERO_TEMP=true`), `Cache-Control: no-store` / `no-cache`, or `X-ModelMesh-Cache: bypass`.
- **Quota & Cost Semantics:** P8 auth and RPM checks always run before serving a cache hit; token reservations are reconciled to `0` upstream tokens (`cost_source="cache_hit"`, `$0.00`), `0` `provider_attempts` are recorded, and `X-ModelMesh-Cache: HIT` is returned.

### Diagnostic Headers & Admin Inspection Endpoints
- Response headers (`EXPOSE_ROUTING_HEADERS=true`): `X-ModelMesh-Provider`, `X-ModelMesh-Model`, `X-ModelMesh-Routing-Strategy`, `X-ModelMesh-Cache` (`HIT` | `MISS` | `BYPASS`).
- Fail-closed `/admin/v1/` endpoints (`ADMIN_API_KEY`):
  - `GET /admin/v1/routing/profiles` — Candidate capabilities, pricing status, live breaker states, and blended telemetry.
  - `POST /admin/v1/routing/explain` — Dry-run `RoutingDecision`, candidate scores, and filtered-out reasons without invoking providers.
  - `GET /admin/v1/cache/stats` & `POST /admin/v1/cache/invalidate` — Cache telemetry and full or `key_id`/`model`-scoped invalidation.

## Developer Dashboard & Interactive Playground (P11)

ModelMesh includes a self-hosted Developer Control Plane Dashboard served directly by FastAPI at `/dashboard` (when `DASHBOARD_ENABLED=true`, with zero external CDN dependencies).

### Accessing & Authenticating
1. Set `ADMIN_API_KEY=<your-separate-admin-secret>` in `.env`.
2. Start the gateway: `.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload`.
3. Open `http://127.0.0.1:8000/dashboard` and enter your `ADMIN_API_KEY` when prompted. The credential is kept only in browser `sessionStorage` and sent via `Authorization: Bearer ...` to fail-closed `/admin/v1/*` endpoints.

### Dashboard Sections & Control-Plane APIs
- **Overview (`GET /admin/v1/overview`):** KPI cards, SVG request/error/cache-hit time-series chart, provider/breaker status, and recent requests snapshot.
- **API Keys (`/admin/v1/api-keys*`):** Create persistent gateway keys, copy one-time raw secrets, edit limits, rotate atomically, and revoke keys.
- **Providers & Models (`GET /admin/v1/providers`):** Configured/health/circuit-breaker status and searchable model catalogue with context windows and configured USD pricing (`Unknown` when unpriced).
- **Usage & Cost (`/admin/v1/usage/summary`, `/admin/v1/usage/keys/{key_id}`):** Time-filtered provider/model usage & cost breakdowns plus per-key UTC quota progress bars.
- **Request Logs (`/admin/v1/requests`):** Filterable, paginated logical request history with expandable upstream `provider_attempts` (no prompts or secrets exposed).
- **Routing & Reliability (`GET /admin/v1/routing/config`, `/admin/v1/routing/profiles`, `/admin/v1/routing/explain`, `/admin/v1/cache/*`):** Live routing/reliability/cache policies, historical telemetry profiles, interactive dry-run route explainer, and cache invalidation.
- **Interactive Playground (`POST /admin/v1/playground/chat`):** Non-streaming JSON and SSE streaming completions executed through `RouterEngine` -> `ExactResponseCache` -> `ReliabilityExecutor` with a live Telemetry & Routing Inspector (`request_id`, `routing_decision`, latency/TTFT, tokens, cost, cache status, and retries/fallbacks).

### Rebuilding Frontend Static Assets (Optional)
Prebuilt static assets are checked into `app/static/dashboard/`. To modify and rebuild the React + Vite + TypeScript frontend in `dashboard/`:

```powershell
cd dashboard
npm install
npm run build
```

## Production Hardening, Probes & Deployment (P12)

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for the complete operational runbook (production validation rules, credential generation, Uvicorn single-worker sizing, WAL backup/restore, and optional Docker instructions).

- **`APP_ENV=production` Fail-Fast Validation:** Refuses startup if `DEV_MODE=true`, `REQUIRE_AUTH=false`, `ADMIN_API_KEY` / `ADMIN_API_KEY_HASH` is missing or weak, `ALLOW_MOCK_FALLBACK=true`, `ROUTING_ALLOW_MOCK=true` (unless `PRODUCTION_ALLOW_MOCK=true`), or wildcard `"*"` CORS origins are set without `ALLOW_INSECURE_CORS_WILDCARD=true`. Also disables `/dev/api-key` (`404`).
- **Health & Readiness Probes:** `GET /health` (liveness + breaker summary) and `GET /ready` (verifies SQLite health, `schema_migrations` version, and configured provider availability).
- **Limits & Security Headers:** `MAX_REQUEST_BODY_BYTES` (`413`), `MAX_CONCURRENT_REQUESTS` non-blocking guard across JSON & streaming responses (`503` + `Retry-After`), explicit `ALLOWED_ORIGINS` CORS allowlist, and `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store` headers.
- **SQLite Schema Versioning & Online Backup:** Deterministic migrations recorded in `schema_migrations`, graceful WAL checkpointing on shutdown, and `.\.venv\Scripts\python.exe -m app.storage.sqlite backup <dest>`.
- **CI & Optional Containerization:** Automated GitHub Actions workflow in `.github/workflows/ci.yml` and optional non-root Python 3.13 `Dockerfile`.

### Offline Load & Concurrency Verification (`python -m benchmarks.load_verify`)
Measured offline against the in-process FastAPI ASGI app with `MockProvider` (`2ms` simulated latency) and temporary WAL SQLite storage (no external API calls):
- **Atomic Quota Enforcement (`requests_per_minute=15`, 30 concurrent requests):** Exactly `15` HTTP `200`, `15` HTTP `429`, `15` upstream provider calls (`0` rejected requests reached the provider).
- **Mixed JSON + Streaming + Mid-Stream Abort Cleanup:** `15` JSON + `10` full SSE streams + `5` client-aborted SSE streams closed cleanly (`15/15` generators closed, `0` leaked concurrency slots).
- **Concurrent Exact-Cache Throughput:** `25/25` simultaneous cache hits served with `0` extra upstream calls (`1` total call including warm-up).
- **Circuit Breaker Storm Guard:** Exact `15` attempts across threshold `5` x max attempts `3`, with immediate `503` short-circuit on the next request.
- **Memory Footprint:** Observed `tracemalloc` peak `3,896.6 KiB` across the entire concurrent verification run.

### Honest Remaining Limitations & Post-v1 Roadmap
- **External Provider Smoke Tests:** `GeminiProvider` and `OpenRouterProvider` are thoroughly verified against mocked HTTPX transports in automated tests; live API smoke verification requires user-supplied credentials and is excluded from automated offline tests/CI.
- **Single-Node Architecture:** SQLite persistence, in-process Prometheus `/metrics`, `CircuitBreakerRegistry`, and `ExactResponseCache` assume single-worker (`--workers 1`) deployment. Distributed Redis/PostgreSQL state, semantic similarity caching, tool calling, and multimodal inputs are post-v1 candidates.

### Examples

```powershell
# Run hardened production server locally
$env:APP_ENV="production"; $env:DEV_MODE="false"; $env:REQUIRE_AUTH="true"; $env:ROUTING_ALLOW_MOCK="false"; $env:ALLOW_MOCK_FALLBACK="false"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8080 --workers 1

# Run offline benchmark report
.\.venv\Scripts\python.exe -m benchmarks.run --requests 20 --concurrency 4 --with-fallback
```