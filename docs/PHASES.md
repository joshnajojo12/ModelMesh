# ModelMesh Development Phases

## P0 — Foundation and configuration (Implemented)
- Application configuration with python-dotenv
- Request/response schemas (Pydantic v2)
- Error definitions and OpenAI-style error formatting
- Basic FastAPI application setup
- Health endpoint
- Project structure and initial tests

## P1 — Provider interface, mock provider and chat API (Implemented)
- Abstract Provider base class (ABC)
- MockProvider implementation with configurable latency/error rate
- Provider registry with model resolution
- OpenAI-compatible chat completions endpoint (/v1/chat/completions)
- Models listing endpoint (/v1/models)
- Standardized error handling
- OpenAI SDK compatibility test

## P2 — Streaming (SSE) (Implemented)
- Server-Sent Events support for streaming responses
- AsyncGenerator-based streaming in Provider interface
- Stream handler in chat endpoint

## P3 — Authentication and API key management (Implemented)
- API key validation middleware and route dependency
- SHA-256 hashed virtual API keys with constant-time comparison
- Development key generation in dev mode

## P4 — Gemini adapter (Implemented, mocked tests; live API verification pending)
- Google Gemini provider implementation (non-streaming and streaming)
- Model mapping for Gemini models
- Authentication and error status normalization

## P5 — OpenRouter adapter and model catalogue (Implemented, mocked tests; live API verification pending)
- OpenRouter provider implementation (non-streaming and streaming)
- Dynamic model catalogue with TTL caching and concurrency lock
- Direct namespaced model resolution (`openrouter:<id>`)

## P6 — Intelligent rule-based routing (Implemented)
- Typed `RoutingStrategy` (`task_aware`, `priority`, `default`, `capability`)
- Deterministic keyword-based `TaskClassifier`
- `ModelCapability` filtering and non-mutating model propagation

## P7 — Core Gateway Stabilization and Reliability Completion (Current Phase — Implemented)
- Single authoritative `ReliabilityExecutor` path (no duplicate retries or duplicate fallback execution)
- Bounded retries with `Retry-After` support and monotonic deadline enforcement
- Monotonic circuit breakers with concurrency-safe `HALF_OPEN` probe slots and cancellation release
- Deduplicated fallback with `ALLOW_MOCK_FALLBACK=false` safeguard
- Streaming reliability integration (`execute_streaming`) with pre-commit retry/fallback, mid-stream SSE error events without `[DONE]`, and upstream cleanup on disconnect/cancellation
- Provider HTTP client lifecycle cleanup via FastAPI `lifespan`
- Complete auth failure-path, routing, provider mocked integration, and OpenAI SDK ASGI regression tests

---

## Consolidated Future Roadmap (Planned)

### P8 — API Management and Traffic Control (Current Phase — Implemented)
- SQLite persistence (`sqlite3` with WAL mode, `busy_timeout`, `BEGIN IMMEDIATE` transactions)
- Persistent gateway API-key lifecycle (create, list, inspect, update, revoke, atomic rotate, expiration, metadata)
- Separate fail-closed administrative authentication (`ADMIN_API_KEY`, constant-time verification)
- Administrative API endpoints under `/admin/v1/api-keys`
- Gateway authentication precedence (persistent SQLite keys before env/file/dev compatibility keys)
- Atomic per-key `requests_per_minute`, `tokens_per_minute`, `daily_token_limit`, and `monthly_token_limit` enforcement with UTC windows and HTTP 429 `Retry-After`
- Pre-execution token reservation and post-execution reconciliation (estimated vs. provider-reported usage, failure/cancellation retention)

### P9 — Usage, Cost and Observability (Current Phase — Implemented)
- SQLite `request_logs` and `provider_attempts` telemetry separating logical requests from retries/fallbacks
- Configurable model pricing table (`app/telemetry/pricing.py`) with JSON/file overrides and explicit `unknown_pricing` / `unknown_usage` / `unknown_split` / `mock_zero` semantics
- Streaming TTFT measurement and streaming usage extraction (Gemini `usageMetadata`, OpenRouter `usage` chunks) with estimated fallback
- `X-Request-ID` sanitization/propagation and secret/prompt-safe structured JSON logging
- In-process metrics collector and Prometheus `/metrics` exposition (`text/plain; version=0.0.4`), plus circuit-breaker visibility in `/health`
- Fail-closed admin analytics endpoints (`/admin/v1/usage/summary`, `/admin/v1/usage/keys/{key_id}`, `/admin/v1/requests`)
- Lightweight repeatable offline CLI benchmark runner (`python -m benchmarks.run`)

### P10 — Intelligent Routing and Optimization (Current Phase — Implemented)
- Public `Provider.is_configured()` and `get_capabilities()` metadata contract (eliminating private attribute access)
- Multi-signal deterministic routing strategies: `cheapest`, `fastest`, `reliable`, `balanced`, `task_aware`, `priority`, `capability`, `default`, `explicit`, plus `auto:<strategy>` aliases
- Bounded SQLite telemetry profiler (`app/routing/profiler.py`) with short-TTL cache and cold-start smoothing (`ROUTING_MIN_SAMPLES`)
- Context-window, streaming, parameter, and live circuit-breaker filtering; honest unknown-pricing penalties; strict `MockProvider` isolation
- Explainable `RoutingDecision` (`score_breakdown`, `fallback_candidates`, `filtered_out`) and `X-ModelMesh-*` diagnostic headers
- Isolated bounded LRU+TTL exact-response cache (`app/cache/exact.py`) with strict per-key isolation, bypass rules, and zero fake provider cost on hits
- Admin routing/cache endpoints (`/admin/v1/routing/profiles`, `/admin/v1/routing/explain`, `/admin/v1/cache/stats`, `/admin/v1/cache/invalidate`) and Prometheus cache/routing counters

### P11 — Developer Dashboard and Playground (Current Phase — Implemented)
- Self-hosted Developer Control Plane Dashboard SPA (`dashboard/` built with React + Vite + TypeScript into `app/static/dashboard/`) served offline by FastAPI at `/dashboard` (controlled by `DASHBOARD_ENABLED`, default `true`)
- Runtime `ADMIN_API_KEY` prompt stored only in `sessionStorage` with fail-closed `401`/`503` handling and zero secrets/CDNs in static assets
- Seven live dashboard sections: Overview (KPIs + SVG time-series + circuit breakers), API Keys (create/edit/rotate/revoke + one-time key display), Providers & Models (capabilities + pricing catalogue), Usage & Cost (provider/model breakdowns + per-key UTC quota bars), Request Logs (filters + pagination + expandable `provider_attempts`), Routing & Reliability (policy view + dry-run explain + cache stats/invalidation + telemetry profiles), and Interactive Playground (streaming SSE & JSON + Telemetry & Routing Inspector)
- Fail-closed admin control-plane endpoints: `/admin/v1/overview`, `/admin/v1/providers`, `/admin/v1/routing/config`, and `/admin/v1/playground/chat`

### P12 — Production Readiness and Final Audit (Completed — v1.0)
- `APP_ENV=development|staging|production` mode with fail-fast startup validation (`validate_production_config()`) rejecting insecure dev defaults (`DEV_MODE=true`, `REQUIRE_AUTH=false`, missing/weak admin secrets, `ALLOW_MOCK_FALLBACK=true`, unapproved `ROUTING_ALLOW_MOCK=true`, wildcard CORS)
- Liveness (`GET /health`) and readiness (`GET /ready`) probes verifying SQLite connectivity, schema version, and configured provider availability
- Pure-ASGI `RequestBodySizeMiddleware` (`MAX_REQUEST_BODY_BYTES` -> OpenAI-compatible `413`), non-blocking `_ConcurrencyGuard` (`MAX_CONCURRENT_REQUESTS` across JSON & streaming lifetimes -> `503` + `Retry-After`), `CORSMiddleware` allowlist (`ALLOWED_ORIGINS`), security response headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Cache-Control: no-store`), and hardened `lifespan` WAL checkpoint teardown
- SQLite `schema_migrations` (`v1`–`v4`) deterministic idempotent migration tracking and online WAL-safe backup utility (`python -m app.storage.sqlite backup <dest>`)
- Optional non-root Python 3.13 `Dockerfile` + `.dockerignore`, GitHub Actions CI (`.github/workflows/ci.yml`), offline load/concurrency verification (`python -m benchmarks.load_verify`), operational deployment runbook (`docs/DEPLOYMENT.md`), and comprehensive final audit

### Post-v1.0 Candidates
- Semantic caching and distributed caching
- PostgreSQL migration when justified
- Advanced quality evaluation platform
- Additional providers, tool calling, multimodal support, and distributed deployment
