# ModelMesh Progress

## Done
- P0: Foundation - config, schemas, errors, health endpoint
- P1: Provider abstraction - base class, mock provider, registry, chat endpoint, models endpoint
- P2: Streaming (SSE) - Provider streaming interface, MockProvider streaming, OpenAI-compatible SSE endpoint
- P3: Configuration & Authentication - Centralized config, virtual API keys, normalized errors
- P4: Google Gemini Provider - Full adapter with non-streaming, streaming, error handling (verified with mocked HTTP transports; live API verification pending)
- P5: OpenRouter Provider - Full adapter with non-streaming, streaming, dynamic model catalogue, TTL caching, direct namespaced resolution (verified with mocked HTTP transports; live API verification pending)
- P6: Intelligent Routing - RouterEngine with TaskClassifier, ModelCapability filtering, RoutingDecision
- P7: Core Gateway Stabilization & Reliability Completion - Single-path ReliabilityExecutor, bounded RetryPolicy, monotonic CircuitBreaker, deduplicated FallbackManager (`ALLOW_MOCK_FALLBACK=false`), monotonic deadlines, streaming reliability (`execute_streaming`), FastAPI `lifespan` cleanup
- P8: Persistent API Management & Traffic Control - SQLite store (`sqlite3` + WAL + `BEGIN IMMEDIATE`), persistent API-key lifecycle, separate fail-closed `ADMIN_API_KEY` auth, `/admin/v1/api-keys` endpoints, atomic RPM/TPM/daily/monthly limits & quotas, pre-execution token reservation and reconciliation
- P9: Usage, Cost Tracking, Observability & Lightweight Benchmarking - SQLite `request_logs` & `provider_attempts`, configurable pricing table with honest `unknown_pricing`, streaming TTFT & usage extraction, `X-Request-ID` & structured JSON logging, Prometheus `/metrics`, `/health` circuit breakers, `/admin/v1/usage/*` & `/admin/v1/requests`, offline CLI benchmark runner
- P10: Intelligent Routing & Exact-Cache Optimization - Public `is_configured()`/`get_capabilities()` provider contract, bounded SQLite `TelemetryProfiler` with short-TTL cache and cold-start smoothing, multi-signal strategies (`cheapest`, `fastest`, `reliable`, `balanced`, `task_aware`, `priority`, `capability`, `default`) and `auto:<strategy>` aliases, strict `MockProvider` isolation, context/breaker filtering, isolated bounded LRU+TTL exact-response cache (`app/cache/exact.py`), `X-ModelMesh-*` diagnostic headers, Prometheus cache/routing metrics, and `/admin/v1/routing/*` + `/admin/v1/cache/*` endpoints
- P11: Developer Dashboard & Interactive Playground - React + Vite + TypeScript SPA in `dashboard/` built to `app/static/dashboard/` with zero external CDNs, served by FastAPI at `/dashboard` (`DASHBOARD_ENABLED=true`), runtime `sessionStorage` `ADMIN_API_KEY` auth gate, 7 control-plane sections (Overview with SVG timeseries, API Keys, Providers & Models, Usage & Cost, Request Logs with attempt details, Routing & Reliability with dry-run Explain & cache invalidation, and Interactive Playground with live SSE streaming + Telemetry/Routing Inspector), plus fail-closed `/admin/v1/overview`, `/admin/v1/providers`, `/admin/v1/routing/config`, and `/admin/v1/playground/chat` endpoints
- P12: Production Readiness, Security Hardening, Load Verification & Final Audit - Fail-fast `APP_ENV=production` config validation (`validate_production_config`), `ADMIN_API_KEY_HASH` env loading fix, public `/ready` DB+provider readiness probe, `RequestBodySizeMiddleware` (`413`), non-blocking `_ConcurrencyGuard` across JSON & streaming lifetimes (`503` + `Retry-After`), `CORSMiddleware` allowlist, security headers, hardened `lifespan` teardown + WAL checkpoint, SQLite `schema_migrations` + online `backup_to()`, removed stray `app/_init__.py`, optional non-root `Dockerfile`/`.dockerignore`, `.github/workflows/ci.yml`, `benchmarks/load_verify.py`, and `docs/DEPLOYMENT.md`
- OpenAI Python SDK compatibility verified via in-process ASGI transport

## Current Phase
ModelMesh v1.0 (P0 through P12) implemented, audited, and verified offline.

## Decisions
- `Provider.is_configured()` and `get_capabilities()` provide public availability and capability contracts (no private `_api_key` inspection)
- Automatic routing excludes `MockProvider` whenever any real provider is configured (and returns 503 if all real providers are filtered/OPEN); `MockProvider` is only used automatically when zero real providers are configured and `ROUTING_ALLOW_MOCK=true`, or when explicitly requested
- `RoutingDecision` preserves `routing_strategy` (`"auto"` / `"explicit"`) and exposes resolved `strategy`, `score_breakdown`, `fallback_candidates`, and `filtered_out`
- Unknown pricing receives a conservative penalty (`0.15` in `cheapest`, `0.30` in `balanced`) and is never treated as `$0.00`
- `ExactResponseCache` defaults to opt-in (`CACHE_ENABLED=false`), scopes every entry by caller key (`key:<id>` / `compat:<hash>` / `dev:unauthenticated` / `admin_playground`), skips streaming/`temperature > 0` (unless `CACHE_ALLOW_NON_ZERO_TEMP=true`)/`Cache-Control: no-store|no-cache`/`X-ModelMesh-Cache: bypass`, enforces P8 RPM limits before serving hits, reconciles token reservations to `0` upstream tokens on hit, and records `cost_source="cache_hit"` (`$0.00`)
- Dashboard static assets contain zero hardcoded credentials or CDN calls and require `ADMIN_API_KEY` in `sessionStorage` for all `/admin/v1/*` requests
- Production deployments run `validate_production_config()` at import and FastAPI startup, disable `/dev/api-key`, enforce security headers, and track idempotent SQLite migrations in `schema_migrations`
- Semantic similarity caching remains deferred to post-v1

## Known Limitations
- Only `mock`, `gemini`, and `openrouter` providers available; live external API verification requires user-supplied credentials and is intentionally omitted from automated offline tests/CI
- SQLite telemetry, in-process Prometheus metrics, `CircuitBreakerRegistry`, and `ExactResponseCache` target single-node single-worker (`--workers 1`) deployments; distributed/multi-node state sharing is deferred to post-v1
- Semantic similarity caching, tool calling, and multimodal inputs remain post-v1 roadmap candidates
