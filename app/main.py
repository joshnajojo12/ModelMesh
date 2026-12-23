"""ModelMesh FastAPI application."""

import asyncio
import json
import logging
import math
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

import app.config as config
import app.storage.sqlite as sqlite_storage
from app.admin import router as admin_router, usage_router as admin_usage_router
from app.auth import (
    AuthContext,
    AuthMiddleware,
    is_local_dashboard_auth_bypass_active,
    verify_admin_api_key,
    verify_api_key,
)
from app.cache.exact import build_cache_key, build_caller_scope, exact_cache
from app.config import (
    DEFAULT_RESERVED_COMPLETION_TOKENS,
    LOG_FORMAT,
    LOG_LEVEL,
)
from app.errors import (
    ERROR_API,
    ERROR_INVALID_REQUEST,
    AuthenticationError,
    ProviderError,
    RateLimitError,
    format_openai_error,
)
from app.providers.base import Provider
from app.providers.registry import registry
from app.reliability.circuit_breaker import circuit_breaker_registry
from app.reliability.executor import ExecutionTrace, create_reliability_executor
from app.routing.models import RoutingDecision
from app.routing.profiler import telemetry_profiler
from app.schemas import ChatCompletionChunk, ChatRequest, Message, ModelInfo, ModelList, Usage
from app.telemetry.logging import configure_logging, sanitize_request_id
from app.telemetry.metrics import metrics_registry
from app.telemetry.pricing import calculate_cost

configure_logging(level=LOG_LEVEL, log_format=LOG_FORMAT)
logger = logging.getLogger(__name__)


def _estimate_prompt_tokens(request: ChatRequest) -> int:
    """Deterministic lightweight prompt token estimate used for pre-execution reservation."""
    total_chars = sum(len(m.content) for m in request.messages)
    return max(1, math.ceil(total_chars / 4)) + 4 * len(request.messages)


def _estimate_reserved_tokens(request: ChatRequest) -> int:
    """Estimate total tokens to reserve (prompt estimate + max_tokens or safe default)."""
    prompt_tokens = _estimate_prompt_tokens(request)
    completion_reserve = (
        request.max_tokens if request.max_tokens is not None else DEFAULT_RESERVED_COMPLETION_TOKENS
    )
    return prompt_tokens + completion_reserve


def _status_to_outcome(status_code: int) -> str:
    if status_code < 400:
        return "success"
    if status_code == 401:
        return "auth_error"
    if status_code == 429:
        return "rate_limited"
    if status_code == 422:
        return "invalid_request"
    if status_code == 404:
        return "not_found"
    if status_code == 504:
        return "timeout"
    if status_code == 499:
        return "cancelled"
    return "provider_error"


def _build_diagnostic_headers(
    request_id: str,
    provider: Optional[str],
    model: Optional[str],
    routing_strategy: Optional[str],
    cache_header: Optional[str],
) -> Dict[str, str]:
    headers: Dict[str, str] = {"X-Request-ID": request_id}
    if getattr(config, "EXPOSE_ROUTING_HEADERS", True):
        if provider:
            headers["X-ModelMesh-Provider"] = provider
        if model:
            headers["X-ModelMesh-Model"] = model
        if routing_strategy:
            headers["X-ModelMesh-Routing-Strategy"] = routing_strategy
        if cache_header:
            headers["X-ModelMesh-Cache"] = cache_header
    return headers


class _PayloadTooLargeError(Exception):
    """Internal signal raised when streamed/chunked request body exceeds MAX_REQUEST_BODY_BYTES."""


class RequestBodySizeMiddleware:
    """Pure ASGI middleware enforcing MAX_REQUEST_BODY_BYTES before downstream JSON parsing."""

    def __init__(self, app_asgi) -> None:
        self.app = app_asgi

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        max_bytes = max(1024, int(getattr(config, "MAX_REQUEST_BODY_BYTES", 1_048_576)))

        # Fast-reject when Content-Length header already exceeds limit
        for hdr_name, hdr_val in scope.get("headers", []):
            if hdr_name.lower() == b"content-length":
                try:
                    content_len = int(hdr_val.decode("ascii"))
                except (ValueError, UnicodeDecodeError):
                    content_len = -1
                if content_len > max_bytes:
                    resp = JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content=format_openai_error(
                            message=f"Request body exceeds maximum allowed size of {max_bytes} bytes",
                            error_type=ERROR_INVALID_REQUEST,
                            code="request_too_large",
                        ),
                    )
                    await resp(scope, receive, send)
                    return

        received_bytes = 0
        response_started = False

        async def guarded_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        async def limited_receive():
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > max_bytes:
                    raise _PayloadTooLargeError()
            return message

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _PayloadTooLargeError:
            if not response_started:
                resp = JSONResponse(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    content=format_openai_error(
                        message=f"Request body exceeds maximum allowed size of {max_bytes} bytes",
                        error_type=ERROR_INVALID_REQUEST,
                        code="request_too_large",
                    ),
                )
                await resp(scope, receive, send)


class _ConcurrencyGuard:
    """Non-blocking bounded in-flight request counter across JSON and streaming lifetimes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._in_flight = 0

    def try_acquire(self) -> bool:
        limit = max(1, int(getattr(config, "MAX_CONCURRENT_REQUESTS", 100)))
        with self._lock:
            if self._in_flight >= limit:
                return False
            self._in_flight += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._in_flight > 0:
                self._in_flight -= 1

    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight


_concurrency_guard = _ConcurrencyGuard()


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Outermost middleware assigning X-Request-ID, security headers, and non-chat telemetry."""

    async def dispatch(self, request: Request, call_next):
        request_id = sanitize_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        start_time = time.monotonic()
        request.state.start_time = start_time

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/admin/v1/") or request.url.path.startswith("/v1/"):
            response.headers.setdefault("Cache-Control", "no-store")

        if not getattr(request.state, "telemetry_recorded", False):
            latency_ms = round((time.monotonic() - start_time) * 1000, 3)
            outcome = _status_to_outcome(response.status_code)
            metrics_registry.record_gateway_request(
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                outcome=outcome,
                duration_seconds=latency_ms / 1000.0,
            )

            auth_ctx = getattr(request.state, "auth_context", None)
            key_id = auth_ctx.key_record.id if (auth_ctx and auth_ctx.key_record) else None
            key_prefix = auth_ctx.key_record.key_prefix if (auth_ctx and auth_ctx.key_record) else None
            err_code = getattr(request.state, "error_code", None)

            if request.url.path == "/v1/chat/completions" and response.status_code >= 400:
                try:
                    sqlite_storage.api_key_store.record_request_telemetry(
                        request_log={
                            "request_id": request_id,
                            "key_id": key_id,
                            "key_prefix": key_prefix,
                            "requested_model": getattr(request.state, "requested_model", "unknown"),
                            "selected_provider": None,
                            "selected_model": None,
                            "routing_strategy": None,
                            "task_type": None,
                            "is_streaming": False,
                            "status_code": response.status_code,
                            "outcome": outcome,
                            "latency_ms": latency_ms,
                            "ttft_ms": None,
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "total_tokens": None,
                            "usage_source": "unknown",
                            "estimated_cost_usd": None,
                            "cost_source": "unknown_usage",
                            "retry_count": 0,
                            "fallback_used": False,
                            "error_code": err_code,
                            "cache_status": None,
                            "routing_reason": None,
                        },
                        attempts=[],
                    )
                except Exception:
                    logger.exception("Failed to persist early-rejection telemetry")

            logger.info(
                "HTTP request completed",
                extra={
                    "telemetry": {
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": response.status_code,
                        "key_id": key_id,
                        "key_prefix": key_prefix,
                        "latency_ms": latency_ms,
                        "outcome": outcome,
                        "error_code": err_code,
                    }
                },
            )

        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup validation, DB init, and graceful cleanup."""
    config.validate_production_config()
    config.log_admin_auth_startup_diagnostics(logger)
    logger.info(
        "ModelMesh starting up",
        extra={"telemetry": {"app_env": getattr(config, "APP_ENV", "development")}},
    )
    sqlite_storage.api_key_store.initialize()
    try:
        yield
    finally:
        logger.info("ModelMesh shutting down")
        try:
            await registry.close()
        except Exception:
            logger.exception("Error closing provider registry clients")
        try:
            telemetry_profiler.invalidate()
            exact_cache.invalidate()
        except Exception:
            logger.exception("Error clearing in-memory caches on shutdown")
        try:
            sqlite_storage.api_key_store.checkpoint()
        except Exception:
            logger.exception("Error checkpointing SQLite WAL on shutdown")


app = FastAPI(
    title="ModelMesh",
    version="1.0.0",
    description="OpenAI-compatible multi-provider LLM gateway",
    lifespan=lifespan,
)

# Middlewares (last added is outermost: ObservabilityMiddleware wraps limits, CORS, and auth)
app.add_middleware(AuthMiddleware)
if config.ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Request-ID",
            "Cache-Control",
            "X-ModelMesh-Cache",
        ],
        expose_headers=[
            "X-Request-ID",
            "X-ModelMesh-Provider",
            "X-ModelMesh-Model",
            "X-ModelMesh-Routing-Strategy",
            "X-ModelMesh-Cache",
            "Retry-After",
        ],
    )
app.add_middleware(RequestBodySizeMiddleware)
app.add_middleware(ObservabilityMiddleware)

# Administrative API-key management & analytics routes
app.include_router(admin_router)
app.include_router(admin_usage_router)


# Exception handlers
@app.exception_handler(RateLimitError)
async def rate_limit_error_handler(request: Request, exc: RateLimitError):
    """Handle rate-limit and quota rejections with OpenAI-compatible 429 and Retry-After."""
    request.state.error_code = exc.code
    metrics_registry.record_rate_limit_rejection(exc.code)
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after is not None else {}
    req_id = getattr(request.state, "request_id", None)
    if req_id:
        headers["X-Request-ID"] = req_id
    return JSONResponse(
        status_code=exc.status_code,
        headers=headers,
        content=format_openai_error(
            message=exc.message,
            error_type=exc.error_type,
            code=exc.code,
        ),
    )


@app.exception_handler(AuthenticationError)
async def auth_error_handler(request: Request, exc: AuthenticationError):
    """Handle authentication errors with OpenAI-style format."""
    request.state.error_code = exc.code
    return JSONResponse(
        status_code=exc.status_code,
        content=format_openai_error(
            message=exc.message,
            error_type="authentication_error",
            code=exc.code,
        ),
    )


@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, exc: ProviderError):
    """Handle provider-level errors with OpenAI-style format."""
    request.state.error_code = exc.error_type
    logger.warning(f"Provider error: {exc.message} (type={exc.error_type}, status={exc.status_code})")
    return JSONResponse(
        status_code=exc.status_code,
        content=format_openai_error(
            message=exc.message,
            error_type=exc.error_type,
        ),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors."""
    request.state.error_code = ERROR_INVALID_REQUEST
    first_error = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(x) for x in first_error.get("loc", []))
    msg = first_error.get("msg", "Invalid request")
    detail = f"{field}: {msg}" if field else msg

    logger.warning(f"Validation error: {detail}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=format_openai_error(
            message=detail,
            error_type=ERROR_INVALID_REQUEST,
            param=field if field else None,
        ),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions with OpenAI-style format."""
    logger.warning(f"HTTP exception: {exc.detail} (status={exc.status_code})")
    content = (
        exc.detail
        if isinstance(exc.detail, dict) and "error" in exc.detail
        else format_openai_error(message=str(exc.detail), error_type=ERROR_API)
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=content,
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions - never leak internal details."""
    request.state.error_code = ERROR_API
    logger.exception("Unexpected error occurred")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=format_openai_error(
            message="Internal server error",
            error_type=ERROR_API,
        ),
    )


# Health endpoint (includes circuit-breaker visibility while keeping existing keys)
@app.get("/health")
async def health():
    """Health check endpoint."""
    provider_health = await registry.health_check()
    breaker_stats = await circuit_breaker_registry.get_all_stats()
    breaker_summary = {
        name: {
            "state": st.get("state", "closed"),
            "failure_count": st.get("failure_count", 0),
            "failure_threshold": st.get("failure_threshold", 0),
        }
        for name, st in breaker_stats.items()
    }
    return {
        "status": "ok",
        "providers": provider_health,
        "circuit_breakers": breaker_summary,
    }


# Readiness probe endpoint
@app.get("/ready")
async def readiness():
    """Readiness probe verifying SQLite database accessibility and configured providers."""
    db_ok = sqlite_storage.api_key_store.check_health()
    configured_providers = [
        name for name, prov in registry._providers.items() if prov.is_configured()
    ]
    non_mock_configured = [name for name in configured_providers if name != "mock"]

    if getattr(config, "APP_ENV", "development") == "production" and not getattr(
        config, "PRODUCTION_ALLOW_MOCK", False
    ):
        providers_ok = len(non_mock_configured) > 0
    else:
        providers_ok = len(configured_providers) > 0

    is_ready = db_ok and providers_ok
    payload = {
        "status": "ready" if is_ready else "not_ready",
        "environment": getattr(config, "APP_ENV", "development"),
        "checks": {
            "database": "ok" if db_ok else "error",
            "providers": "ok" if providers_ok else "none_configured",
        },
        "schema_version": sqlite_storage.api_key_store.get_schema_version() if db_ok else None,
    }
    if not is_ready:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload)
    return payload


# Prometheus metrics exposition endpoint
@app.get("/metrics")
async def prometheus_metrics():
    """Expose operational metrics in Prometheus text exposition format (0.0.4)."""
    breaker_stats = await circuit_breaker_registry.get_all_stats()
    payload = metrics_registry.render_prometheus(breaker_stats=breaker_stats)
    return Response(
        content=payload,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# Dev endpoint to show the API key for local testing (disabled in production)
@app.get("/dev/api-key")
async def dev_api_key():
    """Return the development API key for local testing (disabled when APP_ENV=production)."""
    if getattr(config, "APP_ENV", "development") == "production":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    if getattr(config, "DEV_API_KEY", None):
        return {"api_key": config.DEV_API_KEY, "prefix": "Bearer "}
    return {"message": "No dev API key configured. Set MODELMESH_API_KEYS or enable DEV_MODE."}


# Models endpoint
@app.get("/v1/models", response_model=ModelList)
async def list_models(auth: AuthContext = Depends(verify_api_key)):
    """List available models."""
    models = registry.list_models()
    return ModelList(
        data=[
            ModelInfo(id=model_id, owned_by="modelmesh")
            for model_id in models
        ]
    )


# Global reliability executor
reliability_executor = create_reliability_executor(registry, registry._router_engine)


def _safe_reconcile(
    reservation_id: Optional[str],
    actual_tokens: Optional[int],
    accounting_source: str,
) -> None:
    if not reservation_id:
        return
    try:
        sqlite_storage.api_key_store.reconcile_reservation(
            reservation_id=reservation_id,
            actual_tokens=actual_tokens,
            accounting_source=accounting_source,
        )
    except Exception:
        logger.exception("Failed to reconcile token reservation")


def _record_chat_telemetry(
    http_request: Request,
    request_id: str,
    auth: AuthContext,
    requested_model: str,
    trace: ExecutionTrace,
    is_streaming: bool,
    status_code: int,
    outcome: str,
    latency_ms: float,
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    total_tokens: Optional[int],
    usage_source: str,
    error_code: Optional[str] = None,
    cache_status: Optional[str] = None,
    routing_reason: Optional[str] = None,
    cost_override: Optional[tuple[Optional[float], str]] = None,
) -> tuple[Optional[float], str]:
    """Persist logical request + attempt telemetry, emit metrics, and write structured log."""
    http_request.state.telemetry_recorded = True
    if cost_override is not None:
        est_cost, cost_source = cost_override
    else:
        cost_res = calculate_cost(
            model=trace.selected_model or requested_model,
            provider=trace.selected_provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            usage_source=usage_source,
        )
        est_cost, cost_source = cost_res.estimated_cost_usd, cost_res.cost_source

    key_id = auth.key_record.id if auth.key_record else None
    key_prefix = auth.key_record.key_prefix if auth.key_record else None

    metrics_registry.record_gateway_request(
        method="POST",
        path=http_request.url.path,
        status_code=status_code,
        outcome=outcome,
        duration_seconds=latency_ms / 1000.0,
    )
    if trace.selected_provider and outcome != "cache_hit":
        metrics_registry.record_tokens_and_cost(
            provider=trace.selected_provider,
            model=trace.selected_model or requested_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            usage_source=usage_source,
            estimated_cost_usd=est_cost,
            cost_source=cost_source,
        )

    try:
        sqlite_storage.api_key_store.record_request_telemetry(
            request_log={
                "request_id": request_id,
                "key_id": key_id,
                "key_prefix": key_prefix,
                "requested_model": requested_model,
                "selected_provider": trace.selected_provider,
                "selected_model": trace.selected_model,
                "routing_strategy": trace.routing_strategy,
                "task_type": trace.task_type,
                "is_streaming": is_streaming,
                "status_code": status_code,
                "outcome": outcome,
                "latency_ms": round(latency_ms, 3),
                "ttft_ms": trace.ttft_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "usage_source": usage_source,
                "estimated_cost_usd": est_cost,
                "cost_source": cost_source,
                "retry_count": trace.retry_count,
                "fallback_used": trace.fallback_used,
                "error_code": error_code,
                "cache_status": cache_status,
                "routing_reason": routing_reason,
            },
            attempts=[a.to_dict() for a in trace.attempts],
        )
    except Exception:
        logger.exception("Failed to persist chat telemetry")

    logger.info(
        "Chat completion handled",
        extra={
            "telemetry": {
                "request_id": request_id,
                "method": "POST",
                "path": http_request.url.path,
                "status_code": status_code,
                "key_id": key_id,
                "key_prefix": key_prefix,
                "provider": trace.selected_provider,
                "model": trace.selected_model or requested_model,
                "routing_strategy": trace.routing_strategy,
                "latency_ms": round(latency_ms, 3),
                "ttft_ms": trace.ttft_ms,
                "retry_count": trace.retry_count,
                "fallback_used": trace.fallback_used,
                "outcome": outcome,
                "error_code": error_code,
                "usage_source": usage_source,
                "cost_source": cost_source,
                "cache_status": cache_status,
            }
        },
    )
    return est_cost, cost_source


def _serialize_sse_chunk(chunk: ChatCompletionChunk, include_usage: bool) -> str:
    if include_usage and chunk.usage is not None:
        return chunk.model_dump_json()
    return chunk.model_dump_json(exclude={"usage"})


def _build_playground_telemetry(
    request_id: str,
    requested_model: str,
    routing_decision: Optional[RoutingDecision],
    trace: ExecutionTrace,
    cache_status: str,
    latency_ms: float,
    p_tok: Optional[int],
    c_tok: Optional[int],
    t_tok: Optional[int],
    u_src: str,
    est_cost: Optional[float],
    cost_source: str,
) -> Dict[str, Any]:
    return {
        "request_id": request_id,
        "provider": trace.selected_provider or (routing_decision.selected_provider if routing_decision else None),
        "model": trace.selected_model or (routing_decision.selected_model if routing_decision else requested_model),
        "requested_model": requested_model,
        "routing_strategy": trace.routing_strategy or (
            (routing_decision.strategy or routing_decision.routing_strategy) if routing_decision else None
        ),
        "routing_decision": routing_decision.to_dict() if routing_decision is not None else None,
        "cache_status": cache_status,
        "latency_ms": round(latency_ms, 3),
        "ttft_ms": trace.ttft_ms,
        "usage": {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": t_tok,
        },
        "usage_source": u_src,
        "estimated_cost_usd": est_cost,
        "cost_source": cost_source,
        "retry_count": trace.retry_count,
        "fallback_used": trace.fallback_used,
        "attempts": [a.to_dict() for a in trace.attempts],
    }


async def _execute_chat_pipeline(
    request: ChatRequest,
    http_request: Request,
    auth: AuthContext,
    bypass_cache: bool = False,
    playground_mode: bool = False,
):
    """Shared chat execution pipeline across /v1/chat/completions and /admin/v1/playground/chat."""
    if not _concurrency_guard.try_acquire():
        http_request.state.error_code = "server_overloaded"
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers={"Retry-After": "1"},
            content=format_openai_error(
                message="Gateway concurrency limit reached; please retry shortly",
                error_type=ERROR_API,
                code="server_overloaded",
            ),
        )

    slot_transferred = False
    try:
        resp = await _execute_chat_pipeline_inner(
            request=request,
            http_request=http_request,
            auth=auth,
            bypass_cache=bypass_cache,
            playground_mode=playground_mode,
        )
        if isinstance(resp, StreamingResponse):
            slot_transferred = True
        return resp
    finally:
        if not slot_transferred:
            _concurrency_guard.release()


async def _execute_chat_pipeline_inner(
    request: ChatRequest,
    http_request: Request,
    auth: AuthContext,
    bypass_cache: bool = False,
    playground_mode: bool = False,
):
    """Execute one logical chat completion inside a bounded concurrency slot."""
    request_id = getattr(http_request.state, "request_id", None) or sanitize_request_id(None)
    req_start = getattr(http_request.state, "start_time", time.monotonic())
    http_request.state.requested_model = request.model

    reservation_id: Optional[str] = None
    prompt_estimate = _estimate_prompt_tokens(request)
    trace = ExecutionTrace()

    # 1. Enforce per-key rate limits and token quotas atomically BEFORE cache, routing, or provider execution
    if auth.key_record is not None:
        reserved_tokens = _estimate_reserved_tokens(request)
        reservation_id = sqlite_storage.api_key_store.check_and_reserve(
            key_id=auth.key_record.id,
            reserved_tokens=reserved_tokens,
        )

    # 2. Check exact-response cache eligibility & tenant-isolated lookup
    if bypass_cache:
        eligible = False
    else:
        eligible, _bypass_reason = exact_cache.is_eligible(request, http_request.headers)
    cache_key: Optional[str] = None
    cache_status = "bypass"
    cache_header = "BYPASS"

    if eligible:
        caller_scope = build_caller_scope(auth, http_request.headers.get("Authorization"))
        cache_key = build_cache_key(caller_scope, request)
        hit = exact_cache.get(cache_key)
        if hit is not None:
            _safe_reconcile(reservation_id, actual_tokens=0, accounting_source="cache_hit")
            metrics_registry.record_cache_request("hit")
            trace.selected_provider = hit.selected_provider
            trace.selected_model = hit.selected_model
            trace.routing_strategy = hit.routing_strategy
            latency_ms = (time.monotonic() - req_start) * 1000
            est_cost, cost_source = _record_chat_telemetry(
                http_request, request_id, auth, request.model, trace,
                False, 200, "cache_hit", latency_ms, 0, 0, 0, "cache_hit",
                cache_status="hit",
                routing_reason="Served from tenant-isolated exact-response cache",
                cost_override=(0.0, "cache_hit"),
            )
            diag_headers = _build_diagnostic_headers(
                request_id=request_id,
                provider=hit.selected_provider,
                model=hit.selected_model,
                routing_strategy=hit.routing_strategy,
                cache_header="HIT",
            )
            if playground_mode:
                return JSONResponse(
                    content={
                        "response": hit.response.model_dump(),
                        "telemetry": _build_playground_telemetry(
                            request_id, request.model, None, trace, "hit", latency_ms,
                            0, 0, 0, "cache_hit", est_cost, cost_source,
                        ),
                    },
                    headers=diag_headers,
                )
            return JSONResponse(content=hit.response.model_dump(), headers=diag_headers)

        exact_cache.record_miss()
        metrics_registry.record_cache_request("miss")
        cache_status = "miss"
        cache_header = "MISS"
    else:
        exact_cache.record_bypass()
        metrics_registry.record_cache_request("bypass")

    # 3. Deterministic explainable routing
    try:
        _provider, routing_decision = registry._router_engine.resolve(request)
        strategy_label = routing_decision.strategy or routing_decision.routing_strategy
        metrics_registry.record_routing_decision(
            strategy=strategy_label,
            provider=routing_decision.selected_provider,
            model=routing_decision.selected_model,
        )
    except ProviderError as e:
        _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
        latency_ms = (time.monotonic() - req_start) * 1000
        _record_chat_telemetry(
            http_request, request_id, auth, request.model, trace,
            request.stream, e.status_code, _status_to_outcome(e.status_code),
            latency_ms, None, None, None, "unknown",
            error_code=e.error_type, cache_status=cache_status,
        )
        raise
    except Exception:
        _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
        raise

    if request.stream:
        include_usage = bool(
            (request.stream_options and request.stream_options.get("include_usage"))
            or playground_mode
        )

        def execute_stream_func(provider: Provider, model: str, req: ChatRequest):
            return provider.stream(req)

        try:
            stream_gen = await reliability_executor.execute_streaming(
                request,
                execute_stream_func,
                routing_decision=routing_decision,
                execution_trace=trace,
            )
        except ProviderError as e:
            _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
            latency_ms = (time.monotonic() - req_start) * 1000
            _record_chat_telemetry(
                http_request, request_id, auth, request.model, trace,
                True, e.status_code, _status_to_outcome(e.status_code),
                latency_ms, None, None, None, "unknown",
                error_code=e.error_type, cache_status=cache_status,
                routing_reason=routing_decision.reason,
            )
            return JSONResponse(
                status_code=e.status_code,
                content=format_openai_error(
                    message=e.message,
                    error_type=e.error_type,
                ),
            )
        except Exception:
            _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
            raise

        try:
            first_chunk = await stream_gen.__anext__()
        except ProviderError as e:
            await stream_gen.aclose()
            _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
            latency_ms = (time.monotonic() - req_start) * 1000
            _record_chat_telemetry(
                http_request, request_id, auth, request.model, trace,
                True, e.status_code, _status_to_outcome(e.status_code),
                latency_ms, None, None, None, "unknown",
                error_code=e.error_type, cache_status=cache_status,
                routing_reason=routing_decision.reason,
            )
            return JSONResponse(
                status_code=e.status_code,
                content=format_openai_error(
                    message=e.message,
                    error_type=e.error_type,
                ),
            )
        except StopAsyncIteration:
            await stream_gen.aclose()
            first_chunk = None
        except asyncio.CancelledError:
            await stream_gen.aclose()
            _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="cancelled_retained")
            latency_ms = (time.monotonic() - req_start) * 1000
            _record_chat_telemetry(
                http_request, request_id, auth, request.model, trace,
                True, 499, "cancelled", latency_ms, None, None, None, "unknown",
                error_code="cancelled", cache_status=cache_status,
                routing_reason=routing_decision.reason,
            )
            raise
        except Exception:
            await stream_gen.aclose()
            _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
            latency_ms = (time.monotonic() - req_start) * 1000
            _record_chat_telemetry(
                http_request, request_id, auth, request.model, trace,
                True, 500, "provider_error", latency_ms, None, None, None, "unknown",
                error_code=ERROR_API, cache_status=cache_status,
                routing_reason=routing_decision.reason,
            )
            logger.exception("Unexpected error before streaming")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal server error",
            )

        http_request.state.telemetry_recorded = True

        async def event_generator():
            streamed_chars = 0
            reported_usage: Optional[Usage] = None
            reconciled = False
            finalized_telemetry = False

            def _record_stream_end(
                sc: int, outc: str, err_cd: Optional[str] = None
            ) -> Optional[Dict[str, Any]]:
                nonlocal finalized_telemetry
                if finalized_telemetry:
                    return None
                finalized_telemetry = True
                latency_ms = (time.monotonic() - req_start) * 1000
                if outc == "success":
                    if reported_usage is not None:
                        p_tok = reported_usage.prompt_tokens
                        c_tok = reported_usage.completion_tokens
                        t_tok = reported_usage.total_tokens
                        u_src = "provider_reported"
                    else:
                        c_tok = max(1, math.ceil(streamed_chars / 4)) if streamed_chars > 0 else 0
                        p_tok = prompt_estimate
                        t_tok = p_tok + c_tok
                        u_src = "estimated"
                else:
                    p_tok = c_tok = t_tok = None
                    u_src = "unknown"

                est_cost, cost_source = _record_chat_telemetry(
                    http_request, request_id, auth, request.model, trace,
                    True, sc, outc, latency_ms, p_tok, c_tok, t_tok, u_src,
                    error_code=err_cd, cache_status=cache_status,
                    routing_reason=routing_decision.reason,
                )
                if playground_mode:
                    return _build_playground_telemetry(
                        request_id, request.model, routing_decision, trace, cache_status,
                        latency_ms, p_tok, c_tok, t_tok, u_src, est_cost, cost_source,
                    )
                return None

            try:
                if first_chunk is not None:
                    if first_chunk.usage is not None:
                        reported_usage = first_chunk.usage
                    for ch in first_chunk.choices:
                        if ch.delta.content:
                            streamed_chars += len(ch.delta.content)
                    if first_chunk.choices or include_usage:
                        yield f"data: {_serialize_sse_chunk(first_chunk, include_usage)}\n\n"

                    async for chunk in stream_gen:
                        if chunk.usage is not None:
                            reported_usage = chunk.usage
                        for ch in chunk.choices:
                            if ch.delta.content:
                                streamed_chars += len(ch.delta.content)
                        if chunk.choices or include_usage:
                            yield f"data: {_serialize_sse_chunk(chunk, include_usage)}\n\n"

                if reported_usage is not None:
                    _safe_reconcile(
                        reservation_id,
                        actual_tokens=reported_usage.total_tokens,
                        accounting_source="provider_reported",
                    )
                else:
                    completion_est = max(1, math.ceil(streamed_chars / 4)) if streamed_chars > 0 else 0
                    _safe_reconcile(
                        reservation_id,
                        actual_tokens=prompt_estimate + completion_est,
                        accounting_source="estimated_stream",
                    )
                reconciled = True
                pg_telemetry = _record_stream_end(200, "success")
                if pg_telemetry is not None:
                    yield f"event: telemetry\ndata: {json.dumps(pg_telemetry)}\n\n"
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="cancelled_retained")
                reconciled = True
                _record_stream_end(499, "cancelled", err_cd="cancelled")
                raise
            except ProviderError as e:
                _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
                reconciled = True
                _record_stream_end(e.status_code, _status_to_outcome(e.status_code), err_cd=e.error_type)
                logger.warning(f"Mid-stream provider error: {e.message}")
                err_payload = json.dumps(
                    format_openai_error(message=e.message, error_type=e.error_type)
                )
                yield f"data: {err_payload}\n\n"
            except Exception:
                _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
                reconciled = True
                _record_stream_end(500, "provider_error", err_cd=ERROR_API)
                logger.exception("Unexpected error during streaming")
                err_payload = json.dumps(
                    format_openai_error(message="Stream interrupted", error_type=ERROR_API)
                )
                yield f"data: {err_payload}\n\n"
            finally:
                if not reconciled:
                    _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="cancelled_retained")
                if not finalized_telemetry:
                    _record_stream_end(499, "cancelled", err_cd="cancelled")
                try:
                    await stream_gen.aclose()
                finally:
                    _concurrency_guard.release()

        stream_headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            **_build_diagnostic_headers(
                request_id=request_id,
                provider=trace.selected_provider or routing_decision.selected_provider,
                model=trace.selected_model or routing_decision.selected_model,
                routing_strategy=routing_decision.strategy or routing_decision.routing_strategy,
                cache_header=cache_header,
            ),
        }
        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers=stream_headers,
        )

    async def execute_chat_func(provider: Provider, model: str, req: ChatRequest):
        return await provider.chat(req)

    try:
        response = await reliability_executor.execute(
            request,
            execute_chat_func,
            routing_decision=routing_decision,
            execution_trace=trace,
        )
        latency_ms = (time.monotonic() - req_start) * 1000
        usage_obj = getattr(response, "usage", None)
        if usage_obj is not None:
            p_tok = usage_obj.prompt_tokens
            c_tok = usage_obj.completion_tokens
            t_tok = usage_obj.total_tokens
            u_src = "provider_reported"
            _safe_reconcile(reservation_id, actual_tokens=t_tok, accounting_source="provider_reported")
        else:
            p_tok = c_tok = t_tok = None
            u_src = "unknown"
            _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")

        sel_provider = trace.selected_provider or routing_decision.selected_provider
        sel_model = trace.selected_model or routing_decision.selected_model
        if eligible and cache_key is not None:
            exact_cache.put(
                cache_key=cache_key,
                response=response,
                selected_provider=sel_provider,
                selected_model=sel_model,
                requested_model=request.model,
                routing_strategy=routing_decision.strategy or routing_decision.routing_strategy,
                key_id=auth.key_record.id if auth.key_record else None,
            )

        est_cost, cost_source = _record_chat_telemetry(
            http_request, request_id, auth, request.model, trace,
            False, 200, "success", latency_ms, p_tok, c_tok, t_tok, u_src,
            cache_status=cache_status,
            routing_reason=routing_decision.reason,
        )
        diag_headers = _build_diagnostic_headers(
            request_id=request_id,
            provider=sel_provider,
            model=sel_model,
            routing_strategy=routing_decision.strategy or routing_decision.routing_strategy,
            cache_header=cache_header,
        )
        if playground_mode:
            return JSONResponse(
                content={
                    "response": response.model_dump(),
                    "telemetry": _build_playground_telemetry(
                        request_id, request.model, routing_decision, trace, cache_status,
                        latency_ms, p_tok, c_tok, t_tok, u_src, est_cost, cost_source,
                    ),
                },
                headers=diag_headers,
            )
        return JSONResponse(content=response.model_dump(), headers=diag_headers)
    except asyncio.CancelledError:
        _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="cancelled_retained")
        latency_ms = (time.monotonic() - req_start) * 1000
        _record_chat_telemetry(
            http_request, request_id, auth, request.model, trace,
            False, 499, "cancelled", latency_ms, None, None, None, "unknown",
            error_code="cancelled", cache_status=cache_status,
            routing_reason=routing_decision.reason,
        )
        raise
    except ProviderError as e:
        _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
        latency_ms = (time.monotonic() - req_start) * 1000
        _record_chat_telemetry(
            http_request, request_id, auth, request.model, trace,
            False, e.status_code, _status_to_outcome(e.status_code),
            latency_ms, None, None, None, "unknown",
            error_code=e.error_type, cache_status=cache_status,
            routing_reason=routing_decision.reason,
        )
        return JSONResponse(
            status_code=e.status_code,
            content=format_openai_error(
                message=e.message,
                error_type=e.error_type,
            ),
        )
    except Exception:
        _safe_reconcile(reservation_id, actual_tokens=None, accounting_source="failed_retained")
        latency_ms = (time.monotonic() - req_start) * 1000
        _record_chat_telemetry(
            http_request, request_id, auth, request.model, trace,
            False, 500, "provider_error", latency_ms, None, None, None, "unknown",
            error_code=ERROR_API, cache_status=cache_status,
            routing_reason=routing_decision.reason,
        )
        raise


# Chat completions endpoint
@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatRequest,
    http_request: Request,
    auth: AuthContext = Depends(verify_api_key),
):
    """OpenAI-compatible chat completions endpoint."""
    return await _execute_chat_pipeline(
        request=request,
        http_request=http_request,
        auth=auth,
        bypass_cache=False,
        playground_mode=False,
    )


class PlaygroundChatRequest(BaseModel):
    """Admin playground chat request supporting optional cache bypass and gateway-key scope."""

    model: str = Field(default="auto", min_length=1)
    messages: List[Message] = Field(min_length=1)
    stream: bool = False
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=512, ge=1)
    bypass_cache: bool = False
    key_id: Optional[str] = None


_PG_KEY_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


@app.post(
    "/admin/v1/playground/chat",
    dependencies=[Depends(verify_admin_api_key)],
    tags=["admin-playground"],
)
async def admin_playground_chat(
    body: PlaygroundChatRequest,
    http_request: Request,
):
    """Execute a playground chat request through the gateway pipeline and return telemetry."""
    if body.key_id is not None:
        if not _PG_KEY_ID_PATTERN.match(body.key_id):
            raise ProviderError(
                message="Invalid API key ID format",
                status_code=422,
                retryable=False,
                error_type="invalid_request_error",
            )
        key_rec = sqlite_storage.api_key_store.get_key(body.key_id)
        if key_rec is None:
            raise ProviderError(
                message=f"API key '{body.key_id}' not found",
                status_code=404,
                retryable=False,
                error_type="not_found_error",
            )
        if not key_rec.is_active():
            raise AuthenticationError(message=f"API key '{body.key_id}' is revoked or expired")
        auth = AuthContext(authenticated=True, source="persistent", key_record=key_rec)
    else:
        auth = AuthContext(authenticated=True, source="admin_playground", key_record=None)

    chat_req = ChatRequest(
        model=body.model,
        messages=body.messages,
        stream=body.stream,
        temperature=body.temperature,
        top_p=body.top_p,
        max_tokens=body.max_tokens,
        stream_options={"include_usage": True} if body.stream else None,
    )
    return await _execute_chat_pipeline(
        request=chat_req,
        http_request=http_request,
        auth=auth,
        bypass_cache=body.bypass_cache,
        playground_mode=True,
    )


_DASHBOARD_STATIC_DIR = Path(__file__).resolve().parent / "static" / "dashboard"


def _serve_dashboard_file(asset_path: str = "") -> Response:
    if not getattr(config, "DASHBOARD_ENABLED", True):
        raise HTTPException(status_code=404, detail="Dashboard is disabled")
    base_dir = _DASHBOARD_STATIC_DIR.resolve()
    index_file = base_dir / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Dashboard static bundle not found")

    cleaned = asset_path.lstrip("/")
    if not cleaned:
        return FileResponse(
            index_file,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    candidate = (base_dir / cleaned).resolve()
    if not candidate.is_relative_to(base_dir):
        raise HTTPException(status_code=404, detail="Not found")
    if candidate.is_file():
        return FileResponse(candidate)
    if cleaned.startswith("assets/") or "." in Path(cleaned).name:
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(
        index_file,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/dashboard/auth-status", include_in_schema=False)
async def dashboard_auth_status(request: Request):
    """Report non-secret local-dev dashboard login requirement for the active request."""
    if not getattr(config, "DASHBOARD_ENABLED", True):
        raise HTTPException(status_code=404, detail="Dashboard is disabled")
    return JSONResponse(
        content={
            "local_dev_no_auth": is_local_dashboard_auth_bypass_active(request),
            "environment": getattr(config, "APP_ENV", "development"),
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/dashboard", include_in_schema=False)
@app.get("/dashboard/", include_in_schema=False)
async def dashboard_index():
    """Serve the self-hosted Developer Control Plane Dashboard SPA."""
    return _serve_dashboard_file("")


@app.get("/dashboard/{asset_path:path}", include_in_schema=False)
async def dashboard_asset(asset_path: str):
    """Serve dashboard static assets or SPA fallback routes."""
    return _serve_dashboard_file(asset_path)
