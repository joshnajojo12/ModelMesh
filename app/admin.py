"""Administrative API-key management endpoints."""

import re
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Body, Depends, Path, Query, status
from pydantic import BaseModel, Field, field_validator

from app.auth import verify_admin_api_key
from app.cache.exact import exact_cache
import app.config as config
from app.errors import ProviderError
from app.providers.registry import registry
from app.reliability.circuit_breaker import circuit_breaker_registry
import app.reliability.config as reliability_cfg
from app.routing.profiler import telemetry_profiler
from app.schemas import ChatRequest, Message
from app.storage.sqlite import APIKeyRecord
from app.telemetry.pricing import lookup_model_price
import app.storage.sqlite as sqlite_storage

_KEY_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def _validate_key_id(key_id: str) -> str:
    if not _KEY_ID_PATTERN.match(key_id):
        raise ProviderError(
            message="Invalid API key ID format",
            status_code=422,
            retryable=False,
            error_type="invalid_request_error",
        )
    return key_id


class CreateAPIKeyRequest(BaseModel):
    """Request body for creating a persistent gateway API key."""

    name: str = Field(..., min_length=1, max_length=128)
    expires_at: Optional[datetime] = None
    requests_per_minute: Optional[int] = Field(default=None, ge=1)
    tokens_per_minute: Optional[int] = Field(default=None, ge=1)
    daily_token_limit: Optional[int] = Field(default=None, ge=1)
    monthly_token_limit: Optional[int] = Field(default=None, ge=1)
    metadata: Optional[Dict[str, Any]] = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("name must not be blank")
        return cleaned


class UpdateAPIKeyRequest(BaseModel):
    """Request body for updating API key metadata or traffic limits."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=128)
    expires_at: Optional[datetime] = None
    clear_expiration: bool = False
    requests_per_minute: Optional[int] = Field(default=None, ge=1)
    tokens_per_minute: Optional[int] = Field(default=None, ge=1)
    daily_token_limit: Optional[int] = Field(default=None, ge=1)
    monthly_token_limit: Optional[int] = Field(default=None, ge=1)
    metadata: Optional[Dict[str, Any]] = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("name must not be blank")
        return cleaned


class RotateAPIKeyRequest(BaseModel):
    """Optional overrides when rotating an existing API key."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=128)
    expires_at: Optional[datetime] = None
    clear_expiration: bool = False

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("name must not be blank")
        return cleaned


class APIKeyResponse(BaseModel):
    """Public metadata view of a persistent API key (never contains raw key or hash)."""

    id: str
    name: str
    key_prefix: str
    created_at: str
    expires_at: Optional[str] = None
    revoked_at: Optional[str] = None
    last_used_at: Optional[str] = None
    rotated_from_id: Optional[str] = None
    is_active: bool
    requests_per_minute: int
    tokens_per_minute: int
    daily_token_limit: int
    monthly_token_limit: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


class APIKeyCreateResponse(APIKeyResponse):
    """One-time response returned only when creating or rotating a key."""

    api_key: str


class APIKeyListResponse(BaseModel):
    """List response for API keys."""

    object: Literal["list"] = "list"
    data: List[APIKeyResponse]


def _to_response(record: APIKeyRecord) -> APIKeyResponse:
    return APIKeyResponse(
        id=record.id,
        name=record.name,
        key_prefix=record.key_prefix,
        created_at=record.created_at,
        expires_at=record.expires_at,
        revoked_at=record.revoked_at,
        last_used_at=record.last_used_at,
        rotated_from_id=record.rotated_from_id,
        is_active=record.is_active(now=sqlite_storage.api_key_store.now()),
        requests_per_minute=record.requests_per_minute,
        tokens_per_minute=record.tokens_per_minute,
        daily_token_limit=record.daily_token_limit,
        monthly_token_limit=record.monthly_token_limit,
        metadata=record.metadata,
    )


def _to_create_response(record: APIKeyRecord, raw_key: str) -> APIKeyCreateResponse:
    base = _to_response(record).model_dump()
    base["api_key"] = raw_key
    return APIKeyCreateResponse(**base)


router = APIRouter(
    prefix="/admin/v1/api-keys",
    tags=["admin"],
    dependencies=[Depends(verify_admin_api_key)],
)


@router.post("", response_model=APIKeyCreateResponse, status_code=status.HTTP_201_CREATED)
async def create_api_key(body: CreateAPIKeyRequest):
    """Create a new persistent gateway API key and return the raw key once."""
    record, raw_key = sqlite_storage.api_key_store.create_key(
        name=body.name,
        expires_at=body.expires_at,
        requests_per_minute=body.requests_per_minute,
        tokens_per_minute=body.tokens_per_minute,
        daily_token_limit=body.daily_token_limit,
        monthly_token_limit=body.monthly_token_limit,
        metadata=body.metadata,
    )
    return _to_create_response(record, raw_key)


@router.get("", response_model=APIKeyListResponse)
async def list_api_keys(include_revoked: bool = True):
    """List persistent gateway API keys without exposing raw keys or hashes."""
    records = sqlite_storage.api_key_store.list_keys(include_revoked=include_revoked)
    return APIKeyListResponse(data=[_to_response(r) for r in records])


@router.get("/{key_id}", response_model=APIKeyResponse)
async def get_api_key(key_id: str = Path(...)):
    """Get metadata for a single persistent API key."""
    _validate_key_id(key_id)
    record = sqlite_storage.api_key_store.get_key(key_id)
    if record is None:
        raise ProviderError(
            message=f"API key '{key_id}' not found",
            status_code=404,
            retryable=False,
            error_type="not_found_error",
        )
    return _to_response(record)


@router.patch("/{key_id}", response_model=APIKeyResponse)
async def update_api_key(body: UpdateAPIKeyRequest, key_id: str = Path(...)):
    """Update metadata or rate/quota limits on an existing API key."""
    _validate_key_id(key_id)
    record = sqlite_storage.api_key_store.update_key(
        key_id=key_id,
        name=body.name,
        expires_at=body.expires_at,
        clear_expiration=body.clear_expiration,
        requests_per_minute=body.requests_per_minute,
        tokens_per_minute=body.tokens_per_minute,
        daily_token_limit=body.daily_token_limit,
        monthly_token_limit=body.monthly_token_limit,
        metadata=body.metadata,
    )
    return _to_response(record)


@router.post("/{key_id}/revoke", response_model=APIKeyResponse)
async def revoke_api_key(key_id: str = Path(...)):
    """Revoke an API key immediately."""
    _validate_key_id(key_id)
    record = sqlite_storage.api_key_store.revoke_key(key_id)
    return _to_response(record)


@router.post("/{key_id}/rotate", response_model=APIKeyCreateResponse)
async def rotate_api_key(
    key_id: str = Path(...),
    body: Optional[RotateAPIKeyRequest] = Body(default=None),
):
    """Atomically rotate an API key: invalidates the old key and returns a new one once."""
    _validate_key_id(key_id)
    record, raw_key = sqlite_storage.api_key_store.rotate_key(
        key_id=key_id,
        name=body.name if body else None,
        expires_at=body.expires_at if body else None,
        clear_expiration=body.clear_expiration if body else False,
    )
    return _to_create_response(record, raw_key)


def _validate_date_range(start: Optional[datetime], end: Optional[datetime]) -> None:
    if start is not None and end is not None and start > end:
        raise ProviderError(
            message="start must be less than or equal to end",
            status_code=422,
            retryable=False,
            error_type="invalid_request_error",
        )


usage_router = APIRouter(
    prefix="/admin/v1",
    tags=["admin-analytics"],
    dependencies=[Depends(verify_admin_api_key)],
)


@usage_router.get("/usage/summary")
async def get_usage_summary(
    start: Optional[datetime] = Query(default=None),
    end: Optional[datetime] = Query(default=None),
    key_id: Optional[str] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
):
    """Aggregate usage, cost, latency, and reliability telemetry across logical requests."""
    _validate_date_range(start, end)
    if key_id is not None:
        _validate_key_id(key_id)
    return sqlite_storage.api_key_store.get_analytics_summary(
        start=start,
        end=end,
        key_id=key_id,
        provider=provider,
        model=model,
    )


@usage_router.get("/usage/keys/{key_id}")
async def get_key_usage_analytics(
    key_id: str = Path(...),
    start: Optional[datetime] = Query(default=None),
    end: Optional[datetime] = Query(default=None),
):
    """Return per-key usage, cost summary, and current quota consumption/remaining limits."""
    _validate_key_id(key_id)
    _validate_date_range(start, end)
    return sqlite_storage.api_key_store.get_key_analytics(
        key_id=key_id,
        start=start,
        end=end,
    )


@usage_router.get("/requests")
async def list_requests(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    key_id: Optional[str] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
    outcome: Optional[str] = Query(default=None),
    include_attempts: bool = Query(default=False),
    start: Optional[datetime] = Query(default=None),
    end: Optional[datetime] = Query(default=None),
):
    """Return paginated request logs (with optional attempt telemetry), excluding prompts and secrets."""
    _validate_date_range(start, end)
    if key_id is not None:
        _validate_key_id(key_id)
    total, items = sqlite_storage.api_key_store.list_request_logs(
        limit=limit,
        offset=offset,
        key_id=key_id,
        provider=provider,
        model=model,
        outcome=outcome,
        start=start,
        end=end,
        include_attempts=include_attempts,
    )
    return {
        "object": "list",
        "total": total,
        "limit": limit,
        "offset": offset,
        "data": items,
    }


class ExplainRoutingRequest(BaseModel):
    """Dry-run routing request body for /admin/v1/routing/explain."""

    model: str = Field(default="auto", min_length=1)
    messages: List[Message] = Field(min_length=1)
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None


class CacheInvalidateRequest(BaseModel):
    """Optional filter for cache invalidation."""

    key_id: Optional[str] = None
    model: Optional[str] = None


@usage_router.get("/routing/profiles")
async def get_routing_profiles():
    """Return candidate model profiles including capabilities, pricing, live breaker state, and telemetry."""
    telemetry_profiler.invalidate()
    profiles = []
    for provider_name in sorted(registry._providers.keys()):
        provider = registry._providers[provider_name]
        configured = provider.is_configured()
        breaker = await circuit_breaker_registry.get_breaker(provider_name)
        b_state = (await breaker.get_state()).value
        caps = provider.get_capabilities() if hasattr(provider, "get_capabilities") else []
        for cap in caps:
            price = lookup_model_price(cap.model_id)
            tel = telemetry_profiler.get_profile(provider_name, cap.model_id)
            profiles.append({
                "provider": provider_name,
                "model": cap.model_id,
                "is_configured": configured,
                "context_window": cap.context_window,
                "supports_streaming": cap.supports_streaming,
                "supported_parameters": cap.supported_parameters,
                "task_suitability": cap.task_suitability,
                "pricing": (
                    {"known": True, "input_per_1m": price.input_per_1m, "output_per_1m": price.output_per_1m}
                    if price is not None
                    else {"known": False, "input_per_1m": None, "output_per_1m": None}
                ),
                "circuit_breaker_state": b_state,
                "telemetry": tel.to_dict(),
            })
    return {"object": "list", "data": profiles}


@usage_router.post("/routing/explain")
async def explain_routing(body: ExplainRoutingRequest):
    """Dry-run routing evaluation returning RoutingDecision, scores, and filtered reasons without calling providers."""
    req = ChatRequest(
        model=body.model,
        messages=body.messages,
        stream=body.stream,
        temperature=body.temperature,
        top_p=body.top_p,
        max_tokens=body.max_tokens,
    )
    _provider, decision = registry._router_engine.resolve(req)
    return decision.to_dict()


@usage_router.get("/cache/stats")
async def get_cache_stats():
    """Return exact-response cache telemetry and capacity statistics."""
    return exact_cache.stats()


@usage_router.post("/cache/invalidate")
async def invalidate_cache(body: Optional[CacheInvalidateRequest] = Body(default=None)):
    """Invalidate all exact-cache entries or entries matching key_id and/or model."""
    key_id = body.key_id if body else None
    model = body.model if body else None
    if key_id is not None:
        _validate_key_id(key_id)
    removed = exact_cache.invalidate(key_id=key_id, model=model)
    return {"removed": removed, "key_id": key_id, "model": model}


@usage_router.get("/overview")
async def get_admin_overview(
    hours: int = Query(default=24, ge=1, le=720),
    bucket_minutes: Optional[int] = Query(default=None, ge=1, le=1440),
    start: Optional[datetime] = Query(default=None),
    end: Optional[datetime] = Query(default=None),
):
    """Return dashboard overview KPIs, SQLite timeseries, provider/breaker summary, cache stats, and recent logs."""
    _validate_date_range(start, end)
    overview = sqlite_storage.api_key_store.get_overview_analytics(
        hours=hours,
        bucket_minutes=bucket_minutes,
        start=start,
        end=end,
    )

    provider_health = await registry.health_check()
    breaker_stats = await circuit_breaker_registry.get_all_stats()
    providers_summary = []
    open_breakers = 0
    half_open_breakers = 0
    configured_providers = 0
    healthy_providers = 0

    for name in sorted(registry._providers.keys()):
        provider = registry._providers[name]
        configured = provider.is_configured()
        healthy = bool(provider_health.get(name, False))
        if configured:
            configured_providers += 1
        if healthy:
            healthy_providers += 1
        b_info = breaker_stats.get(name) or {}
        b_state = str(b_info.get("state", "closed")).lower()
        if b_state == "open":
            open_breakers += 1
        elif b_state == "half_open":
            half_open_breakers += 1
        providers_summary.append({
            "name": name,
            "configured": configured,
            "healthy": healthy,
            "circuit_breaker": b_info or {
                "provider": name,
                "state": "closed",
                "failure_count": 0,
                "failure_threshold": reliability_cfg.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            },
        })

    overview["providers"] = {
        "total": len(providers_summary),
        "configured": configured_providers,
        "healthy": healthy_providers,
        "open_breakers": open_breakers,
        "half_open_breakers": half_open_breakers,
        "items": providers_summary,
    }
    overview["cache"] = exact_cache.stats()
    return overview


@usage_router.get("/providers")
async def get_admin_providers():
    """Return registered providers, configured/health/breaker states, model capabilities, and pricing."""
    provider_health = await registry.health_check()
    breaker_stats = await circuit_breaker_registry.get_all_stats()

    providers_data = []
    models_catalogue = []

    for name in sorted(registry._providers.keys()):
        provider = registry._providers[name]
        configured = provider.is_configured()
        healthy = bool(provider_health.get(name, False))
        breaker = await circuit_breaker_registry.get_breaker(name)
        b_state = (await breaker.get_state()).value
        b_info = breaker_stats.get(name) or {
            "provider": name,
            "state": b_state,
            "failure_count": 0,
            "failure_threshold": reliability_cfg.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
        }
        caps = provider.get_capabilities() if hasattr(provider, "get_capabilities") else []
        providers_data.append({
            "name": name,
            "configured": configured,
            "healthy": healthy,
            "model_count": len(caps),
            "circuit_breaker": b_info,
        })
        for cap in caps:
            price = lookup_model_price(cap.model_id)
            models_catalogue.append({
                "provider": name,
                "model": cap.model_id,
                "configured": configured,
                "healthy": healthy,
                "circuit_breaker_state": b_state,
                "context_window": cap.context_window,
                "supports_streaming": cap.supports_streaming,
                "supported_parameters": list(cap.supported_parameters or []),
                "task_suitability": (
                    list(cap.task_suitability.keys())
                    if isinstance(cap.task_suitability, dict)
                    else list(cap.task_suitability or [])
                ),
                "pricing": (
                    {
                        "known": True,
                        "input_per_1m": price.input_per_1m,
                        "output_per_1m": price.output_per_1m,
                        "source": "mock_zero" if name == "mock" else "configured",
                    }
                    if price is not None
                    else {
                        "known": False,
                        "input_per_1m": None,
                        "output_per_1m": None,
                        "source": "unknown_pricing",
                    }
                ),
            })

    return {
        "providers": providers_data,
        "models": models_catalogue,
    }


@usage_router.get("/routing/config")
async def get_admin_routing_config():
    """Return active routing policy, reliability policy, and exact-cache configuration."""
    policy = registry._router_engine._policy
    return {
        "routing": {
            "strategy": policy.strategy.value,
            "default_provider": policy.default_provider,
            "default_model": policy.default_model,
            "provider_priorities": dict(policy.provider_priorities),
            "task_category_mapping": dict(policy.task_category_mapping),
            "allow_mock": policy.allow_mock_routing,
            "lookback_hours": config.ROUTING_LOOKBACK_HOURS,
            "min_samples": config.ROUTING_MIN_SAMPLES,
            "profile_ttl_seconds": config.ROUTING_PROFILE_TTL_SECONDS,
            "expose_headers": config.EXPOSE_ROUTING_HEADERS,
        },
        "reliability": {
            "enabled": reliability_cfg.RELIABILITY_ENABLED,
            "max_retry_attempts": reliability_cfg.MAX_RETRY_ATTEMPTS,
            "initial_retry_delay_seconds": reliability_cfg.INITIAL_RETRY_DELAY_SECONDS,
            "max_retry_delay_seconds": reliability_cfg.MAX_RETRY_DELAY_SECONDS,
            "retry_jitter": reliability_cfg.RETRY_JITTER,
            "request_deadline_seconds": reliability_cfg.REQUEST_DEADLINE_SECONDS,
            "max_fallback_attempts": reliability_cfg.MAX_FALLBACK_ATTEMPTS,
            "fallback_on_explicit": reliability_cfg.FALLBACK_ON_EXPLICIT,
            "allow_mock_fallback": reliability_cfg.ALLOW_MOCK_FALLBACK,
            "circuit_breaker_failure_threshold": reliability_cfg.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            "circuit_breaker_recovery_seconds": reliability_cfg.CIRCUIT_BREAKER_RECOVERY_SECONDS,
            "circuit_breaker_half_open_probes": reliability_cfg.CIRCUIT_BREAKER_HALF_OPEN_PROBES,
        },
        "cache": exact_cache.stats(),
    }
