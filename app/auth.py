"""Gateway and administrative authentication for ModelMesh."""

from dataclasses import dataclass
import secrets
from typing import Optional
from urllib.parse import urlparse
from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

import app.config as config
from app.config import (
    REQUIRE_AUTH,
    API_KEY_HASHES,
    _verify_key,
    _hash_key,
)
from app.errors import format_openai_error
from app.storage.sqlite import APIKeyRecord
import app.storage.sqlite as sqlite_storage

# Public endpoints that don't require authentication
PUBLIC_PATHS = {
    "/health",
    "/ready",
    "/dev/api-key",
    "/docs",
    "/openapi.json",
    "/redoc",
}

ADMIN_PREFIX = "/admin"

# Optional override hook for tests (otherwise reads dynamically from app.config)
ADMIN_API_KEY_HASH: Optional[str] = None


@dataclass
class AuthContext:
    """Authentication context attached to validated gateway requests."""

    authenticated: bool
    source: str  # "persistent" | "env_compat" | "dev_unauthenticated"
    key_record: Optional[APIKeyRecord] = None


def _get_admin_key_hash() -> Optional[str]:
    """
    Return configured administrative key hash, or None if not configured (fail-closed).

    Precedence:
    1. Test override hook ``app.auth.ADMIN_API_KEY_HASH`` (when non-empty).
    2. Explicit ``config.ADMIN_API_KEY_HASH`` (populated from ADMIN_API_KEY_HASH or ADMIN_API_KEY).
    3. Runtime ``SHA-256(clean(config.ADMIN_API_KEY))`` fallback.
    """
    override_hash = config.clean_secret_value(ADMIN_API_KEY_HASH)
    if override_hash:
        return override_hash

    cfg_hash = config.clean_secret_value(getattr(config, "ADMIN_API_KEY_HASH", None))
    if cfg_hash:
        return cfg_hash

    cfg_key = config.clean_secret_value(getattr(config, "ADMIN_API_KEY", ""))
    if cfg_key:
        return _hash_key(cfg_key)
    return None


def _get_store():
    """Return active APIKeyStore instance."""
    return sqlite_storage.api_key_store


def _error_response(status_code: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=format_openai_error(
            message=message,
            error_type="authentication_error",
            code=code,
        ),
    )


_PROXY_FORWARDING_HEADERS = (
    "x-forwarded-for",
    "forwarded",
    "x-real-ip",
    "cf-connecting-ip",
    "true-client-ip",
    "x-forwarded-host",
)


def is_local_dashboard_auth_bypass_active(request: Request) -> bool:
    """
    Allow unauthenticated local dashboard access ONLY when ALL conditions hold:
    1. DASHBOARD_ENABLED is True and DASHBOARD_LOCAL_NO_AUTH is True.
    2. APP_ENV == 'development' (never in staging or production).
    3. Configured server bind HOST is strictly loopback (127.0.0.1 / localhost / ::1).
    4. Request carries no reverse-proxy forwarding headers.
    5. Peer TCP client IP (request.client.host) and Host header are strictly loopback.
    6. If an Origin header is supplied, its hostname is also strictly loopback.
    """
    if not getattr(config, "DASHBOARD_ENABLED", True):
        return False
    if str(getattr(config, "APP_ENV", "development")).strip().lower() != "development":
        return False
    if not getattr(config, "DASHBOARD_LOCAL_NO_AUTH", True):
        return False
    if not config.is_loopback_host(getattr(config, "HOST", "")):
        return False

    for hdr in _PROXY_FORWARDING_HEADERS:
        if hdr in request.headers:
            return False

    client_host = request.client.host if request.client else ""
    if not config.is_loopback_host(client_host):
        return False

    if not config.is_loopback_host(request.headers.get("host")):
        return False

    origin = request.headers.get("origin")
    if origin:
        parsed = urlparse(origin)
        if not config.is_loopback_host(parsed.hostname):
            return False

    return True


def _verify_admin_token(auth_header: Optional[str]) -> Optional[JSONResponse]:
    """
    Validate administrative Bearer credential.
    Always fails closed when administrative authentication is not configured.
    """
    admin_hash = _get_admin_key_hash()
    if not admin_hash:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Administrative authentication is not configured",
            "admin_auth_not_configured",
        )

    if not auth_header:
        return _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "Missing Authorization header",
            "missing_admin_api_key",
        )

    if not auth_header.startswith("Bearer "):
        return _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid Authorization header format. Expected 'Bearer <key>'",
            "invalid_auth_format",
        )

    provided_key = config.clean_secret_value(auth_header[7:])
    if not provided_key:
        return _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid administrative API key",
            "invalid_admin_api_key",
        )

    provided_hash = _hash_key(provided_key)
    if not secrets.compare_digest(provided_hash, admin_hash):
        return _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid administrative API key",
            "invalid_admin_api_key",
        )

    return None


def _authenticate_gateway_header(auth_header: Optional[str]) -> tuple[Optional[AuthContext], Optional[JSONResponse]]:
    """
    Authenticate a /v1 gateway request.

    Precedence when Authorization Bearer token is supplied:
    1. Reject administrative credentials (admin keys must not act as gateway keys).
    2. Persistent SQLite gateway keys (active, non-revoked, non-expired).
    3. Compatibility env/file/dev keys in API_KEY_HASHES (when REQUIRE_AUTH is enabled).
    """
    admin_hash = _get_admin_key_hash()

    if not REQUIRE_AUTH:
        if auth_header and auth_header.startswith("Bearer "):
            token = config.clean_secret_value(auth_header[7:])
            if admin_hash and token and secrets.compare_digest(_hash_key(token), admin_hash):
                return None, _error_response(
                    status.HTTP_401_UNAUTHORIZED,
                    "Administrative credentials cannot be used for gateway requests",
                    "invalid_api_key",
                )
            if token:
                record, err_code = _get_store().authenticate_key(token)
                if err_code == "key_revoked":
                    return None, _error_response(
                        status.HTTP_401_UNAUTHORIZED,
                        "API key has been revoked",
                        "key_revoked",
                    )
                if err_code == "key_expired":
                    return None, _error_response(
                        status.HTTP_401_UNAUTHORIZED,
                        "API key has expired",
                        "key_expired",
                    )
                if record is not None:
                    return AuthContext(authenticated=True, source="persistent", key_record=record), None
        return AuthContext(authenticated=False, source="dev_unauthenticated", key_record=None), None

    if not auth_header:
        return None, _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "Missing Authorization header",
            "invalid_api_key",
        )

    if not auth_header.startswith("Bearer "):
        return None, _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid Authorization header format. Expected 'Bearer <key>'",
            "invalid_api_key",
        )

    api_key = config.clean_secret_value(auth_header[7:])
    if not api_key:
        return None, _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid API key",
            "invalid_api_key",
        )

    # Admin credentials cannot be used on gateway endpoints
    if admin_hash and secrets.compare_digest(_hash_key(api_key), admin_hash):
        return None, _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "Administrative credentials cannot be used for gateway requests",
            "invalid_api_key",
        )

    # 1. Persistent gateway keys take precedence
    record, err_code = _get_store().authenticate_key(api_key)
    if err_code == "key_revoked":
        return None, _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "API key has been revoked",
            "key_revoked",
        )
    if err_code == "key_expired":
        return None, _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "API key has expired",
            "key_expired",
        )
    if record is not None:
        return AuthContext(authenticated=True, source="persistent", key_record=record), None

    # 2. Compatibility env/file/dev keys
    for stored_hash in API_KEY_HASHES:
        if _verify_key(api_key, stored_hash):
            return AuthContext(authenticated=True, source="env_compat", key_record=None), None

    return None, _error_response(
        status.HTTP_401_UNAUTHORIZED,
        "Invalid API key",
        "invalid_api_key",
    )


class AuthMiddleware(BaseHTTPMiddleware):
    """Middleware enforcing separate admin auth for /admin/* and gateway auth for /v1/*."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path

        if path == ADMIN_PREFIX or path.startswith(f"{ADMIN_PREFIX}/"):
            if (
                not request.headers.get("Authorization")
                and is_local_dashboard_auth_bypass_active(request)
            ):
                request.state.admin_authenticated = True
                request.state.admin_auth_mode = "local_dev_bypass"
                return await call_next(request)
            err_resp = _verify_admin_token(request.headers.get("Authorization"))
            if err_resp is not None:
                return err_resp
            request.state.admin_authenticated = True
            return await call_next(request)

        if path == "/metrics":
            if not getattr(config, "METRICS_PUBLIC", True):
                err_resp = _verify_admin_token(request.headers.get("Authorization"))
                if err_resp is not None:
                    return err_resp
                request.state.admin_authenticated = True
            return await call_next(request)

        # Static dashboard shell/assets do not contain secrets; all API calls go to /admin/v1/*
        if path == "/dashboard" or path.startswith("/dashboard/"):
            return await call_next(request)

        if path in PUBLIC_PATHS:
            return await call_next(request)

        auth_ctx, err_resp = _authenticate_gateway_header(request.headers.get("Authorization"))
        if err_resp is not None:
            return err_resp

        request.state.auth_context = auth_ctx
        return await call_next(request)


async def verify_api_key(request: Request) -> AuthContext:
    """FastAPI dependency returning authenticated gateway AuthContext."""
    cached = getattr(request.state, "auth_context", None)
    if isinstance(cached, AuthContext):
        return cached

    auth_ctx, err_resp = _authenticate_gateway_header(request.headers.get("Authorization"))
    if err_resp is not None:
        raise HTTPException(
            status_code=err_resp.status_code,
            detail=format_openai_error(
                message="Authentication failed",
                error_type="authentication_error",
                code="invalid_api_key",
            ),
        )
    assert auth_ctx is not None
    return auth_ctx


async def verify_admin_api_key(request: Request) -> bool:
    """FastAPI dependency enforcing separate administrative authentication."""
    if getattr(request.state, "admin_authenticated", False):
        return True
    if not request.headers.get("Authorization") and is_local_dashboard_auth_bypass_active(request):
        return True

    err_resp = _verify_admin_token(request.headers.get("Authorization"))
    if err_resp is not None:
        raise HTTPException(
            status_code=err_resp.status_code,
            detail=format_openai_error(
                message="Administrative authentication failed",
                error_type="authentication_error",
                code="invalid_admin_api_key",
            ),
        )
    return True
