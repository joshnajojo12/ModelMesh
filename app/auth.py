"""Gateway authentication for ModelMesh."""

from typing import Optional
from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from app.config import (
    REQUIRE_AUTH,
    API_KEY_HASHES,
    DEV_API_KEY,
    _verify_key,
    _hash_key,
)
from app.errors import format_openai_error, ERROR_API, ERROR_INVALID_REQUEST

# Public endpoints that don't require authentication
PUBLIC_PATHS = {
    "/health",
    "/dev/api-key",
    "/docs",
    "/openapi.json",
    "/redoc",
}


class AuthMiddleware(BaseHTTPMiddleware):
    """Middleware to validate ModelMesh virtual API keys."""

    async def dispatch(self, request: Request, call_next):
        # Skip authentication for public paths
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        # Skip authentication if not required
        if not REQUIRE_AUTH:
            return await call_next(request)

        # Check for Authorization header
        auth_header = request.headers.get("Authorization")
        if not auth_header:
            return self._unauthorized_response("Missing Authorization header")

        # Parse Bearer token
        if not auth_header.startswith("Bearer "):
            return self._unauthorized_response("Invalid Authorization header format. Expected 'Bearer <key>'")

        api_key = auth_header[7:]  # Remove "Bearer " prefix

        # Verify the API key
        if not self._verify_api_key(api_key):
            return self._unauthorized_response("Invalid API key")

        # Key is valid, proceed with request
        return await call_next(request)

    def _verify_api_key(self, api_key: str) -> bool:
        """Verify an API key against stored hashes."""
        for stored_hash in API_KEY_HASHES:
            if _verify_key(api_key, stored_hash):
                return True
        return False

    def _unauthorized_response(self, message: str) -> JSONResponse:
        """Return 401 Unauthorized with OpenAI-compatible error."""
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content=format_openai_error(
                message=message,
                error_type="authentication_error",
                code="invalid_api_key",
            ),
        )


async def verify_api_key(request: Request) -> str:
    """
    FastAPI dependency to verify API key.
    Returns the verified API key.
    Raises HTTPException if authentication fails.
    """
    if not REQUIRE_AUTH:
        return "dev"  # No auth required in development

    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=format_openai_error(
                message="Missing Authorization header",
                error_type="authentication_error",
                code="missing_api_key",
            ),
        )

    if not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=format_openai_error(
                message="Invalid Authorization header format. Expected 'Bearer <key>'",
                error_type="authentication_error",
                code="invalid_auth_format",
            ),
        )

    api_key = auth_header[7:]  # Remove "Bearer " prefix

    # Verify the key
    for stored_hash in API_KEY_HASHES:
        if _verify_key(api_key, stored_hash):
            return api_key

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=format_openai_error(
            message="Invalid API key",
            error_type="authentication_error",
            code="invalid_api_key",
        ),
    )