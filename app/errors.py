"""Error definitions and OpenAI-style error formatting."""

from typing import Optional


class ProviderError(Exception):
    """Provider-level error with standardized fields."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        retryable: bool = True,
        error_type: str = "api_error",
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.error_type = error_type


class AuthenticationError(Exception):
    """Authentication error with OpenAI-compatible fields."""

    def __init__(
        self,
        message: str,
        status_code: int = 401,
        code: str = "invalid_api_key",
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


class RateLimitError(Exception):
    """Rate limit or quota exceeded error with OpenAI-compatible fields and Retry-After."""

    def __init__(
        self,
        message: str,
        status_code: int = 429,
        error_type: str = "rate_limit_error",
        code: str = "rate_limit_exceeded",
        retry_after: Optional[int] = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.retry_after = retry_after


def format_openai_error(
    message: str,
    error_type: str = "api_error",
    param: Optional[str] = None,
    code: Optional[str] = None,
) -> dict:
    """Create OpenAI-style error response envelope."""
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


# Error type constants
ERROR_INVALID_REQUEST = "invalid_request_error"
ERROR_API = "api_error"
ERROR_NOT_FOUND = "not_found_error"
ERROR_AUTHENTICATION = "authentication_error"