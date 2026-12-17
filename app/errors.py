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