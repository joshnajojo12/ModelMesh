"""Retry policy implementation with exponential backoff and jitter."""

import asyncio
import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar, Awaitable

from app.errors import ProviderError
from app.reliability.config import (
    MAX_RETRY_ATTEMPTS,
    INITIAL_RETRY_DELAY_SECONDS,
    MAX_RETRY_DELAY_SECONDS,
    RETRY_JITTER,
)

T = TypeVar("T")


def parse_retry_after(retry_after: str) -> Optional[float]:
    """
    Parse Retry-After header value.

    Args:
        retry_after: Header value (seconds or HTTP-date)

    Returns:
        Non-negative finite delay in seconds, or None if parsing fails
    """
    if not retry_after:
        return None
    try:
        delay = float(retry_after)
        if not math.isfinite(delay):
            return None
        return max(0.0, delay)
    except ValueError:
        try:
            from email.utils import parsedate_to_datetime
            retry_date = parsedate_to_datetime(retry_after)
            delay = retry_date.timestamp() - time.time()
            return max(0.0, delay)
        except Exception:
            return None


@dataclass
class RetryAttempt:
    """Information about a retry attempt."""
    attempt: int
    max_attempts: int
    delay_seconds: float
    error: Exception
    provider: str
    model: str


class RetryPolicy:
    """
    Retry policy with exponential backoff and jitter.

    `max_attempts` represents total attempts per target (1 initial + max_attempts - 1 retries).

    Retries transient failures:
    - HTTP 429 (rate limit)
    - HTTP 502, 503, 504
    - Network errors, connection errors, timeouts

    Never retries permanent failures or cancellations:
    - asyncio.CancelledError
    - Invalid credentials (401), permissions (403), insufficient credits (402)
    - Invalid requests (400), unsupported models (404)
    """

    RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
    RETRYABLE_ERROR_TYPES = {"api_error"}
    NON_RETRYABLE_ERROR_TYPES = {
        "authentication_error",
        "invalid_request_error",
        "not_found_error",
    }

    def __init__(
        self,
        max_attempts: int = MAX_RETRY_ATTEMPTS,
        initial_delay: float = INITIAL_RETRY_DELAY_SECONDS,
        max_delay: float = MAX_RETRY_DELAY_SECONDS,
        jitter: float = RETRY_JITTER,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if initial_delay <= 0:
            raise ValueError("initial_delay must be positive")
        if max_delay < initial_delay:
            raise ValueError("max_delay must be >= initial_delay")
        if not 0 <= jitter <= 1:
            raise ValueError("jitter must be between 0 and 1")

        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.jitter = jitter

    def is_retryable(self, error: BaseException) -> bool:
        """Determine if an error is eligible for retry."""
        if isinstance(error, asyncio.CancelledError):
            return False

        # Explicit non-retryable flag takes precedence over generic error_type
        if getattr(error, "retryable", None) is False:
            return False

        error_type = getattr(error, "error_type", None)
        if error_type in self.NON_RETRYABLE_ERROR_TYPES:
            return False

        status_code = getattr(error, "status_code", None)
        if status_code is not None:
            if 400 <= status_code < 500 and status_code != 429:
                return False
            if status_code in self.RETRYABLE_STATUS_CODES:
                return True

        if getattr(error, "retryable", None) is True:
            return True

        if error_type in self.RETRYABLE_ERROR_TYPES:
            return True

        if isinstance(error, (asyncio.TimeoutError, ConnectionError, OSError)):
            return True

        try:
            import httpx
            if isinstance(error, (httpx.TimeoutException, httpx.RequestError)):
                return True
        except ImportError:
            pass

        return False

    def calculate_delay(self, attempt: int) -> float:
        """Calculate delay with exponential backoff and symmetric jitter."""
        delay = min(self.initial_delay * (2 ** attempt), self.max_delay)
        jitter_amount = delay * self.jitter
        delay += random.uniform(-jitter_amount, jitter_amount)
        return max(0.0, delay)

    def _compute_retry_delay(self, error: Exception, attempt: int) -> float:
        """Determine delay from Retry-After header (if valid) or exponential backoff."""
        headers = getattr(error, "headers", None)
        if headers:
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
            if retry_after:
                parsed = parse_retry_after(retry_after)
                if parsed is not None:
                    return parsed
        return self.calculate_delay(attempt)

    async def execute(
        self,
        func: Callable[..., Awaitable[T]],
        *args,
        provider: str = "unknown",
        model: str = "unknown",
        on_retry: Optional[Callable[[RetryAttempt], Awaitable[None]]] = None,
        deadline: Optional[float] = None,
        on_deadline_exceeded: Optional[Callable[[], None]] = None,
        **kwargs,
    ) -> T:
        """
        Execute an async function with retry logic bounded by optional monotonic deadline.

        Args:
            func: Async function to execute
            *args: Positional arguments for func
            provider: Provider name for logging
            model: Model name for logging
            on_retry: Optional async callback before sleeping for a retry
            deadline: Optional monotonic timestamp beyond which execution must not continue
            on_deadline_exceeded: Optional callback invoked when deadline is reached
            **kwargs: Keyword arguments for func
        """
        last_error: Optional[Exception] = None

        for attempt in range(self.max_attempts):
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if on_deadline_exceeded:
                        on_deadline_exceeded()
                    raise ProviderError(
                        message="Request deadline exceeded",
                        status_code=504,
                        retryable=False,
                        error_type="api_error",
                    )
            else:
                remaining = None

            try:
                if remaining is not None:
                    return await asyncio.wait_for(func(*args, **kwargs), timeout=remaining)
                return await func(*args, **kwargs)
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError as e:
                if deadline is not None and time.monotonic() >= deadline:
                    if on_deadline_exceeded:
                        on_deadline_exceeded()
                    raise ProviderError(
                        message="Request deadline exceeded",
                        status_code=504,
                        retryable=False,
                        error_type="api_error",
                    ) from e
                last_error = e
            except Exception as e:
                last_error = e

            if attempt == self.max_attempts - 1 or not self.is_retryable(last_error):
                break

            delay = self._compute_retry_delay(last_error, attempt)

            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or delay >= remaining:
                    if on_deadline_exceeded:
                        on_deadline_exceeded()
                    raise ProviderError(
                        message="Request deadline exceeded",
                        status_code=504,
                        retryable=False,
                        error_type="api_error",
                    ) from last_error

            if on_retry:
                await on_retry(RetryAttempt(
                    attempt=attempt + 1,
                    max_attempts=self.max_attempts,
                    delay_seconds=delay,
                    error=last_error,
                    provider=provider,
                    model=model,
                ))

            if delay > 0:
                await asyncio.sleep(delay)

        assert last_error is not None
        raise last_error


# Global default retry policy
default_retry_policy = RetryPolicy()
