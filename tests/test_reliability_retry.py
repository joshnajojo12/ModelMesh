"""Tests for retry policy."""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.reliability.retry import RetryPolicy, default_retry_policy, RetryAttempt, parse_retry_after
from app.errors import ProviderError


class TestParseRetryAfter:
    """Tests for parsing Retry-After headers."""

    def test_parse_seconds(self):
        """Parse integer seconds."""
        assert parse_retry_after("5") == 5.0
        assert parse_retry_after("10") == 10.0

    def test_parse_float_seconds(self):
        """Parse float seconds."""
        assert parse_retry_after("1.5") == 1.5

    def test_parse_http_date(self):
        """Parse HTTP-date format (RFC 7231)."""
        # This test requires a future date
        import time
        from email.utils import formatdate
        future = time.time() + 60
        http_date = formatdate(future, usegmt=True)
        result = parse_retry_after(http_date)
        assert result is not None
        assert 55 <= result <= 65  # Approximately 60 seconds

    def test_parse_invalid(self):
        """Parse invalid value returns None."""
        assert parse_retry_after("invalid") is None
        assert parse_retry_after("") is None


class TestRetryPolicy:
    """Tests for RetryPolicy class."""

    def test_init_valid(self):
        """Test valid initialization."""
        policy = RetryPolicy(max_attempts=3, initial_delay=0.5, max_delay=10.0, jitter=0.2)
        assert policy.max_attempts == 3
        assert policy.initial_delay == 0.5
        assert policy.max_delay == 10.0
        assert policy.jitter == 0.2

    def test_init_invalid_max_attempts(self):
        """Test invalid max_attempts raises."""
        with pytest.raises(ValueError):
            RetryPolicy(max_attempts=0)

    def test_init_invalid_initial_delay(self):
        """Test invalid initial_delay raises."""
        with pytest.raises(ValueError):
            RetryPolicy(initial_delay=0)

    def test_init_invalid_max_delay(self):
        """Test invalid max_delay raises."""
        with pytest.raises(ValueError):
            RetryPolicy(initial_delay=5.0, max_delay=1.0)

    def test_init_invalid_jitter(self):
        """Test invalid jitter raises."""
        with pytest.raises(ValueError):
            RetryPolicy(jitter=1.5)
        with pytest.raises(ValueError):
            RetryPolicy(jitter=-0.1)

    def test_is_retryable_provider_error_retryable_true(self):
        """Test retryable ProviderError with retryable=True."""
        policy = RetryPolicy()
        error = ProviderError("test", retryable=True)
        assert policy.is_retryable(error) is True

    def test_is_retryable_provider_error_retryable_false(self):
        """Test non-retryable ProviderError with error_type=invalid_request_error."""
        policy = RetryPolicy()
        error = ProviderError("test", retryable=False, error_type="invalid_request_error")
        assert policy.is_retryable(error) is False

    def test_is_retryable_provider_error_error_type(self):
        """Test retryable based on error_type."""
        policy = RetryPolicy()
        error = ProviderError("test", error_type="api_error")
        assert policy.is_retryable(error) is True

        error = ProviderError("test", error_type="authentication_error")
        assert policy.is_retryable(error) is False

        error = ProviderError("test", error_type="invalid_request_error")
        assert policy.is_retryable(error) is False

        error = ProviderError("test", error_type="not_found_error")
        assert policy.is_retryable(error) is False

    def test_is_retryable_status_codes(self):
        """Test retryable based on status codes."""
        policy = RetryPolicy()

        # Retryable status codes
        for code in [429, 502, 503, 504]:
            error = ProviderError("test", status_code=code)
            assert policy.is_retryable(error) is True, f"Status {code} should be retryable"

        # Non-retryable 4xx codes
        for code in [400, 401, 403, 404]:
            error = ProviderError("test", status_code=code, error_type="invalid_request_error")
            assert policy.is_retryable(error) is False, f"Status {code} should not be retryable"

        # 500 is retryable (not in non-retryable list)
        error = ProviderError("test", status_code=500)
        assert policy.is_retryable(error) is True

    def test_is_retryable_asyncio_timeout(self):
        """Test asyncio.TimeoutError is retryable."""
        policy = RetryPolicy()
        error = asyncio.TimeoutError("timeout")
        assert policy.is_retryable(error) is True

    def test_is_retryable_connection_error(self):
        """Test ConnectionError is retryable."""
        policy = RetryPolicy()
        error = ConnectionError("connection failed")
        assert policy.is_retryable(error) is True

    def test_is_retryable_os_error(self):
        """Test OSError is retryable."""
        policy = RetryPolicy()
        error = OSError("os error")
        assert policy.is_retryable(error) is True

    def test_calculate_delay_exponential_backoff(self):
        """Test exponential backoff calculation."""
        policy = RetryPolicy(initial_delay=1.0, max_delay=10.0, jitter=0.0)

        assert policy.calculate_delay(0) == 1.0
        assert policy.calculate_delay(1) == 2.0
        assert policy.calculate_delay(2) == 4.0
        assert policy.calculate_delay(3) == 8.0
        assert policy.calculate_delay(4) == 10.0  # Capped at max_delay

    def test_calculate_delay_jitter(self):
        """Test jitter is applied."""
        policy = RetryPolicy(initial_delay=1.0, max_delay=10.0, jitter=0.1)

        # Run multiple times to verify jitter produces variation
        delays = [policy.calculate_delay(0) for _ in range(100)]
        assert min(delays) >= 0.9  # 1.0 - 10%
        assert max(delays) <= 1.1  # 1.0 + 10%

    def test_execute_success_first_attempt(self):
        """Test successful execution on first attempt."""
        policy = RetryPolicy(max_attempts=3)
        mock_func = AsyncMock(return_value="success")

        result = asyncio.run(policy.execute(mock_func, provider="test", model="test"))

        assert result == "success"
        assert mock_func.call_count == 1

    def test_execute_success_after_retry(self):
        """Test successful execution after retry."""
        policy = RetryPolicy(max_attempts=3, initial_delay=0.01, jitter=0.0)
        mock_func = AsyncMock(side_effect=[ProviderError("fail", retryable=True), "success"])

        result = asyncio.run(policy.execute(mock_func, provider="test", model="test"))

        assert result == "success"
        assert mock_func.call_count == 2

    def test_execute_fails_after_max_attempts(self):
        """Test failure after max attempts exhausted."""
        policy = RetryPolicy(max_attempts=3, initial_delay=0.01, jitter=0.0)
        mock_func = AsyncMock(side_effect=ProviderError("fail", retryable=True))

        with pytest.raises(ProviderError):
            asyncio.run(policy.execute(mock_func, provider="test", model="test"))

        assert mock_func.call_count == 3

    def test_execute_non_retryable_error_no_retry(self):
        """Test non-retryable error doesn't retry."""
        policy = RetryPolicy(max_attempts=3, initial_delay=0.01)
        mock_func = AsyncMock(side_effect=ProviderError("auth failed", retryable=False, error_type="authentication_error"))

        with pytest.raises(ProviderError) as exc_info:
            asyncio.run(policy.execute(mock_func, provider="test", model="test"))

        assert exc_info.value.error_type == "authentication_error"
        assert mock_func.call_count == 1

    def test_execute_on_retry_callback(self):
        """Test on_retry callback is called."""
        policy = RetryPolicy(max_attempts=3, initial_delay=0.01, jitter=0.0)
        mock_func = AsyncMock(side_effect=[ProviderError("fail", retryable=True), "success"])
        on_retry = AsyncMock()

        result = asyncio.run(policy.execute(mock_func, provider="test", model="test", on_retry=on_retry))

        assert result == "success"
        assert on_retry.call_count == 1
        call_args = on_retry.call_args[0][0]
        assert isinstance(call_args, RetryAttempt)
        assert call_args.attempt == 1
        assert call_args.max_attempts == 3
        assert call_args.provider == "test"
        assert call_args.model == "test"

    def test_retry_after_header_respected(self):
        """Test Retry-After header is respected."""
        policy = RetryPolicy(max_attempts=3, initial_delay=10.0, jitter=0.0)

        # Create error with Retry-After header
        error = ProviderError("rate limited", status_code=429)
        error.headers = {"retry-after": "0.5"}

        mock_func = AsyncMock(side_effect=[error, "success"])

        import time
        start = time.time()
        result = asyncio.run(policy.execute(mock_func, provider="test", model="test"))
        elapsed = time.time() - start

        assert result == "success"
        # Should wait ~0.5s (from Retry-After) not 10s (exponential backoff)
        assert elapsed < 2.0


class TestDefaultRetryPolicy:
    """Tests for default retry policy."""

    def test_default_policy_exists(self):
        """Test default retry policy is configured."""
        assert default_retry_policy is not None
        assert isinstance(default_retry_policy, RetryPolicy)
        assert default_retry_policy.max_attempts >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])