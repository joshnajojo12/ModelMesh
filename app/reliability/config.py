"""Reliability configuration."""

from app.config import (
    _get_env_bool,
    _get_env_int,
    _get_env_float,
    _get_env_str,
)


# Reliability enabled/disabled
RELIABILITY_ENABLED = _get_env_bool("RELIABILITY_ENABLED", True)

# Retry configuration
MAX_RETRY_ATTEMPTS = _get_env_int("MAX_RETRY_ATTEMPTS", 3)
INITIAL_RETRY_DELAY_SECONDS = _get_env_float("INITIAL_RETRY_DELAY_SECONDS", 0.5)
MAX_RETRY_DELAY_SECONDS = _get_env_float("MAX_RETRY_DELAY_SECONDS", 10.0)
RETRY_JITTER = _get_env_float("RETRY_JITTER", 0.2)

# Circuit breaker configuration
CIRCUIT_BREAKER_FAILURE_THRESHOLD = _get_env_int("CIRCUIT_BREAKER_FAILURE_THRESHOLD", 5)
CIRCUIT_BREAKER_RECOVERY_SECONDS = _get_env_float("CIRCUIT_BREAKER_RECOVERY_SECONDS", 30.0)
CIRCUIT_BREAKER_HALF_OPEN_PROBES = _get_env_int("CIRCUIT_BREAKER_HALF_OPEN_PROBES", 3)

# Fallback configuration
MAX_FALLBACK_ATTEMPTS = _get_env_int("MAX_FALLBACK_ATTEMPTS", 3)
FALLBACK_ON_EXPLICIT = _get_env_bool("FALLBACK_ON_EXPLICIT", False)
ALLOW_MOCK_FALLBACK = _get_env_bool("ALLOW_MOCK_FALLBACK", False)

# Request deadline
REQUEST_DEADLINE_SECONDS = _get_env_float("REQUEST_DEADLINE_SECONDS", 60.0)

# Validation
if MAX_RETRY_ATTEMPTS < 1:
    raise ValueError("MAX_RETRY_ATTEMPTS must be at least 1")
if INITIAL_RETRY_DELAY_SECONDS <= 0:
    raise ValueError("INITIAL_RETRY_DELAY_SECONDS must be positive")
if MAX_RETRY_DELAY_SECONDS < INITIAL_RETRY_DELAY_SECONDS:
    raise ValueError("MAX_RETRY_DELAY_SECONDS must be >= INITIAL_RETRY_DELAY_SECONDS")
if not 0 <= RETRY_JITTER <= 1:
    raise ValueError("RETRY_JITTER must be between 0 and 1")
if CIRCUIT_BREAKER_FAILURE_THRESHOLD < 1:
    raise ValueError("CIRCUIT_BREAKER_FAILURE_THRESHOLD must be at least 1")
if CIRCUIT_BREAKER_RECOVERY_SECONDS <= 0:
    raise ValueError("CIRCUIT_BREAKER_RECOVERY_SECONDS must be positive")
if CIRCUIT_BREAKER_HALF_OPEN_PROBES < 1:
    raise ValueError("CIRCUIT_BREAKER_HALF_OPEN_PROBES must be at least 1")
if MAX_FALLBACK_ATTEMPTS < 0:
    raise ValueError("MAX_FALLBACK_ATTEMPTS must be non-negative")
if REQUEST_DEADLINE_SECONDS <= 0:
    raise ValueError("REQUEST_DEADLINE_SECONDS must be positive")