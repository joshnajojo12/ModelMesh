"""Circuit breaker implementation for provider fault isolation."""

import asyncio
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Optional

from app.reliability.config import (
    CIRCUIT_BREAKER_FAILURE_THRESHOLD,
    CIRCUIT_BREAKER_RECOVERY_SECONDS,
    CIRCUIT_BREAKER_HALF_OPEN_PROBES,
)
from app.errors import ProviderError


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"        # Normal operation, requests allowed
    OPEN = "open"            # Failing, requests blocked
    HALF_OPEN = "half_open"  # Testing recovery, limited probes allowed


@dataclass
class CircuitBreakerStats:
    """Statistics for a circuit breaker."""
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: Optional[float] = None
    last_state_change: float = field(default_factory=time.monotonic)
    half_open_probes: int = 0
    active_half_open_probes: int = 0
    total_requests: int = 0
    total_failures: int = 0
    total_successes: int = 0


def _is_non_availability_error(error: BaseException) -> bool:
    """Return True for cancellations or client/validation errors that should not trip the breaker."""
    if isinstance(error, asyncio.CancelledError):
        return True
    if isinstance(error, ProviderError):
        if error.error_type in ("authentication_error", "invalid_request_error", "not_found_error"):
            return True
        if not error.retryable:
            return True
    return False


class CircuitBreaker:
    """
    Circuit breaker per provider to prevent cascading failures.

    Records outcomes per exhausted logical provider execution (not per individual retry).
    Uses monotonic time for elapsed recovery windows and bounds concurrent HALF_OPEN probes.

    Transitions:
    - CLOSED -> OPEN: failure_count >= threshold
    - OPEN -> HALF_OPEN: recovery_timeout elapsed
    - HALF_OPEN -> CLOSED: half_open_probes consecutive successful probes
    - HALF_OPEN -> OPEN: any eligible provider failure
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = CIRCUIT_BREAKER_FAILURE_THRESHOLD,
        recovery_seconds: float = CIRCUIT_BREAKER_RECOVERY_SECONDS,
        half_open_probes: int = CIRCUIT_BREAKER_HALF_OPEN_PROBES,
    ):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if recovery_seconds <= 0:
            raise ValueError("recovery_seconds must be positive")
        if half_open_probes < 1:
            raise ValueError("half_open_probes must be at least 1")

        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self.half_open_probes = half_open_probes

        self._stats = CircuitBreakerStats()
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        """Get current circuit state, checking for OPEN -> HALF_OPEN transition."""
        return self._get_state()

    async def get_state(self) -> CircuitState:
        """Get current circuit state asynchronously."""
        async with self._lock:
            return self._get_state()

    def _get_state(self) -> CircuitState:
        """Get current state, handling OPEN -> HALF_OPEN transition via monotonic clock."""
        if self._stats.state == CircuitState.OPEN:
            if (
                self._stats.last_failure_time is not None
                and time.monotonic() - self._stats.last_failure_time >= self.recovery_seconds
            ):
                self._stats.state = CircuitState.HALF_OPEN
                self._stats.half_open_probes = 0
                self._stats.active_half_open_probes = 0
                self._stats.last_state_change = time.monotonic()
        return self._stats.state

    def is_available(self) -> bool:
        """Synchronous availability check (use acquire_permission() for async probe reservation)."""
        state = self.state
        if state == CircuitState.CLOSED:
            return True
        if state == CircuitState.HALF_OPEN:
            return (
                self._stats.half_open_probes + self._stats.active_half_open_probes
                < self.half_open_probes
            )
        return False

    async def acquire_permission(self) -> bool:
        """
        Check availability and reserve a HALF_OPEN probe slot if applicable.

        Does not hold the lock across network calls; callers must subsequently
        invoke record_success(), record_failure(), or release_probe().
        """
        async with self._lock:
            state = self._get_state()
            if state == CircuitState.CLOSED:
                return True
            if state == CircuitState.HALF_OPEN:
                if (
                    self._stats.half_open_probes + self._stats.active_half_open_probes
                    < self.half_open_probes
                ):
                    self._stats.active_half_open_probes += 1
                    return True
                return False
            return False

    async def release_probe(self) -> None:
        """Release an in-flight HALF_OPEN probe slot after cancellation or non-provider error."""
        async with self._lock:
            if self._stats.state == CircuitState.HALF_OPEN and self._stats.active_half_open_probes > 0:
                self._stats.active_half_open_probes -= 1

    async def record_success(self) -> None:
        """Record a successful provider execution."""
        async with self._lock:
            self._stats.total_requests += 1
            self._stats.total_successes += 1

            state = self._get_state()
            if state == CircuitState.CLOSED:
                self._stats.failure_count = 0
            elif state == CircuitState.HALF_OPEN:
                self._stats.active_half_open_probes = max(0, self._stats.active_half_open_probes - 1)
                self._stats.half_open_probes += 1
                if self._stats.half_open_probes >= self.half_open_probes:
                    self._stats.state = CircuitState.CLOSED
                    self._stats.failure_count = 0
                    self._stats.success_count = 0
                    self._stats.half_open_probes = 0
                    self._stats.active_half_open_probes = 0
                    self._stats.last_state_change = time.monotonic()

    async def record_failure(self, error: BaseException) -> None:
        """Record a failed execution; ignores client errors and cancellations."""
        async with self._lock:
            state = self._get_state()

            if _is_non_availability_error(error):
                if state == CircuitState.HALF_OPEN and self._stats.active_half_open_probes > 0:
                    self._stats.active_half_open_probes -= 1
                return

            self._stats.total_requests += 1
            self._stats.total_failures += 1

            now = time.monotonic()
            if state == CircuitState.CLOSED:
                self._stats.failure_count += 1
                self._stats.last_failure_time = now
                if self._stats.failure_count >= self.failure_threshold:
                    self._stats.state = CircuitState.OPEN
                    self._stats.last_state_change = now

            elif state == CircuitState.HALF_OPEN:
                self._stats.active_half_open_probes = 0
                self._stats.half_open_probes = 0
                self._stats.state = CircuitState.OPEN
                self._stats.last_failure_time = now
                self._stats.last_state_change = now

    async def get_stats(self) -> dict:
        """Get circuit breaker statistics."""
        async with self._lock:
            state = self._get_state()
            return {
                "name": self.name,
                "state": state.value,
                "failure_count": self._stats.failure_count,
                "failure_threshold": self.failure_threshold,
                "recovery_seconds": self.recovery_seconds,
                "half_open_probes": self.half_open_probes,
                "active_half_open_probes": self._stats.active_half_open_probes,
                "total_requests": self._stats.total_requests,
                "total_failures": self._stats.total_failures,
                "total_successes": self._stats.total_successes,
                "last_failure_time": self._stats.last_failure_time,
                "last_state_change": self._stats.last_state_change,
            }

    async def reset(self) -> None:
        """Manually reset the circuit breaker."""
        async with self._lock:
            self._stats = CircuitBreakerStats()


class CircuitBreakerRegistry:
    """Registry of circuit breakers per provider."""

    def __init__(self):
        self._breakers: Dict[str, CircuitBreaker] = {}
        self._lock = asyncio.Lock()

    async def get_breaker(self, provider_name: str) -> CircuitBreaker:
        """Get or create a circuit breaker for a provider."""
        async with self._lock:
            if provider_name not in self._breakers:
                self._breakers[provider_name] = CircuitBreaker(name=provider_name)
            return self._breakers[provider_name]

    def get_breaker_sync(self, provider_name: str) -> Optional[CircuitBreaker]:
        """Non-blocking lookup of an existing breaker for synchronous routing checks."""
        return self._breakers.get(provider_name)

    async def get_all_stats(self) -> dict:
        """Get stats for all circuit breakers."""
        async with self._lock:
            breakers = list(self._breakers.items())
        return {name: await breaker.get_stats() for name, breaker in breakers}

    async def reset_all(self) -> None:
        """Reset all circuit breakers."""
        async with self._lock:
            breakers = list(self._breakers.values())
        for breaker in breakers:
            await breaker.reset()


# Global circuit breaker registry
circuit_breaker_registry = CircuitBreakerRegistry()
