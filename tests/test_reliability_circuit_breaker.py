"""Tests for circuit breaker."""

import asyncio
import time
import pytest

from app.reliability.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitState,
    circuit_breaker_registry,
)
from app.errors import ProviderError


class TestCircuitBreaker:
    """Tests for CircuitBreaker class."""

    @pytest.fixture
    def breaker(self):
        """Create a circuit breaker with low threshold for testing."""
        return CircuitBreaker(
            name="test-provider",
            failure_threshold=3,
            recovery_seconds=1.0,
            half_open_probes=2,
        )

    def test_initial_state_closed(self, breaker):
        """Test initial state is CLOSED."""
        assert breaker.state == CircuitState.CLOSED
        assert breaker.is_available() is True

    async def test_record_success_resets_failure_count(self, breaker):
        """Test success resets failure count in CLOSED state."""
        await breaker.record_failure(Exception("error"))
        await breaker.record_failure(Exception("error"))
        assert breaker._stats.failure_count == 2

        await breaker.record_success()
        assert breaker._stats.failure_count == 0

    async def test_transitions_to_open_after_threshold(self, breaker):
        """Test transition to OPEN after failure threshold."""
        for _ in range(3):
            await breaker.record_failure(Exception("error"))

        assert breaker.state == CircuitState.OPEN
        assert breaker.is_available() is False

    async def test_open_blocks_requests(self, breaker):
        """Test OPEN state blocks requests."""
        for _ in range(3):
            await breaker.record_failure(Exception("error"))

        assert breaker.is_available() is False

    async def test_does_not_count_client_errors(self, breaker):
        """Test client errors don't count toward failure threshold."""
        # These should not count
        await breaker.record_failure(ProviderError("auth failed", error_type="authentication_error"))
        await breaker.record_failure(ProviderError("invalid request", error_type="invalid_request_error"))
        await breaker.record_failure(ProviderError("not found", error_type="not_found_error"))

        assert breaker.state == CircuitState.CLOSED
        assert breaker._stats.failure_count == 0

    async def test_does_not_count_non_retryable(self, breaker):
        """Test non-retryable errors don't count."""
        error = ProviderError("permanent error", retryable=False)
        await breaker.record_failure(error)

        assert breaker.state == CircuitState.CLOSED
        assert breaker._stats.failure_count == 0

    async def test_transition_open_to_half_open_after_recovery(self, breaker):
        """Test transition from OPEN to HALF_OPEN after recovery timeout."""
        for _ in range(3):
            await breaker.record_failure(Exception("error"))

        assert breaker.state == CircuitState.OPEN

        # Wait for recovery timeout
        await asyncio.sleep(1.1)

        assert await breaker.get_state() == CircuitState.HALF_OPEN
        assert breaker.is_available() is True

    async def test_half_open_to_closed_on_successful_probes(self, breaker):
        """Test HALF_OPEN -> CLOSED on successful probes."""
        for _ in range(3):
            await breaker.record_failure(Exception("error"))

        await asyncio.sleep(1.1)
        assert await breaker.get_state() == CircuitState.HALF_OPEN

        # Successful probes
        await breaker.record_success()
        assert breaker.state == CircuitState.HALF_OPEN  # 1 of 2 probes

        await breaker.record_success()
        assert breaker.state == CircuitState.CLOSED  # 2 of 2 probes, closed

    async def test_half_open_to_open_on_failure(self, breaker):
        """Test HALF_OPEN -> OPEN on any failure."""
        for _ in range(3):
            await breaker.record_failure(Exception("error"))

        await asyncio.sleep(1.1)
        assert await breaker.get_state() == CircuitState.HALF_OPEN

        # Failure in HALF_OPEN
        await breaker.record_failure(Exception("error"))
        assert breaker.state == CircuitState.OPEN

    async def test_get_stats(self, breaker):
        """Test get_stats returns correct structure."""
        stats = await breaker.get_stats()

        assert stats["name"] == "test-provider"
        assert stats["state"] == "closed"
        assert stats["failure_count"] == 0
        assert stats["failure_threshold"] == 3
        assert stats["recovery_seconds"] == 1.0
        assert stats["half_open_probes"] == 2
        assert stats["total_requests"] == 0
        assert stats["total_failures"] == 0
        assert stats["total_successes"] == 0

    async def test_reset(self, breaker):
        """Test manual reset."""
        for _ in range(3):
            await breaker.record_failure(Exception("error"))

        assert breaker.state == CircuitState.OPEN

        await breaker.reset()

        assert breaker.state == CircuitState.CLOSED
        assert breaker._stats.failure_count == 0
        assert breaker._stats.total_requests == 0


class TestCircuitBreakerRegistry:
    """Tests for CircuitBreakerRegistry class."""

    @pytest.fixture
    def registry(self):
        """Create a fresh registry."""
        return CircuitBreakerRegistry()

    async def test_get_breaker_creates_new(self, registry):
        """Test get_breaker creates new breaker."""
        breaker = await registry.get_breaker("provider1")

        assert isinstance(breaker, CircuitBreaker)
        assert breaker.name == "provider1"

    async def test_get_breaker_returns_existing(self, registry):
        """Test get_breaker returns existing breaker."""
        breaker1 = await registry.get_breaker("provider1")
        breaker2 = await registry.get_breaker("provider1")

        assert breaker1 is breaker2

    async def test_get_all_stats(self, registry):
        """Test get_all_stats returns all breakers."""
        await registry.get_breaker("provider1")
        await registry.get_breaker("provider2")

        stats = await registry.get_all_stats()

        assert "provider1" in stats
        assert "provider2" in stats
        assert stats["provider1"]["name"] == "provider1"
        assert stats["provider2"]["name"] == "provider2"

    async def test_reset_all(self, registry):
        """Test reset_all resets all breakers."""
        breaker = await registry.get_breaker("provider1")
        # Use the breaker's actual threshold
        threshold = breaker.failure_threshold
        for _ in range(threshold):
            await breaker.record_failure(Exception("error"))

        state_before = await breaker.get_state()
        assert state_before == CircuitState.OPEN, f"Expected OPEN, got {state_before}"

        await registry.reset_all()

        state_after = await breaker.get_state()
        assert state_after == CircuitState.CLOSED, f"Expected CLOSED, got {state_after}"


class TestCircuitStateTransitions:
    """Tests for specific state transition scenarios."""

    async def test_concurrent_access_thread_safety(self):
        """Test circuit breaker handles concurrent access."""
        breaker = CircuitBreaker(
            name="concurrent-test",
            failure_threshold=100,  # High threshold to avoid tripping
            recovery_seconds=1.0,
            half_open_probes=2,
        )

        async def record_many():
            for _ in range(50):
                await breaker.record_success()
                await asyncio.sleep(0)

        # Run multiple concurrent tasks
        await asyncio.gather(*[record_many() for _ in range(10)])

        # Should have recorded all successes without errors
        stats = await breaker.get_stats()
        assert stats["total_successes"] == 500
        assert stats["state"] == "closed"

    async def test_concurrent_failure_recording(self):
        """Test concurrent failure recording."""
        breaker = CircuitBreaker(
            name="concurrent-fail",
            failure_threshold=100,
            recovery_seconds=1.0,
            half_open_probes=2,
        )

        async def record_failures():
            for _ in range(20):
                await breaker.record_failure(Exception("error"))
                await asyncio.sleep(0)

        await asyncio.gather(*[record_failures() for _ in range(5)])

        stats = await breaker.get_stats()
        assert stats["total_failures"] == 100
        assert stats["failure_count"] == 100


class TestGlobalRegistry:
    """Tests for global circuit breaker registry."""

    async def test_global_registry_exists(self):
        """Test global registry is available."""
        assert circuit_breaker_registry is not None
        assert isinstance(circuit_breaker_registry, CircuitBreakerRegistry)

    async def test_global_registry_get_breaker(self):
        """Test global registry can get/create breakers."""
        breaker = await circuit_breaker_registry.get_breaker("global-test-provider")

        assert isinstance(breaker, CircuitBreaker)
        assert breaker.name == "global-test-provider"

        # Clean up
        await circuit_breaker_registry.reset_all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])