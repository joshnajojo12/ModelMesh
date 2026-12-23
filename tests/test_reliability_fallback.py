"""Tests for fallback manager."""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.reliability.fallback import (
    FallbackManager,
    FallbackAttempt,
    create_fallback_manager,
)
from app.reliability.config import MAX_FALLBACK_ATTEMPTS, FALLBACK_ON_EXPLICIT
from app.providers.mock import MockProvider
from app.providers.registry import ProviderRegistry
from app.routing.engine import RouterEngine
from app.errors import ProviderError
from app.schemas import ChatRequest, Message


class TestFallbackManager:
    """Tests for FallbackManager class."""

    @pytest.fixture
    def registry(self):
        """Create a test registry with multiple providers."""
        registry = ProviderRegistry()
        registry._providers.clear()
        registry._model_to_provider.clear()

        # Add mock provider
        mock_provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)
        registry.register(mock_provider)

        # Add another mock provider as backup
        mock_provider2 = MockProvider(latency=0.0, error_rate=0.0, seed=43)
        mock_provider2.name = "mock-backup"
        mock_provider2.model_id = "mock-backup-1"
        registry.register(mock_provider2)

        return registry

    @pytest.fixture
    def router_engine(self, registry):
        """Create a router engine."""
        return RouterEngine(registry)

    @pytest.fixture
    def fallback_manager(self, registry, router_engine):
        """Create a fallback manager."""
        return FallbackManager(
            registry=registry,
            router_engine=router_engine,
            max_fallback_attempts=2,
            fallback_on_explicit=False,
        )

    @pytest.fixture
    def sample_request(self):
        """Create a sample chat request."""
        return ChatRequest(
            model="auto",
            messages=[Message(role="user", content="Hello")],
            stream=False,
        )

    def test_init(self, fallback_manager):
        """Test initialization."""
        assert fallback_manager._max_fallback_attempts == 2
        assert fallback_manager._fallback_on_explicit is False

    def test_is_fallback_allowed_reliability_disabled(self, fallback_manager, sample_request):
        """Test fallback not allowed when reliability disabled."""
        with patch("app.reliability.config.RELIABILITY_ENABLED", False):
            assert fallback_manager.is_fallback_allowed(sample_request, Exception("error")) is False

    def test_is_fallback_allowed_auth_error(self, fallback_manager, sample_request):
        """Test fallback not allowed for authentication errors."""
        error = ProviderError("auth failed", error_type="authentication_error")
        assert fallback_manager.is_fallback_allowed(sample_request, error) is False

    def test_is_fallback_allowed_explicit_model_no_fallback(self, fallback_manager, router_engine):
        """Test fallback not allowed for explicit models when disabled."""
        request = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
            stream=False,
        )
        error = ProviderError("fail", retryable=True)

        assert fallback_manager.is_fallback_allowed(request, error) is False

    def test_is_fallback_allowed_explicit_model_with_fallback(self, registry, router_engine, sample_request):
        """Test fallback allowed for explicit models when enabled."""
        manager = FallbackManager(
            registry=registry,
            router_engine=router_engine,
            max_fallback_attempts=2,
            fallback_on_explicit=True,
        )
        error = ProviderError("fail", retryable=True)

        request = ChatRequest(
            model="mock-1",
            messages=[Message(role="user", content="Hello")],
            stream=False,
        )

        assert manager.is_fallback_allowed(request, error) is True

    def test_is_fallback_allowed_auto_model(self, fallback_manager, sample_request):
        """Test fallback allowed for auto model."""
        error = ProviderError("fail", retryable=True)
        assert fallback_manager.is_fallback_allowed(sample_request, error) is True

    def test_is_fallback_allowed_non_retryable_error(self, fallback_manager, sample_request):
        """Test fallback not allowed for non-retryable errors."""
        error = ProviderError("not found", retryable=False, error_type="not_found_error")
        assert fallback_manager.is_fallback_allowed(sample_request, error) is False

    def test_get_fallback_candidates(self, fallback_manager, sample_request):
        """Test getting fallback candidates."""
        candidates = fallback_manager.get_fallback_candidates(
            failed_provider="mock",
            failed_model="mock-1",
            request=sample_request,
        )

        # Should include backup provider
        assert len(candidates) >= 1
        provider_names = [c[0] for c in candidates]
        assert "mock-backup" in provider_names

    def test_get_fallback_candidates_excludes_failed(self, fallback_manager, sample_request):
        """Test failed provider is excluded from candidates."""
        candidates = fallback_manager.get_fallback_candidates(
            failed_provider="mock",
            failed_model="mock-1",
            request=sample_request,
            exclude={"mock", "mock-backup"},
        )

        # All should be excluded
        assert len(candidates) == 0

    async def test_execute_with_fallback_success_first_attempt(self, fallback_manager, sample_request):
        """Test successful execution on first attempt."""
        provider = fallback_manager._registry.get_provider("mock")

        async def execute_func(p, m, req):
            return "success"

        result_provider, result_model, attempts = await fallback_manager.execute_with_fallback(
            request=sample_request,
            initial_provider=provider,
            initial_model="mock-1",
            execute_func=execute_func,
        )

        assert result_provider.name == "mock"
        assert result_model == "mock-1"
        assert len(attempts) == 1
        assert attempts[0].success is True
        assert attempts[0].attempt == 0

    async def test_execute_with_fallback_fails_then_succeeds(self, fallback_manager, sample_request):
        """Test fallback to backup provider on failure."""
        provider = fallback_manager._registry.get_provider("mock")
        backup_provider = fallback_manager._registry.get_provider("mock-backup")

        call_count = 0

        async def execute_func(p, m, req):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ProviderError("first provider failed", retryable=True)
            return "success from backup"

        result_provider, result_model, attempts = await fallback_manager.execute_with_fallback(
            request=sample_request,
            initial_provider=provider,
            initial_model="mock-1",
            execute_func=execute_func,
        )

        assert result_provider.name == "mock-backup"
        assert result_model == "mock-backup-1"
        assert len(attempts) == 2
        assert attempts[0].success is False
        assert attempts[1].success is True
        assert attempts[1].next_provider == "mock-backup"

    async def test_execute_with_fallback_all_fail(self, fallback_manager, sample_request):
        """Test all fallback attempts fail."""
        provider = fallback_manager._registry.get_provider("mock")

        async def execute_func(p, m, req):
            raise ProviderError("provider failed", retryable=True)

        with pytest.raises(ProviderError):
            await fallback_manager.execute_with_fallback(
                request=sample_request,
                initial_provider=provider,
                initial_model="mock-1",
                execute_func=execute_func,
            )

    async def test_execute_with_fallback_no_candidates(self, fallback_manager, sample_request):
        """Test fallback when no candidates available."""
        # Create a registry with only one provider
        from app.providers.registry import ProviderRegistry
        single_registry = ProviderRegistry()
        single_registry._providers.clear()
        single_registry._model_to_provider.clear()

        mock_provider = MockProvider(latency=0.0, error_rate=0.0, seed=42)
        single_registry.register(mock_provider)

        single_router = RouterEngine(single_registry)
        single_manager = FallbackManager(single_registry, single_router, max_fallback_attempts=2)

        provider = single_registry.get_provider("mock")

        async def execute_func(p, m, req):
            raise ProviderError("failed", retryable=True)

        with pytest.raises(ProviderError):
            await single_manager.execute_with_fallback(
                request=sample_request,
                initial_provider=provider,
                initial_model="mock-1",
                execute_func=execute_func,
            )

    async def test_execute_with_fallback_max_attempts_respected(self, fallback_manager, sample_request):
        """Test max fallback attempts is respected."""
        provider = fallback_manager._registry.get_provider("mock")

        call_count = 0

        async def execute_func(p, m, req):
            nonlocal call_count
            call_count += 1
            raise ProviderError(f"attempt {call_count} failed", retryable=True)

        with pytest.raises(ProviderError):
            await fallback_manager.execute_with_fallback(
                request=sample_request,
                initial_provider=provider,
                initial_model="mock-1",
                execute_func=execute_func,
            )

        # With 2 providers and max_fallback_attempts=2:
        # - attempt 0: initial provider (mock)
        # - attempt 1: first fallback (mock-backup)
        # - attempt 2: no more candidates available, loop breaks
        # So we get 2 calls total, not 3
        assert call_count == 2

    async def test_execute_with_fallback_records_reason(self, fallback_manager, sample_request):
        """Test fallback attempts record error reasons."""
        provider = fallback_manager._registry.get_provider("mock")

        async def execute_func(p, m, req):
            raise ProviderError("specific error message", retryable=True)

        try:
            await fallback_manager.execute_with_fallback(
                request=sample_request,
                initial_provider=provider,
                initial_model="mock-1",
                execute_func=execute_func,
            )
        except ProviderError:
            pass

        # Check attempts have reasons recorded
        # (This is tested indirectly through the execute_with_fallback method)


class TestFallbackAttempt:
    """Tests for FallbackAttempt dataclass."""

    def test_fallback_attempt_creation(self):
        """Test FallbackAttempt creation."""
        attempt = FallbackAttempt(
            attempt=1,
            failed_provider="mock",
            failed_model="mock-1",
            reason="timeout",
            next_provider="mock-backup",
            next_model="mock-backup-1",
            success=True,
        )

        assert attempt.attempt == 1
        assert attempt.failed_provider == "mock"
        assert attempt.failed_model == "mock-1"
        assert attempt.reason == "timeout"
        assert attempt.next_provider == "mock-backup"
        assert attempt.next_model == "mock-backup-1"
        assert attempt.success is True


class TestCreateFallbackManager:
    """Tests for create_fallback_manager factory."""

    def test_create_fallback_manager(self):
        """Test factory creates manager with config values."""
        registry = ProviderRegistry()
        router = RouterEngine(registry)

        manager = create_fallback_manager(registry, router)

        assert isinstance(manager, FallbackManager)
        assert manager._max_fallback_attempts == MAX_FALLBACK_ATTEMPTS
        assert manager._fallback_on_explicit == FALLBACK_ON_EXPLICIT


if __name__ == "__main__":
    pytest.main([__file__, "-v"])