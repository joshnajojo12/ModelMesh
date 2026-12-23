"""Fallback management for automatic provider failover."""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

from app.providers.base import Provider
from app.providers.registry import ProviderRegistry
from app.routing.engine import RouterEngine
from app.reliability.config import (
    MAX_FALLBACK_ATTEMPTS,
    FALLBACK_ON_EXPLICIT,
    ALLOW_MOCK_FALLBACK,
)

logger = logging.getLogger(__name__)


@dataclass
class FallbackAttempt:
    """Information about a fallback attempt."""
    attempt: int
    failed_provider: str
    failed_model: str
    reason: str
    next_provider: Optional[str] = None
    next_model: Optional[str] = None
    success: bool = False


@dataclass
class FallbackResult:
    """Result of fallback chain execution."""
    provider: Provider
    model: str
    attempts: List[FallbackAttempt]
    final_error: Optional[Exception] = None


class FallbackManager:
    """
    Manages automatic provider fallback with the P6 routing engine.

    Features:
    - Produces ordered, deduplicated fallback candidates
    - Preserves (provider, model) identity
    - Prevents mock fallback for real providers unless explicitly enabled
    - Respects max fallback attempts and explicit model policy
    """

    def __init__(
        self,
        registry: "ProviderRegistry",
        router_engine: "RouterEngine",
        max_fallback_attempts: int = MAX_FALLBACK_ATTEMPTS,
        fallback_on_explicit: bool = FALLBACK_ON_EXPLICIT,
        allow_mock_fallback: bool = ALLOW_MOCK_FALLBACK,
    ):
        self._registry = registry
        self._router = router_engine
        self._max_fallback_attempts = max_fallback_attempts
        self._fallback_on_explicit = fallback_on_explicit
        self._allow_mock_fallback = allow_mock_fallback

    def is_fallback_allowed(self, request, error: Exception) -> bool:
        """Check if fallback is allowed for this request and error."""
        from app.reliability.config import RELIABILITY_ENABLED
        if not RELIABILITY_ENABLED:
            return False

        if self._max_fallback_attempts <= 0:
            return False

        if getattr(error, "error_type", None) == "authentication_error":
            logger.info("Fallback not allowed: authentication error")
            return False

        if request.model != "auto" and not self._fallback_on_explicit:
            logger.info("Fallback not allowed: explicit model and FALLBACK_ON_EXPLICIT is False")
            return False

        from app.reliability.retry import default_retry_policy
        if not default_retry_policy.is_retryable(error):
            logger.info("Fallback not allowed: non-retryable error")
            return False

        return True

    def get_fallback_candidates(
        self,
        failed_provider: str,
        failed_model: str,
        request,
        exclude: Optional[set[str]] = None,
    ) -> List[Tuple[str, str]]:
        """
        Get ordered, deduplicated fallback (provider_name, model_id) candidates.
        """
        excluded_providers = set(exclude) if exclude else set()
        excluded_providers.add(failed_provider)

        candidates: List[Tuple[str, str]] = []
        seen_targets: set[Tuple[str, str]] = set()
        seen_providers: set[str] = set()

        def _is_permitted_provider(provider_name: str) -> bool:
            if provider_name in excluded_providers or provider_name in seen_providers:
                return False
            # Never silently fall back from a real provider to MockProvider unless permitted
            if (
                provider_name == "mock"
                and failed_provider != "mock"
                and not self._allow_mock_fallback
            ):
                return False
            return True

        def _add_candidate(provider_name: str, model_id: str) -> None:
            target = (provider_name, model_id)
            if _is_permitted_provider(provider_name) and target not in seen_targets:
                seen_targets.add(target)
                seen_providers.add(provider_name)
                candidates.append(target)

        # Consult router for preferred alternative & scored fallback chain (non-mutated copy)
        auto_request = request.model_copy(update={"model": "auto"})
        try:
            provider, decision = self._router.resolve(auto_request)
            _add_candidate(provider.name, decision.selected_model)
            for fb_provider, fb_model in decision.fallback_candidates:
                _add_candidate(fb_provider, fb_model)
        except Exception as e:
            logger.warning(f"Error getting fallback from router: {e}")

        # Add remaining registered providers in configured priority order if known
        priorities = self._router._policy.provider_priorities
        ordered_names = sorted(
            self._registry._providers.keys(),
            key=lambda name: (priorities.get(name, 999), name),
        )
        for provider_name in ordered_names:
            if not _is_permitted_provider(provider_name):
                continue
            provider = self._registry._providers[provider_name]
            if not provider.is_configured():
                continue
            _add_candidate(provider_name, provider.model_id)

        return candidates

    async def execute_with_fallback(
        self,
        request,
        initial_provider: Provider,
        initial_model: str,
        execute_func,
        is_streaming: bool = False,
    ) -> Tuple[Provider, str, List[FallbackAttempt]]:
        """
        Execute a request with automatic fallback (starting with initial_provider).

        Note: Used directly by standalone fallback callers/tests. ReliabilityExecutor
        uses get_fallback_candidates() directly to avoid duplicating primary attempts.
        """
        attempts: List[FallbackAttempt] = []
        failed_provider = initial_provider.name
        failed_model = initial_model
        last_error: Optional[Exception] = None

        attempt = FallbackAttempt(
            attempt=0,
            failed_provider="",
            failed_model="",
            reason="initial attempt",
            next_provider=initial_provider.name,
            next_model=initial_model,
        )

        try:
            await execute_func(initial_provider, initial_model, request)
            attempt.success = True
            attempts.append(attempt)
            return initial_provider, initial_model, attempts
        except Exception as e:
            last_error = e
            attempt.success = False
            attempt.reason = str(e)
            attempts.append(attempt)

        if not self.is_fallback_allowed(request, last_error):
            raise last_error

        tried_providers = {initial_provider.name}
        candidates = self.get_fallback_candidates(
            failed_provider=failed_provider,
            failed_model=failed_model,
            request=request,
            exclude=tried_providers,
        )

        for attempt_num, (provider_name, model) in enumerate(
            candidates[: self._max_fallback_attempts], start=1
        ):
            next_provider = self._registry.get_provider(provider_name)
            attempt = FallbackAttempt(
                attempt=attempt_num,
                failed_provider=failed_provider,
                failed_model=failed_model,
                reason=str(last_error),
                next_provider=provider_name,
                next_model=model,
            )

            logger.info(f"Fallback attempt {attempt_num}: trying {provider_name}/{model}")

            try:
                await execute_func(next_provider, model, request)
                attempt.success = True
                attempts.append(attempt)
                logger.info(f"Fallback successful: {provider_name}/{model}")
                return next_provider, model, attempts
            except Exception as e:
                last_error = e
                attempt.success = False
                attempt.reason = str(e)
                attempts.append(attempt)
                logger.warning(f"Fallback failed: {provider_name}/{model}: {e}")
                failed_provider = provider_name
                failed_model = model

        logger.error(f"All fallback attempts exhausted. Last error: {last_error}")
        assert last_error is not None
        raise last_error


def create_fallback_manager(
    registry: "ProviderRegistry",
    router_engine: "RouterEngine",
) -> "FallbackManager":
    """Create a fallback manager with current configuration."""
    import app.reliability.config as cfg
    return FallbackManager(
        registry=registry,
        router_engine=router_engine,
        max_fallback_attempts=cfg.MAX_FALLBACK_ATTEMPTS,
        fallback_on_explicit=cfg.FALLBACK_ON_EXPLICIT,
        allow_mock_fallback=cfg.ALLOW_MOCK_FALLBACK,
    )
