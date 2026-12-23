"""Provider registry for model resolution."""

from typing import Dict
from app.config import (
    MOCK_LATENCY_SECONDS,
    MOCK_ERROR_RATE,
    GEMINI_API_KEY,
    GEMINI_DEFAULT_MODEL,
    GEMINI_TIMEOUT_SECONDS,
    OPENROUTER_API_KEY,
    OPENROUTER_DEFAULT_MODEL,
    OPENROUTER_TIMEOUT_SECONDS,
    OPENROUTER_CATALOG_CACHE_TTL_SECONDS,
    OPENROUTER_BASE_URL,
)
from app.providers.base import Provider
from app.providers.mock import MockProvider
from app.providers.gemini import GeminiProvider
from app.providers.openrouter import OpenRouterProvider
from app.errors import ProviderError
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.routing.engine import RouterEngine


class ProviderRegistry:
    """Registry of available providers with model resolution."""

    def __init__(self):
        self._providers: Dict[str, Provider] = {}
        self._model_to_provider: Dict[str, str] = {}
        self._router_engine: 'RouterEngine' = None
        self._register_default_providers()

    def _register_default_providers(self) -> None:
        """Register configured providers without making startup network requests."""
        mock_provider = MockProvider(
            latency=MOCK_LATENCY_SECONDS,
            error_rate=MOCK_ERROR_RATE,
        )
        self.register(mock_provider)

        if GEMINI_API_KEY:
            gemini_provider = GeminiProvider(
                api_key=GEMINI_API_KEY,
                default_model=GEMINI_DEFAULT_MODEL,
                timeout=GEMINI_TIMEOUT_SECONDS,
            )
            self.register(gemini_provider)

        if OPENROUTER_API_KEY:
            openrouter_provider = OpenRouterProvider(
                api_key=OPENROUTER_API_KEY,
                base_url=OPENROUTER_BASE_URL,
                default_model=OPENROUTER_DEFAULT_MODEL,
                timeout=OPENROUTER_TIMEOUT_SECONDS,
                catalog_cache_ttl=OPENROUTER_CATALOG_CACHE_TTL_SECONDS,
            )
            self.register(openrouter_provider)

        from app.routing.engine import RouterEngine
        self._router_engine = RouterEngine(self)

    def register(self, provider: Provider) -> None:
        """Register a provider and its model mappings."""
        self._providers[provider.name] = provider
        self._model_to_provider[provider.name] = provider.name
        self._model_to_provider[provider.model_id] = provider.name

        # Register static SUPPORTED_MODELS (e.g., Gemini models)
        if hasattr(provider, "SUPPORTED_MODELS"):
            for mid in provider.SUPPORTED_MODELS:
                if mid not in self._model_to_provider:
                    self._model_to_provider[mid] = provider.name

        # Register cached catalogue models (e.g., OpenRouter models)
        if hasattr(provider, "list_supported_model_ids"):
            for mid in provider.list_supported_model_ids():
                if mid not in self._model_to_provider:
                    self._model_to_provider[mid] = provider.name

        if self._router_engine is not None:
            self._router_engine._build_capabilities()

    def get_provider(self, name: str) -> Provider:
        """Get a provider by name."""
        if name not in self._providers:
            raise ProviderError(
                message=f"Provider '{name}' not found",
                status_code=404,
                error_type="not_found_error",
                retryable=False,
            )
        return self._providers[name]

    def resolve_model(self, model: str) -> Provider:
        """Resolve a model identifier to a provider."""
        from app.schemas import ChatRequest, Message
        dummy_request = ChatRequest(model=model, messages=[Message(role="user", content="")])
        provider, _decision = self._router_engine.resolve(dummy_request)
        return provider

    def list_models(self) -> list[str]:
        """List all available model identifiers without duplicates."""
        models = ["auto"]
        seen = {"auto"}

        def _add(mid: str) -> None:
            if mid not in seen:
                seen.add(mid)
                models.append(mid)

        for provider in self._providers.values():
            _add(provider.model_id)
            if hasattr(provider, "SUPPORTED_MODELS"):
                for mid in provider.SUPPORTED_MODELS:
                    _add(mid)
            if hasattr(provider, "list_supported_model_ids"):
                for mid in provider.list_supported_model_ids():
                    _add(mid)
        return models

    async def health_check(self) -> Dict[str, bool]:
        """Check health of all registered providers."""
        results = {}
        for name, provider in self._providers.items():
            try:
                results[name] = await provider.health()
            except Exception:
                results[name] = False
        return results

    async def close(self) -> None:
        """Close any application-owned provider resources."""
        for provider in self._providers.values():
            if hasattr(provider, "close"):
                try:
                    await provider.close()
                except Exception:
                    pass


# Global registry instance
registry = ProviderRegistry()
