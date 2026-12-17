"""Provider registry for model resolution."""

from typing import Dict
from app.config import DEFAULT_PROVIDER, MOCK_LATENCY_SECONDS, MOCK_ERROR_RATE
from app.providers.base import Provider
from app.providers.mock import MockProvider
from app.errors import ProviderError


class ProviderRegistry:
    """Registry of available providers with model resolution."""

    def __init__(self):
        self._providers: Dict[str, Provider] = {}
        self._model_to_provider: Dict[str, str] = {}
        self._register_default_providers()

    def _register_default_providers(self) -> None:
        """Register the mock provider with its configuration."""
        mock_provider = MockProvider(
            latency=MOCK_LATENCY_SECONDS,
            error_rate=MOCK_ERROR_RATE,
        )
        self.register(mock_provider)

    def register(self, provider: Provider) -> None:
        """Register a provider and its model mappings."""
        self._providers[provider.name] = provider
        # Map both provider name and model_id to the provider
        self._model_to_provider[provider.name] = provider.name
        self._model_to_provider[provider.model_id] = provider.name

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
        """
        Resolve a model identifier to a provider.

        Rules:
        - "auto" resolves to DEFAULT_PROVIDER
        - "mock" resolves to the mock provider
        - "mock-1" resolves to the mock provider
        - Unknown models raise ProviderError with 404
        """
        if model == "auto":
            model = DEFAULT_PROVIDER

        provider_name = self._model_to_provider.get(model)
        if provider_name is None:
            raise ProviderError(
                message=f"Model '{model}' not found",
                status_code=404,
                error_type="not_found_error",
                retryable=False,
            )

        return self._providers[provider_name]

    def list_models(self) -> list[str]:
        """List all available model identifiers."""
        # Include "auto" as a special model
        models = ["auto"]
        for provider in self._providers.values():
            models.append(provider.model_id)
        return models

    def health_check(self) -> Dict[str, bool]:
        """Check health of all registered providers."""
        results = {}
        for name, provider in self._providers.items():
            try:
                results[name] = provider.health()
            except Exception:
                results[name] = False
        return results


# Global registry instance
registry = ProviderRegistry()