"""Abstract provider interface."""

from abc import ABC, abstractmethod
from typing import AsyncGenerator, List
from app.schemas import ChatRequest, ChatCompletionResponse, ChatCompletionChunk
from app.routing.models import ModelCapability


class Provider(ABC):
    """Abstract base class for all LLM providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier (e.g., 'mock', 'gemini', 'openrouter')."""
        ...

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Model identifier this provider serves (e.g., 'mock-1')."""
        ...

    def is_configured(self) -> bool:
        """Return True when the provider has required credentials/configuration."""
        return True

    def get_capabilities(self) -> List[ModelCapability]:
        """Return normalized capability metadata for models served by this provider."""
        return [
            ModelCapability(
                model_id=self.model_id,
                provider=self.name,
                context_window=None,
                supported_input_modalities=["text"],
                supported_output_modalities=["text"],
                supported_parameters=["temperature", "top_p", "max_tokens"],
                supports_streaming=True,
                task_suitability={},
                is_available=self.is_configured(),
                source="configured",
            )
        ]

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
        """Execute a chat completion request."""
        ...

    @abstractmethod
    async def stream(self, request: ChatRequest) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Execute a streaming chat completion request."""
        ...

    @abstractmethod
    async def health(self) -> bool:
        """Check provider health."""
        ...
