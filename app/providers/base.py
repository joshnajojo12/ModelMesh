"""Abstract provider interface."""

from abc import ABC, abstractmethod
from typing import AsyncGenerator
from app.schemas import ChatRequest, ChatCompletionResponse, ChatCompletionChunk
from app.errors import ProviderError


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