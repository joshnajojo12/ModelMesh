"""ModelMesh - OpenAI-compatible multi-provider LLM gateway."""

from app.config import (
    DEFAULT_PROVIDER,
    MOCK_LATENCY_SECONDS,
    MOCK_ERROR_RATE,
)
from app.schemas import (
    Message,
    ChatRequest,
    ChatCompletionResponse,
    ChatCompletionMessage,
    Choice,
    Usage,
    ModelInfo,
    ModelList,
    DeltaMessage,
    ChunkChoice,
    ChatCompletionChunk,
)
from app.errors import (
    ProviderError,
    format_openai_error,
    ERROR_INVALID_REQUEST,
    ERROR_API,
    ERROR_NOT_FOUND,
)
from app.providers.base import Provider
from app.providers.mock import MockProvider
from app.providers.registry import registry, ProviderRegistry

__all__ = [
    # Config
    "DEFAULT_PROVIDER",
    "MOCK_LATENCY_SECONDS",
    "MOCK_ERROR_RATE",
    # Schemas
    "Message",
    "ChatRequest",
    "ChatCompletionResponse",
    "ChatCompletionMessage",
    "Choice",
    "Usage",
    "ModelInfo",
    "ModelList",
    "DeltaMessage",
    "ChunkChoice",
    "ChatCompletionChunk",
    # Errors
    "ProviderError",
    "format_openai_error",
    "ERROR_INVALID_REQUEST",
    "ERROR_API",
    "ERROR_NOT_FOUND",
    # Providers
    "Provider",
    "MockProvider",
    "ProviderRegistry",
    "registry",
]