"""Pydantic v2 models for request/response schemas.

Reference: OpenAI Chat Completions API
https://platform.openai.com/docs/api-reference/chat/object
"""

from typing import Any, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator
import time
from typing import AsyncGenerator


class Message(BaseModel):
    """Chat message with role and string content."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatRequest(BaseModel):
    """Chat completion request."""

    model: str = Field(default="auto", min_length=1)
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stop: Optional[Union[str, list[str]]] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    response_format: Optional[dict[str, Any]] = None
    seed: Optional[int] = None
    stream_options: Optional[dict] = None

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0")
        return v

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v < 1:
            raise ValueError("max_tokens must be at least 1")
        return v

    @field_validator("top_p")
    @classmethod
    def validate_top_p(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError("top_p must be between 0.0 and 1.0")
        return v

    model_config = {
        "extra": "ignore"  # Allow additional fields from OpenAI SDK
    }


class ChatCompletionMessage(BaseModel):
    """Message in a chat completion response."""

    role: Literal["assistant"]
    content: str


class Choice(BaseModel):
    """Single completion choice."""

    index: int
    message: ChatCompletionMessage
    finish_reason: Literal["stop", "length", "tool_calls", "content_filter"] = "stop"


class Usage(BaseModel):
    """Token usage information."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @field_validator("total_tokens")
    @classmethod
    def validate_total(cls, v: int, info) -> int:
        # Validate that total = prompt + completion
        if "prompt_tokens" in info.data and "completion_tokens" in info.data:
            expected = info.data["prompt_tokens"] + info.data["completion_tokens"]
            if v != expected:
                raise ValueError("total_tokens must equal prompt_tokens + completion_tokens")
        return v


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: Usage


class ModelInfo(BaseModel):
    """Model information for /v1/models endpoint."""

    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "modelmesh"


class ModelList(BaseModel):
    """List of available models."""

    object: Literal["list"] = "list"
    data: list[ModelInfo]


class DeltaMessage(BaseModel):
    """Delta message for streaming chunks."""

    role: Optional[Literal["assistant"]] = None
    content: Optional[str] = None


class ChunkChoice(BaseModel):
    """Single choice in a streaming chunk."""

    index: int = 0
    delta: DeltaMessage
    finish_reason: Optional[Literal["stop", "length", "tool_calls", "content_filter", "error"]] = None


class ChatCompletionChunk(BaseModel):
    """OpenAI-compatible streaming chunk response."""

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChunkChoice]
    usage: Optional[Usage] = None