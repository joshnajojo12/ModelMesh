"""Mock provider implementation for testing and development."""

import asyncio
import random
import time
from typing import Optional, AsyncGenerator
from app.providers.base import Provider
from app.schemas import (
    ChatRequest,
    ChatCompletionResponse,
    Choice,
    ChatCompletionMessage,
    Usage,
    ChatCompletionChunk,
    DeltaMessage,
    ChunkChoice,
)
from app.errors import ProviderError


class MockProvider(Provider):
    """Mock provider that echoes the last user message."""

    name = "mock"
    model_id = "mock-1"

    def __init__(
        self,
        latency: float = 0.05,
        error_rate: float = 0.0,
        seed: Optional[int] = None,
    ):
        """
        Initialize mock provider.

        Args:
            latency: Simulated latency in seconds.
            error_rate: Probability of failure (0.0 to 1.0).
            seed: Random seed for deterministic behavior.
        """
        if latency < 0:
            raise ValueError("latency must be non-negative")
        if not 0.0 <= error_rate <= 1.0:
            raise ValueError("error_rate must be between 0.0 and 1.0")

        self._latency = latency
        self._error_rate = error_rate
        self._rng = random.Random(seed)

    def is_configured(self) -> bool:
        """Mock provider requires no external credentials."""
        return True

    def get_capabilities(self):
        from app.routing.models import ModelCapability

        return [
            ModelCapability(
                model_id=self.model_id,
                provider=self.name,
                context_window=4096,
                supported_input_modalities=["text"],
                supported_output_modalities=["text"],
                supported_parameters=["temperature", "top_p", "max_tokens", "stop", "seed"],
                supports_streaming=True,
                task_suitability={
                    "general_chat": 0.5,
                    "coding": 0.2,
                    "reasoning": 0.2,
                    "summarization": 0.3,
                },
                is_available=True,
                source="configured",
            )
        ]

    async def health(self) -> bool:
        """Mock provider is always healthy."""
        return True

    async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
        """Process a chat completion request."""
        # Simulate latency
        if self._latency > 0:
            await asyncio.sleep(self._latency)

        # Simulate random failure
        if self._error_rate > 0 and self._rng.random() < self._error_rate:
            raise ProviderError(
                message="mock provider failure",
                status_code=503,
                retryable=True,
                error_type="api_error",
            )

        # Build response
        return self._build_response(request)

    async def stream(self, request: ChatRequest) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Process a streaming chat completion request."""
        # Simulate latency
        if self._latency > 0:
            await asyncio.sleep(self._latency)

        # Simulate random failure
        if self._error_rate > 0 and self._rng.random() < self._error_rate:
            raise ProviderError(
                message="mock provider failure",
                status_code=503,
                retryable=True,
                error_type="api_error",
            )

        # Build the full response content
        user_content = self._extract_last_user_message(request.messages)
        if user_content is None:
            user_content = request.messages[-1].content if request.messages else "(empty)"
        response_content = f"Mock reply to: {user_content}"

        # Generate stable ID for the streaming session
        chat_id = f"chatcmpl-{self._rng.getrandbits(96):024x}"

        # Stream content in chunks (word by word for realistic streaming)
        words = response_content.split()
        accumulated = ""

        for i, word in enumerate(words):
            # Yield a chunk with this word
            chunk = ChatCompletionChunk(
                id=chat_id,
                model=self.model_id,
                choices=[
                    ChunkChoice(
                        index=0,
                        delta=DeltaMessage(
                            role="assistant" if i == 0 else None,
                            content=word + (" " if i < len(words) - 1 else ""),
                        ),
                        finish_reason=None,
                    )
                ],
            )
            yield chunk
            accumulated += word + (" " if i < len(words) - 1 else "")

            # Small delay between chunks for realism
            if self._latency > 0:
                await asyncio.sleep(self._latency / max(1, len(words)))

        # Final chunk with finish_reason
        final_chunk = ChatCompletionChunk(
            id=chat_id,
            model=self.model_id,
            choices=[
                ChunkChoice(
                    index=0,
                    delta=DeltaMessage(),
                    finish_reason="stop",
                )
            ],
        )
        yield final_chunk

    def _build_response(self, request: ChatRequest) -> ChatCompletionResponse:
        """Construct the chat completion response."""
        # Find the last user message
        user_content = self._extract_last_user_message(request.messages)

        # If no user message, use the last message or default
        if user_content is None:
            user_content = request.messages[-1].content if request.messages else "(empty)"

        response_content = f"Mock reply to: {user_content}"

        # Estimate tokens (approximation - real providers report actual usage)
        prompt_tokens = self._estimate_tokens(request.messages)
        completion_tokens = self._estimate_tokens([response_content])
        total_tokens = prompt_tokens + completion_tokens

        # Generate ID: chatcmpl- + 24 hex chars
        chat_id = f"chatcmpl-{self._rng.getrandbits(96):024x}"

        return ChatCompletionResponse(
            id=chat_id,
            model=self.model_id,
            choices=[
                Choice(
                    index=0,
                    message=ChatCompletionMessage(
                        role="assistant",
                        content=response_content,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        )

    def _extract_last_user_message(self, messages: list) -> Optional[str]:
        """Extract content from the last user message."""
        for msg in reversed(messages):
            if msg.role == "user":
                return msg.content
        return None

    def _estimate_tokens(self, messages: list) -> int:
        """
        Approximate token count by splitting on whitespace.
        Note: This is only an approximation. Real providers report actual usage.
        """
        total = 0
        for msg in messages:
            if hasattr(msg, 'content'):
                content = msg.content
            else:
                content = str(msg)
            total += len(content.split())
        return max(1, total)  # At least 1 token