"""Gemini provider implementation for Google's Generative AI API."""

import asyncio
import json
import logging
import time
from typing import AsyncGenerator, Optional
from dataclasses import dataclass

import httpx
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
from app.config import (
    GEMINI_API_KEY,
    GEMINI_DEFAULT_MODEL,
    GEMINI_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)


# ========================================================================
# Internal data structures for request/response translation
# ========================================================================

@dataclass
class GeminiPart:
    """Represents a part of a Gemini content message."""
    text: str


@dataclass
class GeminiContent:
    """Represents a content message in Gemini format."""
    role: str  # "user" or "model"
    parts: list[GeminiPart]


@dataclass
class GeminiGenerationConfig:
    """Generation configuration for Gemini API."""
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_output_tokens: Optional[int] = None
    stop_sequences: Optional[list[str]] = None


# ========================================================================
# Provider Implementation
# ========================================================================

class GeminiProvider(Provider):
    """Google Gemini provider adapter."""

    name = "gemini"

    # We support multiple model IDs mapping to the same provider
    # The primary model_id is used for default listing
    model_id = "gemini-1.5-flash"

    # Supported Gemini models (will be exposed via /v1/models)
    SUPPORTED_MODELS = [
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-2.0-flash-exp",
        "gemini-2.0-flash-thinking-exp",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None,
        timeout: float = 30.0,
        client: Optional[httpx.AsyncClient] = None,
    ):
        """
        Initialize Gemini provider.

        Args:
            api_key: Google Gemini API key. If not provided, uses GEMINI_API_KEY from config.
            default_model: Default model to use. If not provided, uses GEMINI_DEFAULT_MODEL from config.
            timeout: Request timeout in seconds.
            client: Optional externally managed httpx.AsyncClient.
        """
        self._api_key = api_key or GEMINI_API_KEY
        self._default_model = default_model or GEMINI_DEFAULT_MODEL
        self._timeout = timeout
        self._owns_client = client is None

        # Validate we have an API key for non-mock operation
        if not self._api_key:
            logger.warning("Gemini provider initialized without API key. Will fail on actual requests.")

        # Create HTTP client with connection pooling unless externally injected
        self._client = client if client is not None else httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )

    # Known Gemini model capability metadata
    MODEL_CAPABILITIES = {
        "gemini-1.5-flash": {
            "context_window": 1_000_000,
            "task_suitability": {"summarization": 0.9, "general_chat": 0.85, "coding": 0.75, "reasoning": 0.75},
        },
        "gemini-1.5-pro": {
            "context_window": 2_000_000,
            "task_suitability": {"reasoning": 0.9, "coding": 0.85, "summarization": 0.9, "general_chat": 0.85},
        },
        "gemini-2.0-flash-exp": {
            "context_window": 1_000_000,
            "task_suitability": {"general_chat": 0.9, "coding": 0.85, "summarization": 0.85, "reasoning": 0.8},
        },
        "gemini-2.0-flash-thinking-exp": {
            "context_window": 1_000_000,
            "task_suitability": {"reasoning": 0.95, "coding": 0.85, "summarization": 0.75, "general_chat": 0.8},
        },
    }

    @property
    def model_id(self) -> str:
        """Return the default model identifier."""
        return self._default_model

    def is_configured(self) -> bool:
        """Return True when a Gemini API key is configured."""
        return bool(self._api_key)

    def get_capabilities(self):
        from app.routing.models import ModelCapability

        configured = self.is_configured()
        caps = []
        for mid in self.SUPPORTED_MODELS:
            meta = self.MODEL_CAPABILITIES.get(mid, {})
            caps.append(
                ModelCapability(
                    model_id=mid,
                    provider=self.name,
                    context_window=meta.get("context_window", 1_000_000),
                    supported_input_modalities=["text"],
                    supported_output_modalities=["text"],
                    supported_parameters=["temperature", "top_p", "max_tokens", "stop"],
                    supports_streaming=True,
                    task_suitability=dict(meta.get("task_suitability", {})),
                    is_available=configured,
                    source="configured",
                )
            )
        return caps

    async def health(self) -> bool:
        """Check provider health by verifying API key configuration."""
        if not self._api_key:
            return False
        # Could also make a lightweight API call here, but for now just check config
        return True

    def _get_base_url(self, model: str, stream: bool = False) -> str:
        """Get the Gemini API endpoint URL for a model."""
        action = "streamGenerateContent" if stream else "generateContent"
        return f"https://generativelanguage.googleapis.com/v1beta/models/{model}:{action}"

    def _build_headers(self) -> dict[str, str]:
        """Build request headers with API key."""
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

    def _convert_messages_to_gemini(self, messages: list) -> tuple[Optional[str], list[GeminiContent]]:
        """
        Convert OpenAI-style messages to Gemini format.

        Returns:
            Tuple of (system_instruction, contents_list)
        """
        system_instruction = None
        contents = []

        for msg in messages:
            role = msg.role
            content = msg.content

            if role == "system":
                # Gemini uses system_instruction separately
                if system_instruction is None:
                    system_instruction = content
                else:
                    # Multiple system messages - concatenate
                    system_instruction += "\n\n" + content
            elif role == "user":
                contents.append(GeminiContent(role="user", parts=[GeminiPart(text=content)]))
            elif role == "assistant":
                contents.append(GeminiContent(role="model", parts=[GeminiPart(text=content)]))
            elif role == "tool":
                # Tool messages not supported in this phase
                logger.warning(f"Tool messages not yet supported, skipping: {content}")
            else:
                logger.warning(f"Unknown role '{role}', treating as user")
                contents.append(GeminiContent(role="user", parts=[GeminiPart(text=content)]))

        return system_instruction, contents

    def _build_generation_config(self, request: ChatRequest) -> GeminiGenerationConfig:
        """Build generation config from request parameters."""
        stop_seqs = None
        if request.stop is not None:
            stop_seqs = [request.stop] if isinstance(request.stop, str) else list(request.stop)
        return GeminiGenerationConfig(
            temperature=request.temperature,
            top_p=request.top_p,
            max_output_tokens=request.max_tokens,
            stop_sequences=stop_seqs,
        )

    def _convert_to_gemini_request(
        self,
        model: str,
        system_instruction: Optional[str],
        contents: list[GeminiContent],
        generation_config: GeminiGenerationConfig,
    ) -> dict:
        """Build the full Gemini API request body."""
        request_body = {
            "contents": [
                {"role": c.role, "parts": [{"text": p.text} for p in c.parts]}
                for c in contents
            ],
        }

        if system_instruction:
            request_body["system_instruction"] = {
                "parts": [{"text": system_instruction}]
            }

        # Add generation config if any parameters are set
        config_dict = {}
        if generation_config.temperature is not None:
            config_dict["temperature"] = generation_config.temperature
        if generation_config.top_p is not None:
            config_dict["topP"] = generation_config.top_p
        if generation_config.max_output_tokens is not None:
            config_dict["maxOutputTokens"] = generation_config.max_output_tokens
        if generation_config.stop_sequences:
            config_dict["stopSequences"] = generation_config.stop_sequences

        if config_dict:
            request_body["generationConfig"] = config_dict

        return request_body

    async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
        """Execute a non-streaming chat completion request."""
        if not self._api_key:
            raise ProviderError(
                message="Gemini API key not configured",
                status_code=503,
                retryable=False,
                error_type="api_error",
            )

        # Resolve model (use request model or default)
        model = request.model if request.model != "auto" else self._default_model

        # Convert messages
        system_instruction, contents = self._convert_messages_to_gemini(request.messages)

        if not contents:
            raise ProviderError(
                message="No valid messages to send to Gemini",
                status_code=400,
                retryable=False,
                error_type="invalid_request_error",
            )

        # Build generation config
        generation_config = self._build_generation_config(request)

        # Build request
        gemini_request = self._convert_to_gemini_request(
            model=model,
            system_instruction=system_instruction,
            contents=contents,
            generation_config=generation_config,
        )

        # Make API call
        url = self._get_base_url(model, stream=False)
        headers = self._build_headers()

        try:
            response = await self._client.post(url, json=gemini_request, headers=headers)
        except httpx.TimeoutException:
            raise ProviderError(
                message="Gemini API request timed out",
                status_code=504,
                retryable=True,
                error_type="api_error",
            )
        except httpx.RequestError as e:
            logger.error(f"Gemini network error: {e}")
            raise ProviderError(
                message="Failed to connect to Gemini API",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

        return self._handle_gemini_response(response, model)

    async def stream(self, request: ChatRequest) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Execute a streaming chat completion request."""
        if not self._api_key:
            raise ProviderError(
                message="Gemini API key not configured",
                status_code=503,
                retryable=False,
                error_type="api_error",
            )

        # Resolve model
        model = request.model if request.model != "auto" else self._default_model

        # Convert messages
        system_instruction, contents = self._convert_messages_to_gemini(request.messages)

        if not contents:
            raise ProviderError(
                message="No valid messages to send to Gemini",
                status_code=400,
                retryable=False,
                error_type="invalid_request_error",
            )

        # Build generation config
        generation_config = self._build_generation_config(request)

        # Build request
        gemini_request = self._convert_to_gemini_request(
            model=model,
            system_instruction=system_instruction,
            contents=contents,
            generation_config=generation_config,
        )

        # Make streaming API call
        url = self._get_base_url(model, stream=True)
        headers = self._build_headers()

        chat_id = f"chatcmpl-{int(time.time() * 1000):x}"[:32]

        try:
            async with self._client.stream(
                "POST", url, json=gemini_request, headers=headers
            ) as response:
                # Check for HTTP errors first
                if response.status_code != 200:
                    error_body = await response.aread()
                    self._raise_for_status(response, error_body)

                # Process streaming response
                first_chunk = True
                sent_finish = False
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue

                    # Parse SSE format
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break

                        try:
                            chunk_data = json.loads(data_str)
                            converted = self._convert_stream_chunk(chunk_data, model, chat_id, first_chunk)
                            if converted.choices and converted.choices[0].finish_reason is not None:
                                sent_finish = True
                            yield converted
                            first_chunk = False
                        except json.JSONDecodeError:
                            logger.warning("Failed to parse Gemini stream chunk")
                            continue

                # Final chunk with finish_reason if upstream didn't send one
                if not sent_finish:
                    yield ChatCompletionChunk(
                        id=chat_id,
                        model=model,
                        choices=[
                            ChunkChoice(
                                index=0,
                                delta=DeltaMessage(),
                                finish_reason="stop",
                            )
                        ],
                    )

        except httpx.TimeoutException:
            raise ProviderError(
                message="Gemini API streaming request timed out",
                status_code=504,
                retryable=True,
                error_type="api_error",
            )
        except httpx.RequestError as e:
            logger.error(f"Gemini streaming network error: {e}")
            raise ProviderError(
                message="Failed to connect to Gemini API for streaming",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

    def _handle_gemini_response(self, response: httpx.Response, model: str) -> ChatCompletionResponse:
        """Process non-streaming Gemini response."""
        if response.status_code != 200:
            self._raise_for_status(response, response.content)

        try:
            data = response.json()
        except json.JSONDecodeError:
            raise ProviderError(
                message="Invalid JSON response from Gemini API",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

        # Extract generated text
        if not isinstance(data, dict):
            raise ProviderError(
                message="Malformed response from Gemini API",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

        candidates = data.get("candidates", [])
        if not isinstance(candidates, list) or not candidates:
            raise ProviderError(
                message="No candidates returned from Gemini",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

        candidate = candidates[0]
        if not isinstance(candidate, dict):
            raise ProviderError(
                message="Malformed candidate in Gemini response",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )
        content_obj = candidate.get("content") or {}
        content_parts = content_obj.get("parts", []) if isinstance(content_obj, dict) else []
        generated_text = "".join(
            part.get("text", "") for part in content_parts if isinstance(part, dict)
        )

        # Extract finish reason
        finish_reason = candidate.get("finishReason", "STOP")
        finish_reason_map = {
            "STOP": "stop",
            "MAX_TOKENS": "length",
            "SAFETY": "content_filter",
            "RECITATION": "content_filter",
            "OTHER": "stop",
        }
        mapped_finish = finish_reason_map.get(finish_reason, "stop")

        # Extract usage metadata
        usage_metadata = data.get("usageMetadata", {})
        prompt_tokens = usage_metadata.get("promptTokenCount", 0)
        completion_tokens = usage_metadata.get("candidatesTokenCount", 0)
        total_tokens = usage_metadata.get("totalTokenCount", prompt_tokens + completion_tokens)

        # If usage not provided, estimate
        if prompt_tokens == 0 and completion_tokens == 0:
            logger.warning("Gemini did not return usage metadata, estimating tokens")
            # We can't easily estimate without the original messages, so use 1
            prompt_tokens = 1
            completion_tokens = len(generated_text.split())
            total_tokens = prompt_tokens + completion_tokens

        chat_id = f"chatcmpl-{int(time.time() * 1000):x}"[:32]

        return ChatCompletionResponse(
            id=chat_id,
            model=model,
            choices=[
                Choice(
                    index=0,
                    message=ChatCompletionMessage(
                        role="assistant",
                        content=generated_text,
                    ),
                    finish_reason=mapped_finish,
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        )

    def _convert_stream_chunk(
        self,
        chunk_data: dict,
        model: str,
        chat_id: str,
        is_first: bool
    ) -> ChatCompletionChunk:
        """Convert a Gemini streaming chunk to OpenAI format."""
        # Extract text from candidates
        candidates = chunk_data.get("candidates", [])
        content = ""
        finish_reason = None

        if candidates:
            candidate = candidates[0]
            content_parts = candidate.get("content", {}).get("parts", [])
            content = "".join(part.get("text", "") for part in content_parts)

            raw_finish = candidate.get("finishReason")
            if raw_finish:
                finish_reason_map = {
                    "STOP": "stop",
                    "MAX_TOKENS": "length",
                    "SAFETY": "content_filter",
                    "RECITATION": "content_filter",
                    "OTHER": "stop",
                }
                finish_reason = finish_reason_map.get(raw_finish)

        usage = None
        usage_metadata = chunk_data.get("usageMetadata")
        if isinstance(usage_metadata, dict) and (
            "promptTokenCount" in usage_metadata or "candidatesTokenCount" in usage_metadata
        ):
            p_tok = int(usage_metadata.get("promptTokenCount", 0) or 0)
            c_tok = int(usage_metadata.get("candidatesTokenCount", 0) or 0)
            t_tok = int(usage_metadata.get("totalTokenCount", p_tok + c_tok) or (p_tok + c_tok))
            if t_tok == p_tok + c_tok:
                usage = Usage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=t_tok)

        return ChatCompletionChunk(
            id=chat_id,
            model=model,
            choices=[
                ChunkChoice(
                    index=0,
                    delta=DeltaMessage(
                        role="assistant" if is_first else None,
                        content=content if content else None,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=usage,
        )

    def _raise_for_status(self, response: httpx.Response, body: bytes) -> None:
        """Raise appropriate ProviderError based on HTTP status and response body."""
        status_code = response.status_code

        error_message = f"Gemini API error (status {status_code})"
        error_type = "api_error"
        retryable = status_code in (429, 500, 502, 503, 504)

        if status_code == 401:
            error_type = "authentication_error"
            retryable = False
            error_message = "Gemini authentication failed"
        elif status_code == 403:
            retryable = False
            error_message = "Gemini permission denied"
        elif status_code == 400:
            error_type = "invalid_request_error"
            retryable = False
        elif status_code == 404:
            error_type = "not_found_error"
            retryable = False

        try:
            error_data = json.loads(body)
            if isinstance(error_data, dict) and isinstance(error_data.get("error"), dict):
                err = error_data["error"]
                grpc_status = str(err.get("status") or "").upper()
                parsed_msg = err.get("message")
                if parsed_msg and grpc_status != "UNAUTHENTICATED" and status_code != 401:
                    error_message = str(parsed_msg)

                if grpc_status == "UNAUTHENTICATED":
                    error_type = "authentication_error"
                    retryable = False
                    status_code = 401
                    error_message = "Gemini authentication failed"
                elif grpc_status == "PERMISSION_DENIED":
                    error_type = "api_error"
                    retryable = False
                    status_code = 403
                elif grpc_status == "RESOURCE_EXHAUSTED":
                    error_type = "api_error"
                    retryable = True
                    status_code = 429
                elif grpc_status == "INVALID_ARGUMENT":
                    error_type = "invalid_request_error"
                    retryable = False
                    status_code = 400
                elif grpc_status == "NOT_FOUND":
                    error_type = "not_found_error"
                    retryable = False
                    status_code = 404
                elif grpc_status in ("UNAVAILABLE", "DEADLINE_EXCEEDED"):
                    error_type = "api_error"
                    retryable = True
                    status_code = 503
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

        raise ProviderError(
            message=error_message,
            status_code=status_code,
            retryable=retryable,
            error_type=error_type,
        )

    async def close(self):
        """Close the HTTP client if owned by this provider."""
        if self._owns_client and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()