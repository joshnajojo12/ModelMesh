"""OpenRouter provider implementation for the OpenRouter AI API."""

import asyncio
import json
import logging
import time
from typing import AsyncGenerator, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta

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
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_DEFAULT_MODEL,
    OPENROUTER_TIMEOUT_SECONDS,
    OPENROUTER_CATALOG_CACHE_TTL_SECONDS,
)

logger = logging.getLogger(__name__)


# ========================================================================
# Internal data structures for model catalogue
# ========================================================================

@dataclass
class OpenRouterModel:
    """Represents a model from OpenRouter's catalogue."""
    id: str
    name: str
    context_length: int
    supported_parameters: list[str] = field(default_factory=list)
    pricing: dict = field(default_factory=dict)
    architecture: dict = field(default_factory=dict)
    modalities: dict = field(default_factory=dict)


class OpenRouterCatalogue:
    """Cached model catalogue for OpenRouter."""

    def __init__(self, client: httpx.AsyncClient, base_url: str, api_key: str, ttl_seconds: float):
        self._client = client
        self._base_url = base_url.rstrip('/')
        self._api_key = api_key
        self._ttl = timedelta(seconds=ttl_seconds)
        self._models: dict[str, OpenRouterModel] = {}
        self._last_fetch: Optional[datetime] = None
        self._lock = asyncio.Lock()

    async def get_models(self) -> dict[str, OpenRouterModel]:
        """Get models, fetching from API if cache is expired."""
        if self._is_cache_valid():
            return self._models

        async with self._lock:
            # Double-check after acquiring lock
            if self._is_cache_valid():
                return self._models
            await self._fetch_models()
            return self._models

    def _is_cache_valid(self) -> bool:
        if self._last_fetch is None:
            return False
        return datetime.now() - self._last_fetch < self._ttl

    async def _fetch_models(self) -> None:
        """Fetch models from OpenRouter API."""
        if not self._api_key:
            logger.warning("OpenRouter API key not configured, cannot fetch model catalogue")
            return

        try:
            response = await self._client.get(
                f"{self._base_url}/models",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=10.0,
            )

            if response.status_code != 200:
                logger.warning(f"Failed to fetch OpenRouter models: {response.status_code}")
                return

            data = response.json()
            models = {}

            for model_data in data.get("data", []):
                model_id = model_data.get("id", "")
                if not model_id:
                    continue

                # Only include models that support chat completions
                # Check if the model supports the chat/completions endpoint
                models[model_id] = OpenRouterModel(
                    id=model_id,
                    name=model_data.get("name", model_id),
                    context_length=model_data.get("context_length", 0),
                    supported_parameters=model_data.get("supported_parameters", []),
                    pricing=model_data.get("pricing", {}),
                    architecture=model_data.get("architecture", {}),
                    modalities=model_data.get("modalities", {}),
                )

            self._models = models
            self._last_fetch = datetime.now()
            logger.info(f"Fetched {len(models)} models from OpenRouter catalogue")

        except httpx.TimeoutException:
            logger.warning("Timeout fetching OpenRouter model catalogue")
        except httpx.RequestError as e:
            logger.error(f"Network error fetching OpenRouter models: {e}")
        except Exception as e:
            logger.error(f"Error parsing OpenRouter model catalogue: {e}")

    def get_model(self, model_id: str) -> Optional[OpenRouterModel]:
        """Get a specific model by ID (uses cached data)."""
        return self._models.get(model_id)

    def list_model_ids(self) -> list[str]:
        """List all cached model IDs with openrouter: prefix."""
        return [f"openrouter:{mid}" for mid in self._models.keys()]


# ========================================================================
# Provider Implementation
# ========================================================================

class OpenRouterProvider(Provider):
    """OpenRouter provider adapter."""

    name = "openrouter"

    # The primary model_id - we use a special prefix for OpenRouter models
    model_id = "openrouter:auto"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
        timeout: float = 30.0,
        catalog_cache_ttl: float = 3600.0,
        client: Optional[httpx.AsyncClient] = None,
    ):
        """
        Initialize OpenRouter provider.

        Args:
            api_key: OpenRouter API key. If not provided, uses OPENROUTER_API_KEY from config.
            base_url: OpenRouter API base URL. If not provided, uses OPENROUTER_BASE_URL from config.
            default_model: Default model to use. If not provided, uses OPENROUTER_DEFAULT_MODEL from config.
            timeout: Request timeout in seconds.
            catalog_cache_ttl: Model catalogue cache TTL in seconds.
            client: Optional externally managed httpx.AsyncClient.
        """
        self._api_key = api_key or OPENROUTER_API_KEY
        self._base_url = (base_url or OPENROUTER_BASE_URL).rstrip('/')
        self._default_model = default_model or OPENROUTER_DEFAULT_MODEL
        self._timeout = timeout
        self._catalog_cache_ttl = catalog_cache_ttl
        self._owns_client = client is None

        # Validate we have an API key for non-mock operation
        if not self._api_key:
            logger.warning("OpenRouter provider initialized without API key. Will fail on actual requests.")

        # Create HTTP client with connection pooling unless externally injected
        self._client = client if client is not None else httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )

        # Initialize model catalogue
        self._catalogue = OpenRouterCatalogue(
            client=self._client,
            base_url=self._base_url,
            api_key=self._api_key,
            ttl_seconds=self._catalog_cache_ttl,
        )

    @property
    def model_id(self) -> str:
        """Return the default model identifier."""
        return self._default_model

    def is_configured(self) -> bool:
        """Return True when an OpenRouter API key is configured."""
        return bool(self._api_key)

    def get_capabilities(self):
        from app.routing.models import ModelCapability

        configured = self.is_configured()
        caps = [
            ModelCapability(
                model_id=self._default_model,
                provider=self.name,
                context_window=128_000,
                supported_input_modalities=["text"],
                supported_output_modalities=["text"],
                supported_parameters=[
                    "temperature", "top_p", "max_tokens", "stop",
                    "presence_penalty", "frequency_penalty", "response_format", "seed",
                ],
                supports_streaming=True,
                task_suitability={"coding": 0.85, "reasoning": 0.85, "summarization": 0.8, "general_chat": 0.8},
                is_available=configured,
                source="configured",
            )
        ]
        for mid in self.list_supported_model_ids():
            upstream_id = mid[len("openrouter:"):] if mid.startswith("openrouter:") else mid
            or_model = self._catalogue.get_model(upstream_id)
            input_mods = (
                or_model.modalities.get("input", ["text"])
                if or_model and isinstance(or_model.modalities, dict)
                else ["text"]
            )
            output_mods = (
                or_model.modalities.get("output", ["text"])
                if or_model and isinstance(or_model.modalities, dict)
                else ["text"]
            )
            caps.append(
                ModelCapability(
                    model_id=mid,
                    provider=self.name,
                    context_window=or_model.context_length if (or_model and or_model.context_length) else 128_000,
                    supported_input_modalities=input_mods or ["text"],
                    supported_output_modalities=output_mods or ["text"],
                    supported_parameters=list(or_model.supported_parameters) if or_model else [],
                    supports_streaming=True,
                    task_suitability={"coding": 0.8, "reasoning": 0.8, "summarization": 0.8, "general_chat": 0.8},
                    is_available=configured,
                    source="catalogue",
                )
            )
        return caps

    async def health(self) -> bool:
        """Check provider health by verifying API key configuration and fetching catalogue."""
        if not self._api_key:
            return False
        try:
            models = await self._catalogue.get_models()
            return len(models) > 0
        except Exception:
            return False

    def _build_headers(self) -> dict[str, str]:
        """Build request headers with API key."""
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "HTTP-Referer": "https://modelmesh.local",  # Optional but recommended by OpenRouter
            "X-Title": "ModelMesh",  # Optional but recommended by OpenRouter
        }

    def _resolve_openrouter_model(self, model: str) -> str:
        """
        Resolve a ModelMesh model ID to an OpenRouter model ID.

        ModelMesh format: openrouter:<upstream-model-id>
        OpenRouter format: <upstream-model-id>
        """
        if model.startswith("openrouter:"):
            return model[len("openrouter:"):]
        return model  # Assume it's already an OpenRouter model ID

    def _convert_messages_to_openrouter(self, messages: list) -> list[dict]:
        """
        Convert OpenAI-style messages to OpenRouter format.
        OpenRouter uses the same format as OpenAI.
        """
        converted = []
        for msg in messages:
            converted.append({
                "role": msg.role,
                "content": msg.content,
            })
        return converted

    async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
        """Execute a non-streaming chat completion request."""
        if not self._api_key:
            raise ProviderError(
                message="OpenRouter API key not configured",
                status_code=503,
                retryable=False,
                error_type="api_error",
            )

        # Resolve model (use request model or default)
        model = request.model if request.model != "auto" else self._default_model
        openrouter_model = self._resolve_openrouter_model(model)

        # Convert messages
        messages = self._convert_messages_to_openrouter(request.messages)

        if not messages:
            raise ProviderError(
                message="No valid messages to send to OpenRouter",
                status_code=400,
                retryable=False,
                error_type="invalid_request_error",
            )

        # Build request body
        request_body = {
            "model": openrouter_model,
            "messages": messages,
        }

        # Add optional parameters
        if request.temperature is not None:
            request_body["temperature"] = request.temperature
        if request.top_p is not None:
            request_body["top_p"] = request.top_p
        if request.max_tokens is not None:
            request_body["max_tokens"] = request.max_tokens
        if request.stop is not None:
            request_body["stop"] = request.stop
        if request.presence_penalty is not None:
            request_body["presence_penalty"] = request.presence_penalty
        if request.frequency_penalty is not None:
            request_body["frequency_penalty"] = request.frequency_penalty
        if request.response_format is not None:
            request_body["response_format"] = request.response_format
        if request.seed is not None:
            request_body["seed"] = request.seed
        if request.stream_options is not None:
            request_body["stream_options"] = request.stream_options
        if request.stop is not None:
            request_body["stop"] = request.stop
        if request.presence_penalty is not None:
            request_body["presence_penalty"] = request.presence_penalty
        if request.frequency_penalty is not None:
            request_body["frequency_penalty"] = request.frequency_penalty
        if request.response_format is not None:
            request_body["response_format"] = request.response_format
        if request.seed is not None:
            request_body["seed"] = request.seed
        if request.stream_options is not None:
            request_body["stream_options"] = request.stream_options

        # Make API call
        url = f"{self._base_url}/chat/completions"
        headers = self._build_headers()

        try:
            response = await self._client.post(url, json=request_body, headers=headers)
        except httpx.TimeoutException:
            raise ProviderError(
                message="OpenRouter API request timed out",
                status_code=504,
                retryable=True,
                error_type="api_error",
            )
        except httpx.RequestError as e:
            logger.error(f"OpenRouter network error: {e}")
            raise ProviderError(
                message="Failed to connect to OpenRouter API",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

        return self._handle_openrouter_response(response, model)

    async def stream(self, request: ChatRequest) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Execute a streaming chat completion request."""
        if not self._api_key:
            raise ProviderError(
                message="OpenRouter API key not configured",
                status_code=503,
                retryable=False,
                error_type="api_error",
            )

        # Resolve model
        model = request.model if request.model != "auto" else self._default_model
        openrouter_model = self._resolve_openrouter_model(model)

        # Convert messages
        messages = self._convert_messages_to_openrouter(request.messages)

        if not messages:
            raise ProviderError(
                message="No valid messages to send to OpenRouter",
                status_code=400,
                retryable=False,
                error_type="invalid_request_error",
            )

        # Build request body
        request_body = {
            "model": openrouter_model,
            "messages": messages,
            "stream": True,
        }

        # Add optional parameters
        if request.temperature is not None:
            request_body["temperature"] = request.temperature
        if request.top_p is not None:
            request_body["top_p"] = request.top_p
        if request.max_tokens is not None:
            request_body["max_tokens"] = request.max_tokens
        if request.stop is not None:
            request_body["stop"] = request.stop
        if request.presence_penalty is not None:
            request_body["presence_penalty"] = request.presence_penalty
        if request.frequency_penalty is not None:
            request_body["frequency_penalty"] = request.frequency_penalty
        if request.response_format is not None:
            request_body["response_format"] = request.response_format
        if request.seed is not None:
            request_body["seed"] = request.seed
        if request.stream_options is not None:
            request_body["stream_options"] = request.stream_options
        if request.stop is not None:
            request_body["stop"] = request.stop
        if request.presence_penalty is not None:
            request_body["presence_penalty"] = request.presence_penalty
        if request.frequency_penalty is not None:
            request_body["frequency_penalty"] = request.frequency_penalty
        if request.response_format is not None:
            request_body["response_format"] = request.response_format
        if request.seed is not None:
            request_body["seed"] = request.seed
        if request.stream_options is not None:
            request_body["stream_options"] = request.stream_options

        # Make streaming API call
        url = f"{self._base_url}/chat/completions"
        headers = self._build_headers()

        chat_id = f"chatcmpl-{int(time.time() * 1000):x}"[:32]

        try:
            async with self._client.stream(
                "POST", url, json=request_body, headers=headers
            ) as response:
                # Check for HTTP errors first
                if response.status_code != 200:
                    error_body = await response.aread()
                    self._raise_for_status(response, error_body)

                # Process streaming response (SSE format)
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
                            logger.warning("Failed to parse OpenRouter stream chunk")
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
                message="OpenRouter API streaming request timed out",
                status_code=504,
                retryable=True,
                error_type="api_error",
            )
        except httpx.RequestError as e:
            logger.error(f"OpenRouter streaming network error: {e}")
            raise ProviderError(
                message="Failed to connect to OpenRouter API for streaming",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

    def _handle_openrouter_response(self, response: httpx.Response, model: str) -> ChatCompletionResponse:
        """Process non-streaming OpenRouter response."""
        if response.status_code != 200:
            self._raise_for_status(response, response.content)

        try:
            data = response.json()
        except json.JSONDecodeError:
            raise ProviderError(
                message="Invalid JSON response from OpenRouter API",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

        # Extract generated text - OpenRouter uses OpenAI-compatible format
        if not isinstance(data, dict):
            raise ProviderError(
                message="Malformed response from OpenRouter API",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

        choices = data.get("choices", [])
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                message="No choices returned from OpenRouter",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )

        choice = choices[0]
        if not isinstance(choice, dict):
            raise ProviderError(
                message="Malformed choice in OpenRouter response",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            raise ProviderError(
                message="Malformed message in OpenRouter response",
                status_code=502,
                retryable=True,
                error_type="api_error",
            )
        generated_text = message.get("content") or ""

        # Extract finish reason
        finish_reason = choice.get("finish_reason", "stop")
        finish_reason_map = {
            "stop": "stop",
            "length": "length",
            "tool_calls": "tool_calls",
            "content_filter": "content_filter",
        }
        mapped_finish = finish_reason_map.get(finish_reason, "stop")

        # Extract usage metadata
        usage_data = data.get("usage", {})
        prompt_tokens = usage_data.get("prompt_tokens", 0)
        completion_tokens = usage_data.get("completion_tokens", 0)
        total_tokens = usage_data.get("total_tokens", prompt_tokens + completion_tokens)

        # If usage not provided, estimate
        if prompt_tokens == 0 and completion_tokens == 0:
            logger.warning("OpenRouter did not return usage metadata, estimating tokens")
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
        """Convert an OpenRouter streaming chunk to OpenAI format."""
        # OpenRouter uses OpenAI-compatible streaming format
        choices = chunk_data.get("choices", [])
        content = ""
        finish_reason = None

        choices_out = []
        if choices:
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content", "") or ""

            raw_finish = choice.get("finish_reason")
            if raw_finish:
                finish_reason_map = {
                    "stop": "stop",
                    "length": "length",
                    "tool_calls": "tool_calls",
                    "content_filter": "content_filter",
                }
                finish_reason = finish_reason_map.get(raw_finish)
            choices_out.append(
                ChunkChoice(
                    index=0,
                    delta=DeltaMessage(
                        role="assistant" if is_first else None,
                        content=content if content else None,
                    ),
                    finish_reason=finish_reason,
                )
            )

        usage = None
        usage_data = chunk_data.get("usage")
        if isinstance(usage_data, dict) and (
            "prompt_tokens" in usage_data or "completion_tokens" in usage_data
        ):
            p_tok = int(usage_data.get("prompt_tokens", 0) or 0)
            c_tok = int(usage_data.get("completion_tokens", 0) or 0)
            t_tok = int(usage_data.get("total_tokens", p_tok + c_tok) or (p_tok + c_tok))
            if t_tok == p_tok + c_tok:
                usage = Usage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=t_tok)

        return ChatCompletionChunk(
            id=chat_id,
            model=model,
            choices=choices_out,
            usage=usage,
        )

    def _raise_for_status(self, response: httpx.Response, body: bytes) -> None:
        """Raise appropriate ProviderError based on HTTP status and response body."""
        status_code = response.status_code

        error_message = f"OpenRouter API error (status {status_code})"
        error_type = "api_error"
        retryable = status_code in (429, 500, 502, 503, 504)

        if status_code == 401:
            error_type = "authentication_error"
            retryable = False
            error_message = "OpenRouter authentication failed"
        elif status_code in (402, 403):
            retryable = False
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
                error_code = str(err.get("code") or "").lower()
                error_type_str = str(err.get("type") or "").lower()
                parsed_msg = err.get("message")
                if parsed_msg and error_code not in ("invalid_api_key", "unauthorized") and error_type_str != "authentication_error" and status_code != 401:
                    error_message = str(parsed_msg)

                if error_code in ("invalid_api_key", "unauthorized") or error_type_str == "authentication_error":
                    error_type = "authentication_error"
                    retryable = False
                    status_code = 401
                    error_message = "OpenRouter authentication failed"
                elif error_code in ("insufficient_credits", "payment_required"):
                    error_type = "api_error"
                    retryable = False
                    status_code = 402
                elif error_code == "rate_limit_exceeded" or error_type_str == "rate_limit_error":
                    error_type = "api_error"
                    retryable = True
                    status_code = 429
                elif error_code == "model_not_found" or error_type_str == "invalid_request_error":
                    error_type = "invalid_request_error"
                    retryable = False
                    status_code = 400
                elif error_code in ("service_unavailable", "timeout") or error_type_str == "api_error":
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

    # Catalogue methods for registry integration
    async def get_catalogue_models(self) -> dict:
        """Get the cached model catalogue."""
        return await self._catalogue.get_models()

    def list_supported_model_ids(self) -> list[str]:
        """List all supported model IDs with openrouter: prefix."""
        return self._catalogue.list_model_ids()