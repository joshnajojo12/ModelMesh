"""ModelMesh FastAPI application."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI, Request, HTTPException, status, Depends
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.exceptions import RequestValidationError
from app.schemas import ChatRequest, ModelList, ModelInfo, ChatCompletionChunk
from app.errors import ProviderError, format_openai_error, ERROR_INVALID_REQUEST, ERROR_API, ERROR_NOT_FOUND
from app.providers.registry import registry
from app.auth import AuthMiddleware, verify_api_key
from app.config import DEV_API_KEY, REQUIRE_AUTH

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    logger.info("ModelMesh starting up")
    yield
    logger.info("ModelMesh shutting down")


app = FastAPI(
    title="ModelMesh",
    version="0.1.0",
    description="OpenAI-compatible multi-provider LLM gateway",
    lifespan=lifespan,
)

# Add authentication middleware
app.add_middleware(AuthMiddleware)


# Exception handlers
@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, exc: ProviderError):
    """Handle provider-level errors with OpenAI-style format."""
    logger.warning(f"Provider error: {exc.message} (type={exc.error_type}, status={exc.status_code})")
    return JSONResponse(
        status_code=exc.status_code,
        content=format_openai_error(
            message=exc.message,
            error_type=exc.error_type,
        ),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors."""
    # Get first error detail
    first_error = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(x) for x in first_error.get("loc", []))
    msg = first_error.get("msg", "Invalid request")
    detail = f"{field}: {msg}" if field else msg

    logger.warning(f"Validation error: {detail}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=format_openai_error(
            message=detail,
            error_type=ERROR_INVALID_REQUEST,
            param=field if field else None,
        ),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions with OpenAI-style format."""
    logger.warning(f"HTTP exception: {exc.detail} (status={exc.status_code})")
    return JSONResponse(
        status_code=exc.status_code,
        content=format_openai_error(
            message=str(exc.detail),
            error_type=ERROR_API,
        ),
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions - never leak internal details."""
    logger.exception("Unexpected error occurred")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=format_openai_error(
            message="Internal server error",
            error_type=ERROR_API,
        ),
    )


# Health endpoint
@app.get("/health")
async def health():
    """Health check endpoint."""
    provider_health = {}
    for name, provider in registry._providers.items():
        try:
            provider_health[name] = await provider.health()
        except Exception:
            provider_health[name] = False

    return {
        "status": "ok",
        "providers": provider_health,
    }


# Dev endpoint to show the API key for local testing
@app.get("/dev/api-key")
async def dev_api_key():
    """Return the development API key for local testing."""
    if DEV_API_KEY:
        return {"api_key": DEV_API_KEY, "prefix": "Bearer "}
    return {"message": "No dev API key configured. Set MODELMESH_API_KEYS or enable DEV_MODE."}


# Models endpoint
@app.get("/v1/models", response_model=ModelList)
async def list_models(api_key: str = Depends(verify_api_key)):
    """List available models."""
    models = registry.list_models()
    return ModelList(
        data=[
            ModelInfo(id=model_id, owned_by="modelmesh")
            for model_id in models
        ]
    )


async def _generate_sse_events(provider_stream) -> AsyncGenerator[str, None]:
    """Generate SSE-formatted events from provider stream."""
    async for chunk in provider_stream:
        # Convert chunk to SSE format
        yield f"data: {chunk.model_dump_json()}\n\n"
    # End of stream marker
    yield "data: [DONE]\n\n"


# Chat completions endpoint
@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest, api_key: str = Depends(verify_api_key)):
    """OpenAI-compatible chat completions endpoint."""
    # Resolve model to provider
    provider = registry.resolve_model(request.model)

    if request.stream:
        # Create the stream generator
        stream_gen = provider.stream(request)

        # Prime the generator to catch any immediate errors before sending HTTP headers
        try:
            first_chunk = await stream_gen.__anext__()
        except ProviderError as e:
            # Provider failed before streaming started - return error response
            logger.warning(f"Provider error before streaming: {e.message}")
            return JSONResponse(
                status_code=e.status_code,
                content=format_openai_error(
                    message=e.message,
                    error_type=e.error_type,
                ),
            )
        except StopAsyncIteration:
            # Empty stream - return empty completion
            first_chunk = None
        except Exception as e:
            logger.exception("Unexpected error before streaming")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal server error",
            )

        async def event_generator():
            try:
                if first_chunk is not None:
                    # Yield the first chunk we already fetched
                    yield f"data: {first_chunk.model_dump_json()}\n\n"
                # Then yield the rest
                async for event in _generate_sse_events(stream_gen):
                    yield event
            except Exception as e:
                logger.exception("Unexpected error during streaming")
                # Can't change status after headers sent, just end stream
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    # Non-streaming response
    response = await provider.chat(request)
    return response