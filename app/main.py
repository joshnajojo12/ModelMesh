"""ModelMesh FastAPI application."""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from app.schemas import ChatRequest, ModelList, ModelInfo
from app.errors import ProviderError, format_openai_error, ERROR_INVALID_REQUEST, ERROR_API, ERROR_NOT_FOUND
from app.providers.registry import registry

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


# Models endpoint
@app.get("/v1/models", response_model=ModelList)
async def list_models():
    """List available models."""
    models = registry.list_models()
    return ModelList(
        data=[
            ModelInfo(id=model_id, owned_by="modelmesh")
            for model_id in models
        ]
    )


# Chat completions endpoint
@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    """OpenAI-compatible chat completions endpoint."""
    # Streaming not yet implemented
    if request.stream:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Streaming is not yet implemented",
        )

    # Resolve model to provider
    provider = registry.resolve_model(request.model)

    # Execute chat completion
    response = await provider.chat(request)
    return response