"""Request correlation IDs and structured JSON logging without secret/prompt leakage."""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")

# Sensitive fields that must never be emitted in structured log payloads
_SENSITIVE_FIELDS = {
    "authorization",
    "api_key",
    "raw_key",
    "key_hash",
    "admin_api_key",
    "gemini_api_key",
    "openrouter_api_key",
    "prompt",
    "messages",
    "content",
}

_TELEMETRY_FIELDS = (
    "request_id",
    "method",
    "path",
    "status_code",
    "key_id",
    "key_prefix",
    "provider",
    "model",
    "routing_strategy",
    "latency_ms",
    "ttft_ms",
    "retry_count",
    "fallback_used",
    "outcome",
    "error_code",
    "usage_source",
    "cost_source",
)


def sanitize_request_id(incoming: Optional[str]) -> str:
    """Validate incoming X-Request-ID or generate a fresh unique request correlation ID."""
    if incoming:
        candidate = incoming.strip()
        if _SAFE_REQUEST_ID_RE.match(candidate):
            return candidate
    return f"req-{uuid.uuid4().hex[:16]}"


class JsonLogFormatter(logging.Formatter):
    """Structured JSON log formatter redacting sensitive keys and omitting prompt payloads."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for field_name in _TELEMETRY_FIELDS:
            if hasattr(record, field_name):
                val = getattr(record, field_name)
                if val is not None:
                    payload[field_name] = val

        extra_fields = getattr(record, "telemetry", None)
        if isinstance(extra_fields, dict):
            for k, v in extra_fields.items():
                if str(k).lower() in _SENSITIVE_FIELDS:
                    continue
                if v is not None:
                    payload[k] = v

        if record.exc_info:
            payload["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"

        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", log_format: str = "json") -> None:
    """Configure root logging level and JSON/text formatter."""
    root = logging.getLogger()
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric_level)

    formatter: logging.Formatter
    if log_format.lower() == "json":
        formatter = JsonLogFormatter()
    else:
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            # Leave pytest's internal LogCaptureHandler intact while updating stream handlers
            if isinstance(handler, logging.StreamHandler) and type(handler) is logging.StreamHandler:
                handler.setFormatter(formatter)
