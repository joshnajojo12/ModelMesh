"""Bounded, TTL-based, strictly tenant-isolated exact-response cache."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import app.config as config
from app.schemas import ChatCompletionResponse, ChatRequest


@dataclass(frozen=True)
class CacheHit:
    """Result returned on an exact cache hit."""

    response: ChatCompletionResponse
    selected_provider: str
    selected_model: str
    routing_strategy: str


@dataclass
class _CacheEntry:
    response_payload: Dict[str, Any]
    selected_provider: str
    selected_model: str
    requested_model: str
    routing_strategy: str
    key_id: Optional[str]
    expires_at: float


def build_caller_scope(auth_context, authorization_header: Optional[str] = None) -> str:
    """
    Build an isolated caller scope string so cached responses can never leak across API keys.
    """
    if auth_context is not None and getattr(auth_context, "key_record", None) is not None:
        return f"key:{auth_context.key_record.id}"
    if auth_context is not None and getattr(auth_context, "source", "") == "admin_playground":
        return "admin_playground"
    if auth_context is not None and getattr(auth_context, "source", "") == "env_compat":
        if authorization_header and authorization_header.startswith("Bearer "):
            token_digest = hashlib.sha256(authorization_header[7:].encode()).hexdigest()[:16]
            return f"compat:{token_digest}"
        return "compat:default"
    return "dev:unauthenticated"


def build_cache_key(caller_scope: str, request: ChatRequest) -> str:
    """
    Compute a deterministic SHA-256 canonical cache key over caller scope and request parameters.
    """
    canonical = {
        "caller_scope": caller_scope,
        "model": request.model,
        "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        "temperature": request.temperature,
        "top_p": request.top_p,
        "max_tokens": request.max_tokens,
        "stop": request.stop,
        "presence_penalty": request.presence_penalty,
        "frequency_penalty": request.frequency_penalty,
        "response_format": request.response_format,
        "seed": request.seed,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ExactResponseCache:
    """Thread-safe, bounded LRU + TTL exact-response cache for eligible non-streaming requests."""

    def __init__(self, clock: Optional[Callable[[], float]] = None):
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._bypasses = 0

    def set_clock(self, clock: Optional[Callable[[], float]]) -> None:
        with self._lock:
            self._clock = clock or time.monotonic

    @staticmethod
    def is_enabled() -> bool:
        return bool(getattr(config, "CACHE_ENABLED", True))

    @staticmethod
    def ttl_seconds() -> float:
        return float(getattr(config, "CACHE_TTL_SECONDS", 300.0))

    @staticmethod
    def max_entries() -> int:
        return int(getattr(config, "CACHE_MAX_ENTRIES", 512))

    @staticmethod
    def allow_non_zero_temp() -> bool:
        return bool(getattr(config, "CACHE_ALLOW_NON_ZERO_TEMP", False))

    def is_eligible(
        self,
        request: ChatRequest,
        headers: Optional[Mapping[str, str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Check cache eligibility rules for a request and its HTTP headers."""
        if not self.is_enabled():
            return False, "cache_disabled"
        if request.stream:
            return False, "streaming_request"
        if (
            request.temperature is not None
            and request.temperature > 0.0
            and not self.allow_non_zero_temp()
        ):
            return False, "non_zero_temperature"

        if headers:
            lower_headers = {k.lower(): v for k, v in headers.items()}
            cc = lower_headers.get("cache-control", "")
            cc_tokens = {tok.strip().lower() for tok in cc.split(",") if tok.strip()}
            if "no-store" in cc_tokens or "no-cache" in cc_tokens:
                return False, "cache_control_bypass"
            mm_cache = lower_headers.get("x-modelmesh-cache", "").strip().lower()
            if mm_cache == "bypass":
                return False, "header_bypass"

        return True, None

    def _purge_expired_locked(self, now: float) -> None:
        expired_keys = [k for k, entry in self._entries.items() if now >= entry.expires_at]
        for k in expired_keys:
            del self._entries[k]

    def get(self, cache_key: str) -> Optional[CacheHit]:
        """Look up cache_key; updates LRU position and hit counter on valid hit."""
        with self._lock:
            now = self._clock()
            entry = self._entries.get(cache_key)
            if entry is None:
                return None
            if now >= entry.expires_at:
                del self._entries[cache_key]
                return None
            self._entries.move_to_end(cache_key)
            self._hits += 1
            cloned_resp = ChatCompletionResponse(**entry.response_payload)
            return CacheHit(
                response=cloned_resp,
                selected_provider=entry.selected_provider,
                selected_model=entry.selected_model,
                routing_strategy=entry.routing_strategy,
            )

    def record_miss(self) -> None:
        with self._lock:
            self._misses += 1

    def record_bypass(self) -> None:
        with self._lock:
            self._bypasses += 1

    def put(
        self,
        cache_key: str,
        response: ChatCompletionResponse,
        selected_provider: str,
        selected_model: str,
        requested_model: str,
        routing_strategy: str,
        key_id: Optional[str] = None,
    ) -> None:
        """Store an eligible response respecting max_entries LRU eviction and TTL."""
        if not self.is_enabled():
            return
        max_items = max(1, self.max_entries())
        ttl = max(0.001, self.ttl_seconds())

        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            if cache_key in self._entries:
                del self._entries[cache_key]
            while len(self._entries) >= max_items:
                self._entries.popitem(last=False)

            self._entries[cache_key] = _CacheEntry(
                response_payload=response.model_dump(),
                selected_provider=selected_provider,
                selected_model=selected_model,
                requested_model=requested_model,
                routing_strategy=routing_strategy,
                key_id=key_id,
                expires_at=now + ttl,
            )

    def invalidate(
        self,
        key_id: Optional[str] = None,
        model: Optional[str] = None,
    ) -> int:
        """Invalidate all entries or entries matching key_id and/or model."""
        with self._lock:
            if key_id is None and model is None:
                count = len(self._entries)
                self._entries.clear()
                return count

            to_delete = []
            for k, entry in self._entries.items():
                match_key = key_id is None or entry.key_id == key_id
                match_model = model is None or entry.selected_model == model or entry.requested_model == model
                if match_key and match_model:
                    to_delete.append(k)
            for k in to_delete:
                del self._entries[k]
            return len(to_delete)

    def reset(self) -> None:
        """Clear all entries and reset hit/miss/bypass counters (for tests)."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._bypasses = 0

    def stats(self) -> Dict[str, Any]:
        """Return current cache telemetry statistics."""
        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            total_lookups = self._hits + self._misses
            hit_rate = round(self._hits / total_lookups, 4) if total_lookups > 0 else 0.0
            return {
                "enabled": self.is_enabled(),
                "entries": len(self._entries),
                "max_entries": self.max_entries(),
                "ttl_seconds": self.ttl_seconds(),
                "hits": self._hits,
                "misses": self._misses,
                "bypasses": self._bypasses,
                "hit_rate": hit_rate,
            }


exact_cache = ExactResponseCache()
