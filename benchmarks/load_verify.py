r"""Offline concurrency, quota atomicity, streaming cleanup, and memory verification runner.

Usage:
    .\.venv\Scripts\python.exe -m benchmarks.load_verify
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import tempfile
import time
import tracemalloc
from typing import Any, Dict, List

import httpx

import app.auth as auth_module
import app.config as config
import app.reliability.config as reliability_cfg
import app.storage.sqlite as sqlite_storage
from app.cache.exact import exact_cache
from app.errors import ProviderError
from app.main import _concurrency_guard, app
from app.providers.base import Provider
from app.providers.registry import registry as global_registry
from app.reliability.circuit_breaker import circuit_breaker_registry
from app.routing.models import ModelCapability
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionResponse,
    ChatRequest,
    Choice,
    ChunkChoice,
    DeltaMessage,
    Usage,
)
from app.storage.sqlite import SQLiteAPIKeyStore
from app.telemetry.metrics import metrics_registry


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(sorted_vals[lo], 3)
    return round(sorted_vals[lo] * (1 - (idx - lo)) + sorted_vals[hi] * (idx - lo), 3)


class _CountingMockProvider(Provider):
    """Offline fake provider recording invocation counts, active cancellations, and failure injection."""

    name = "mock"
    model_id = "mock-1"

    def __init__(self, latency_s: float = 0.002, fail_until: int = 0) -> None:
        self.latency_s = latency_s
        self.fail_until = fail_until
        self.chat_calls = 0
        self.stream_calls = 0
        self.stream_closed = 0

    def is_configured(self) -> bool:
        return True

    def get_capabilities(self) -> List[ModelCapability]:
        return [
            ModelCapability(
                model_id=self.model_id,
                provider=self.name,
                context_window=8192,
                supports_streaming=True,
                supported_parameters=["temperature", "top_p", "max_tokens"],
                task_suitability={"general_chat": 1.0, "coding": 0.9},
                is_available=True,
                source="configured",
            )
        ]

    async def chat(self, request: ChatRequest) -> ChatCompletionResponse:
        self.chat_calls += 1
        if self.latency_s > 0:
            await asyncio.sleep(self.latency_s)
        if self.chat_calls <= self.fail_until:
            raise ProviderError("Simulated transient failure", status_code=503, retryable=True)
        return ChatCompletionResponse(
            id=f"chatcmpl-load-{self.chat_calls}",
            created=int(time.time()),
            model=request.model,
            choices=[
                Choice(
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content="ok"),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    async def stream(self, request: ChatRequest):
        self.stream_calls += 1
        try:
            for idx, piece in enumerate(("hello ", "stream ", "done")):
                if self.latency_s > 0:
                    await asyncio.sleep(self.latency_s)
                yield ChatCompletionChunk(
                    id=f"chatcmpl-sload-{self.stream_calls}",
                    created=int(time.time()),
                    model=request.model,
                    choices=[
                        ChunkChoice(
                            index=0,
                            delta=DeltaMessage(
                                role="assistant" if idx == 0 else None,
                                content=piece,
                            ),
                            finish_reason="stop" if idx == 2 else None,
                        )
                    ],
                    usage=Usage(prompt_tokens=8, completion_tokens=3, total_tokens=11) if idx == 2 else None,
                )
        finally:
            self.stream_closed += 1

    async def health(self) -> bool:
        return True


async def run_load_verification() -> Dict[str, Any]:
    """Run deterministic offline load, concurrency, quota atomicity, cache, and memory checks."""
    orig_providers = dict(global_registry._providers)
    orig_model_map = dict(global_registry._model_to_provider)
    orig_store = sqlite_storage.api_key_store
    orig_req_auth = auth_module.REQUIRE_AUTH
    orig_cache_enabled = config.CACHE_ENABLED
    orig_cache_ttl = config.CACHE_TTL_SECONDS
    orig_max_conc = config.MAX_CONCURRENT_REQUESTS
    orig_retry_delay = reliability_cfg.INITIAL_RETRY_DELAY_SECONDS

    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = os.path.join(tmp_dir, "load_verify.db")
        store = SQLiteAPIKeyStore(db_path=db_path)
        store.initialize()
        sqlite_storage.api_key_store = store
        auth_module.REQUIRE_AUTH = True
        config.CACHE_ENABLED = True
        config.CACHE_TTL_SECONDS = 60.0
        config.MAX_CONCURRENT_REQUESTS = 100
        reliability_cfg.INITIAL_RETRY_DELAY_SECONDS = 0.001

        exact_cache.reset()
        exact_cache.set_clock(None)
        metrics_registry.reset()
        await circuit_breaker_registry.reset_all()

        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://loadtest") as client:
                # 1. Concurrent RPM Quota Atomicity
                rpm_provider = _CountingMockProvider(latency_s=0.002)
                global_registry._providers = {"mock": rpm_provider}
                global_registry._model_to_provider = {"mock": "mock", "mock-1": "mock"}
                global_registry._router_engine._build_capabilities()

                _k_rpm, raw_rpm = store.create_key(
                    name="rpm-load",
                    requests_per_minute=15,
                    tokens_per_minute=500000,
                    daily_token_limit=5000000,
                    monthly_token_limit=50000000,
                )
                rpm_hdrs = {"Authorization": f"Bearer {raw_rpm}"}

                async def fire_rpm(i: int):
                    t0 = time.monotonic()
                    r = await client.post(
                        "/v1/chat/completions",
                        headers=rpm_hdrs,
                        json={
                            "model": "mock-1",
                            "messages": [{"role": "user", "content": f"rpm-{i}"}],
                            "temperature": 0.7,
                        },
                    )
                    return r.status_code, (time.monotonic() - t0) * 1000

                rpm_results = await asyncio.gather(*[fire_rpm(i) for i in range(30)])
                rpm_200 = sum(1 for sc, _ in rpm_results if sc == 200)
                rpm_429 = sum(1 for sc, _ in rpm_results if sc == 429)
                rpm_lats = sorted(lat for sc, lat in rpm_results if sc == 200)
                assert rpm_200 == 15, f"Expected 15 admitted under RPM=15, got {rpm_200}"
                assert rpm_429 == 15, f"Expected 15 rejected with 429, got {rpm_429}"
                assert rpm_provider.chat_calls == 15, f"Expected 15 provider calls, got {rpm_provider.chat_calls}"

                # 2. Mixed JSON + Streaming + Mid-Stream Disconnect Cleanup
                mix_provider = _CountingMockProvider(latency_s=0.002)
                global_registry._providers = {"mock": mix_provider}
                global_registry._model_to_provider = {"mock": "mock", "mock-1": "mock"}
                global_registry._router_engine._build_capabilities()

                _k_mix, raw_mix = store.create_key(
                    name="mix-load",
                    requests_per_minute=500,
                    tokens_per_minute=500000,
                    daily_token_limit=5000000,
                    monthly_token_limit=50000000,
                )
                mix_hdrs = {"Authorization": f"Bearer {raw_mix}"}

                async def run_json(i: int):
                    t0 = time.monotonic()
                    r = await client.post(
                        "/v1/chat/completions",
                        headers=mix_hdrs,
                        json={
                            "model": "mock-1",
                            "messages": [{"role": "user", "content": f"json-{i}"}],
                            "temperature": 0.5,
                        },
                    )
                    return r.status_code, (time.monotonic() - t0) * 1000

                async def run_stream(i: int, early_abort: bool = False):
                    t0 = time.monotonic()
                    ttft = None
                    async with client.stream(
                        "POST",
                        "/v1/chat/completions",
                        headers=mix_hdrs,
                        json={
                            "model": "mock-1",
                            "messages": [{"role": "user", "content": f"stream-{i}"}],
                            "stream": True,
                        },
                    ) as resp:
                        assert resp.status_code == 200
                        async for line in resp.aiter_lines():
                            if line.startswith("data: ") and line != "data: [DONE]":
                                if ttft is None:
                                    ttft = (time.monotonic() - t0) * 1000
                                if early_abort:
                                    break
                    return resp.status_code, (time.monotonic() - t0) * 1000, ttft

                mix_tasks = (
                    [run_json(i) for i in range(15)]
                    + [run_stream(i, early_abort=False) for i in range(10)]
                    + [run_stream(i, early_abort=True) for i in range(5)]
                )
                mix_out = await asyncio.gather(*mix_tasks)
                assert mix_provider.stream_closed == 15, (
                    f"Expected all 15 streams closed cleanly, got {mix_provider.stream_closed}"
                )
                assert _concurrency_guard.in_flight() == 0, "Concurrency guard leaked a slot!"

                json_lats = sorted(res[1] for res in mix_out[:15])
                stream_ttfts = [res[2] for res in mix_out[15:25] if res[2] is not None]

                # 3. Concurrent Cache Hit Throughput
                cache_provider = _CountingMockProvider(latency_s=0.002)
                global_registry._providers = {"mock": cache_provider}
                global_registry._model_to_provider = {"mock": "mock", "mock-1": "mock"}
                global_registry._router_engine._build_capabilities()

                cache_req = {
                    "model": "mock-1",
                    "messages": [{"role": "user", "content": "cached prompt"}],
                    "temperature": 0.0,
                }
                warm = await client.post("/v1/chat/completions", headers=mix_hdrs, json=cache_req)
                assert warm.status_code == 200
                assert warm.headers.get("X-ModelMesh-Cache") == "MISS"

                async def hit_cache():
                    t0 = time.monotonic()
                    r = await client.post("/v1/chat/completions", headers=mix_hdrs, json=cache_req)
                    return r.status_code, r.headers.get("X-ModelMesh-Cache"), (time.monotonic() - t0) * 1000

                hit_results = await asyncio.gather(*[hit_cache() for _ in range(25)])
                assert all(sc == 200 and ch == "HIT" for sc, ch, _ in hit_results)
                assert cache_provider.chat_calls == 1, "Cache hits must not invoke provider"
                cache_lats = sorted(lat for _, _, lat in hit_results)

                # 4. Retry / Circuit Breaker Storm Check (zero duplicate provider attempts)
                await circuit_breaker_registry.reset_all()
                storm_provider = _CountingMockProvider(latency_s=0.0, fail_until=999)
                global_registry._providers = {"mock": storm_provider}
                global_registry._model_to_provider = {"mock": "mock", "mock-1": "mock"}
                global_registry._router_engine._build_capabilities()

                storm_statuses = []
                for i in range(6):
                    sr = await client.post(
                        "/v1/chat/completions",
                        headers=mix_hdrs,
                        json={
                            "model": "mock-1",
                            "messages": [{"role": "user", "content": f"storm-{i}"}],
                            "temperature": 0.5,
                        },
                    )
                    storm_statuses.append(sr.status_code)

                # Default threshold=5 breakers * MAX_RETRY_ATTEMPTS=3 => 5*3 = 15 calls, 6th request short-circuits!
                expected_calls = reliability_cfg.CIRCUIT_BREAKER_FAILURE_THRESHOLD * reliability_cfg.MAX_RETRY_ATTEMPTS
                assert storm_provider.chat_calls == expected_calls, (
                    f"Expected {expected_calls} attempts before circuit OPEN short-circuit, got {storm_provider.chat_calls}"
                )
                assert storm_statuses[-1] == 503

                current_mem, peak_mem = tracemalloc.get_traced_memory()
                snap_after = tracemalloc.take_snapshot()
                top_diff = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno")[:20])
                tracemalloc.stop()

                return {
                    "quota_atomicity": {
                        "total_requests": 30,
                        "rpm_limit": 15,
                        "admitted_200": rpm_200,
                        "rejected_429": rpm_429,
                        "provider_calls": rpm_provider.chat_calls,
                        "p50_ms": _percentile(rpm_lats, 50),
                        "p95_ms": _percentile(rpm_lats, 95),
                    },
                    "mixed_streaming_and_cleanup": {
                        "json_requests": 15,
                        "completed_streams": 10,
                        "cancelled_streams": 5,
                        "streams_closed": mix_provider.stream_closed,
                        "leaked_concurrency_slots": _concurrency_guard.in_flight(),
                        "json_p50_ms": _percentile(json_lats, 50),
                        "json_p95_ms": _percentile(json_lats, 95),
                        "avg_stream_ttft_ms": round(sum(stream_ttfts) / len(stream_ttfts), 3) if stream_ttfts else 0.0,
                    },
                    "cache_throughput": {
                        "hits": len(hit_results),
                        "provider_calls": cache_provider.chat_calls,
                        "p50_ms": _percentile(cache_lats, 50),
                        "p95_ms": _percentile(cache_lats, 95),
                    },
                    "circuit_breaker_storm": {
                        "requests_sent": len(storm_statuses),
                        "provider_calls": storm_provider.chat_calls,
                        "expected_calls_before_open": expected_calls,
                        "final_short_circuit_status": storm_statuses[-1],
                    },
                    "memory": {
                        "tracemalloc_current_kib": round(current_mem / 1024, 2),
                        "tracemalloc_peak_kib": round(peak_mem / 1024, 2),
                        "top_20_diff_kib": round(top_diff / 1024, 2),
                    },
                }
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            global_registry._providers = orig_providers
            global_registry._model_to_provider = orig_model_map
            global_registry._router_engine._build_capabilities()
            sqlite_storage.api_key_store = orig_store
            auth_module.REQUIRE_AUTH = orig_req_auth
            config.CACHE_ENABLED = orig_cache_enabled
            config.CACHE_TTL_SECONDS = orig_cache_ttl
            config.MAX_CONCURRENT_REQUESTS = orig_max_conc
            reliability_cfg.INITIAL_RETRY_DELAY_SECONDS = orig_retry_delay
            exact_cache.reset()
            exact_cache.set_clock(None)
            metrics_registry.reset()
            await circuit_breaker_registry.reset_all()


def main() -> int:
    report = asyncio.run(run_load_verification())
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
