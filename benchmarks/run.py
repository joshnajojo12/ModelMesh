r"""CLI benchmark runner for deterministic offline (and optional opt-in live) workloads.

Usage:
    .\.venv\Scripts\python.exe -m benchmarks.run
    .\.venv\Scripts\python.exe -m benchmarks.run --requests 30 --concurrency 4 --with-fallback
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import httpx

import app.auth as auth_module
import app.storage.sqlite as sqlite_storage
from app.main import app
from app.providers.mock import MockProvider
from app.providers.registry import registry as global_registry
from app.reliability.circuit_breaker import circuit_breaker_registry
from app.storage.sqlite import SQLiteAPIKeyStore


def _percentile(sorted_values: List[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)
    idx = (len(sorted_values) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(sorted_values[lo], 3)
    frac = idx - lo
    val = sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac
    return round(val, 3)


@dataclass
class ScenarioResult:
    scenario: str
    total_requests: int
    success_count: int
    error_count: int
    success_rate: float
    error_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_ttft_ms: Optional[float]
    tokens_per_sec: float
    total_tokens: int
    retry_count: int
    fallback_count: int
    estimated_cost_usd: float


async def _run_single_request(
    client: httpx.AsyncClient,
    model: str,
    stream: bool,
    prompt: str,
    headers: Dict[str, str],
) -> tuple[bool, float, Optional[float], int]:
    """Execute one HTTP request and return (ok, latency_ms, ttft_ms, streamed_tokens_est)."""
    start = time.monotonic()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
        "max_tokens": 64,
    }
    if not stream:
        resp = await client.post("/v1/chat/completions", json=payload, headers=headers)
        latency_ms = (time.monotonic() - start) * 1000
        if resp.status_code != 200:
            return False, latency_ms, None, 0
        data = resp.json()
        tokens = int(data.get("usage", {}).get("total_tokens", 0) or 0)
        return True, latency_ms, None, tokens

    ttft_ms: Optional[float] = None
    streamed_chars = 0
    async with client.stream("POST", "/v1/chat/completions", json=payload, headers=headers) as resp:
        if resp.status_code != 200:
            await resp.aread()
            return False, (time.monotonic() - start) * 1000, None, 0
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            if "error" in chunk:
                return False, (time.monotonic() - start) * 1000, ttft_ms, 0
            choices = chunk.get("choices") or []
            if choices:
                content = choices[0].get("delta", {}).get("content")
                if content:
                    if ttft_ms is None:
                        ttft_ms = (time.monotonic() - start) * 1000
                    streamed_chars += len(content)

    latency_ms = (time.monotonic() - start) * 1000
    est_tokens = max(1, math.ceil(len(prompt) / 4)) + max(1, math.ceil(streamed_chars / 4))
    return True, latency_ms, ttft_ms, est_tokens


async def _execute_scenario(
    client: httpx.AsyncClient,
    store: SQLiteAPIKeyStore,
    scenario: str,
    model: str,
    stream: bool,
    num_requests: int,
    concurrency: int,
    headers: Dict[str, str],
) -> ScenarioResult:
    sem = asyncio.Semaphore(max(1, concurrency))
    wall_start = time.monotonic()

    async def worker(idx: int):
        async with sem:
            return await _run_single_request(
                client=client,
                model=model,
                stream=stream,
                prompt=f"Benchmark request #{idx}: reply deterministically.",
                headers=headers,
            )

    results = await asyncio.gather(*[worker(i) for i in range(num_requests)])
    wall_elapsed = max(1e-6, time.monotonic() - wall_start)

    latencies = sorted(r[1] for r in results)
    ttfts = [r[2] for r in results if r[2] is not None]
    success_count = sum(1 for r in results if r[0])
    error_count = num_requests - success_count
    total_tokens = sum(r[3] for r in results)

    # Read recorded retry/fallback/cost metrics from SQLite request_logs for this scenario
    _, logs = store.list_request_logs(limit=max(200, num_requests))
    recent_logs = logs[:num_requests]
    retry_count = sum(int(entry.get("retry_count", 0)) for entry in recent_logs)
    fallback_count = sum(1 for entry in recent_logs if entry.get("fallback_used"))
    cost_sum = round(
        sum(float(entry["estimated_cost_usd"]) for entry in recent_logs if entry.get("estimated_cost_usd") is not None),
        8,
    )

    return ScenarioResult(
        scenario=scenario,
        total_requests=num_requests,
        success_count=success_count,
        error_count=error_count,
        success_rate=round(success_count / num_requests, 4) if num_requests else 0.0,
        error_rate=round(error_count / num_requests, 4) if num_requests else 0.0,
        avg_latency_ms=round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        avg_ttft_ms=round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
        tokens_per_sec=round(total_tokens / wall_elapsed, 2),
        total_tokens=total_tokens,
        retry_count=retry_count,
        fallback_count=fallback_count,
        estimated_cost_usd=cost_sum,
    )


async def run_offline_benchmark(
    num_requests: int = 20,
    concurrency: int = 4,
    mock_latency: float = 0.005,
    mock_error_rate: float = 0.0,
    include_non_streaming: bool = True,
    include_streaming: bool = True,
    with_fallback: bool = False,
) -> Dict[str, Any]:
    """Run deterministic offline benchmark scenarios against the in-process FastAPI ASGI app."""
    orig_providers = dict(global_registry._providers)
    orig_model_map = dict(global_registry._model_to_provider)
    orig_store = sqlite_storage.api_key_store
    orig_require_auth = auth_module.REQUIRE_AUTH

    await circuit_breaker_registry.reset_all()
    scenarios: List[ScenarioResult] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = os.path.join(tmp_dir, "benchmark.db")
        bench_store = SQLiteAPIKeyStore(db_path=db_path)
        bench_store.initialize()
        sqlite_storage.api_key_store = bench_store
        auth_module.REQUIRE_AUTH = True

        _rec, raw_key = bench_store.create_key(
            name="benchmark-key",
            requests_per_minute=max(1000, num_requests * 10),
            tokens_per_minute=max(1_000_000, num_requests * 5000),
            daily_token_limit=max(5_000_000, num_requests * 10000),
            monthly_token_limit=max(50_000_000, num_requests * 50000),
        )
        headers = {"Authorization": f"Bearer {raw_key}"}

        try:
            global_registry._providers.clear()
            global_registry._model_to_provider.clear()
            global_registry.register(
                MockProvider(latency=mock_latency, error_rate=mock_error_rate, seed=42)
            )
            global_registry._router_engine._build_capabilities()

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://benchmark") as client:
                if include_non_streaming:
                    scenarios.append(
                        await _execute_scenario(
                            client, bench_store, "non_streaming_mock", "auto",
                            False, num_requests, concurrency, headers,
                        )
                    )
                if include_streaming:
                    scenarios.append(
                        await _execute_scenario(
                            client, bench_store, "streaming_mock", "auto",
                            True, num_requests, concurrency, headers,
                        )
                    )
                if with_fallback:
                    # Simulate primary failing provider triggering retry + automatic fallback
                    await circuit_breaker_registry.reset_all()
                    global_registry._providers.clear()
                    global_registry._model_to_provider.clear()
                    failing_primary = MockProvider(latency=0.0, error_rate=1.0, seed=7)
                    healthy_backup = MockProvider(latency=mock_latency, error_rate=0.0, seed=8)
                    healthy_backup.name = "mock-backup"
                    healthy_backup.model_id = "mock-backup-1"
                    global_registry.register(failing_primary)
                    global_registry.register(healthy_backup)
                    global_registry._router_engine._build_capabilities()

                    # Use small retry delay during offline fallback benchmark
                    import app.reliability.config as rel_cfg
                    orig_delay = rel_cfg.INITIAL_RETRY_DELAY_SECONDS
                    rel_cfg.INITIAL_RETRY_DELAY_SECONDS = 0.002
                    try:
                        fb_reqs = min(num_requests, 5)
                        scenarios.append(
                            await _execute_scenario(
                                client, bench_store, "retry_and_fallback", "auto",
                                False, fb_reqs, 1, headers,
                            )
                        )
                    finally:
                        rel_cfg.INITIAL_RETRY_DELAY_SECONDS = orig_delay
        finally:
            global_registry._providers = orig_providers
            global_registry._model_to_provider = orig_model_map
            global_registry._router_engine._build_capabilities()
            sqlite_storage.api_key_store = orig_store
            auth_module.REQUIRE_AUTH = orig_require_auth
            await circuit_breaker_registry.reset_all()

    return {
        "mode": "offline",
        "scenarios": [asdict(s) for s in scenarios],
    }


def format_report_table(report: Dict[str, Any]) -> str:
    """Format benchmark report as a concise human-readable table."""
    header = (
        f"{'Scenario':<22} {'Reqs':>5} {'OK%':>7} {'Avg(ms)':>9} "
        f"{'P50(ms)':>9} {'P95(ms)':>9} {'TTFT(ms)':>9} {'Tok/s':>9} "
        f"{'Retries':>8} {'Fallbacks':>10} {'Cost($)':>9}"
    )
    sep = "-" * len(header)
    lines = [f"ModelMesh Benchmark Report (mode={report['mode']})", sep, header, sep]
    for s in report["scenarios"]:
        ttft = f"{s['avg_ttft_ms']:.2f}" if s["avg_ttft_ms"] is not None else "-"
        lines.append(
            f"{s['scenario']:<22} {s['total_requests']:>5} {s['success_rate']*100:>6.1f}% "
            f"{s['avg_latency_ms']:>9.2f} {s['p50_latency_ms']:>9.2f} {s['p95_latency_ms']:>9.2f} "
            f"{ttft:>9} {s['tokens_per_sec']:>9.1f} {s['retry_count']:>8} "
            f"{s['fallback_count']:>10} {s['estimated_cost_usd']:>9.4f}"
        )
    lines.append(sep)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ModelMesh lightweight benchmark runner")
    parser.add_argument("--requests", type=int, default=20, help="Requests per scenario")
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests")
    parser.add_argument("--latency", type=float, default=0.005, help="Simulated mock latency in seconds")
    parser.add_argument("--error-rate", type=float, default=0.0, help="Simulated mock error rate (0.0-1.0)")
    parser.add_argument("--stream-only", action="store_true", help="Run only streaming scenario")
    parser.add_argument("--non-stream-only", action="store_true", help="Run only non-streaming scenario")
    parser.add_argument("--with-fallback", action="store_true", help="Include retry+fallback scenario")
    parser.add_argument("--output", type=str, default="", help="Optional JSON report output file path")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Opt-in flag for live server benchmarking (disabled by default; requires --base-url and --model)",
    )
    parser.add_argument("--base-url", type=str, default="", help="Live gateway base URL (used only with --live)")
    parser.add_argument("--model", type=str, default="auto", help="Model ID for --live mode")
    args = parser.parse_args(argv)

    if args.live:
        if not args.base_url:
            print("Error: --live requires explicit --base-url (e.g., http://127.0.0.1:8080).", file=sys.stderr)
            return 2
        print("Live HTTP benchmarking requires explicit gateway URL and credentials via GATEWAY_API_KEY.", file=sys.stderr)
        api_key = os.getenv("GATEWAY_API_KEY", "")
        if not api_key:
            print("Error: set GATEWAY_API_KEY environment variable when using --live.", file=sys.stderr)
            return 2
        # Minimal live runner using explicit URL & key
        async def _run_live():
            async with httpx.AsyncClient(base_url=args.base_url.rstrip("/"), timeout=30.0) as client:
                hdrs = {"Authorization": f"Bearer {api_key}"}
                latencies = []
                ok = 0
                tok = 0
                t0 = time.monotonic()
                for i in range(args.requests):
                    s, lat, _ttft, t_cnt = await _run_single_request(
                        client, args.model, args.stream_only, f"Live benchmark #{i}", hdrs
                    )
                    if s:
                        ok += 1
                    latencies.append(lat)
                    tok += t_cnt
                wall = max(1e-6, time.monotonic() - t0)
                latencies.sort()
                return {
                    "mode": "live",
                    "scenarios": [
                        asdict(
                            ScenarioResult(
                                scenario=f"live_{args.model}",
                                total_requests=args.requests,
                                success_count=ok,
                                error_count=args.requests - ok,
                                success_rate=round(ok / args.requests, 4),
                                error_rate=round((args.requests - ok) / args.requests, 4),
                                avg_latency_ms=round(sum(latencies) / len(latencies), 3),
                                p50_latency_ms=_percentile(latencies, 50),
                                p95_latency_ms=_percentile(latencies, 95),
                                avg_ttft_ms=None,
                                tokens_per_sec=round(tok / wall, 2),
                                total_tokens=tok,
                                retry_count=0,
                                fallback_count=0,
                                estimated_cost_usd=0.0,
                            )
                        )
                    ],
                }

        report = asyncio.run(_run_live())
    else:
        include_non_stream = not args.stream_only
        include_stream = not args.non_stream_only
        report = asyncio.run(
            run_offline_benchmark(
                num_requests=args.requests,
                concurrency=args.concurrency,
                mock_latency=args.latency,
                mock_error_rate=args.error_rate,
                include_non_streaming=include_non_stream,
                include_streaming=include_stream,
                with_fallback=args.with_fallback,
            )
        )

    print(format_report_table(report))

    if args.output:
        parent = os.path.dirname(os.path.abspath(args.output))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved JSON report to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
