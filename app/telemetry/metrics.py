"""Lightweight thread-safe in-process operational metrics and Prometheus text exposition."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Dict, Iterable, Tuple

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


def _escape_label(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace('"', '\\"')
    )


def _format_labels(labels: Tuple[Tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    parts = [f'{k}="{_escape_label(v)}"' for k, v in labels]
    return "{" + ",".join(parts) + "}"


class _HistogramData:
    __slots__ = ("buckets", "sum", "count")

    def __init__(self, boundaries: Tuple[float, ...]):
        self.buckets: list[int] = [0] * (len(boundaries) + 1)  # last slot is +Inf
        self.sum: float = 0.0
        self.count: int = 0


class MetricsRegistry:
    """Thread-safe in-process metrics collector supporting Prometheus text exposition."""

    def __init__(self):
        self._lock = threading.Lock()
        self._counters: Dict[str, Dict[Tuple[Tuple[str, str], ...], float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self._histograms: Dict[str, Dict[Tuple[Tuple[str, str], ...], _HistogramData]] = defaultdict(dict)
        self._descriptions: Dict[str, Tuple[str, str]] = {
            "modelmesh_gateway_requests_total": ("counter", "Total gateway HTTP requests handled."),
            "modelmesh_provider_attempts_total": ("counter", "Total upstream provider attempts (including retries and fallbacks)."),
            "modelmesh_retries_total": ("counter", "Total retry attempts triggered across providers."),
            "modelmesh_fallbacks_total": ("counter", "Total fallback transitions between providers."),
            "modelmesh_rate_limit_rejections_total": ("counter", "Total requests rejected by rate limit or quota enforcement."),
            "modelmesh_tokens_total": ("counter", "Total tokens accounted by provider, model, token type, and source."),
            "modelmesh_estimated_cost_usd_total": ("counter", "Total estimated USD cost across requests."),
            "modelmesh_request_duration_seconds": ("histogram", "End-to-end gateway request latency in seconds."),
            "modelmesh_provider_attempt_duration_seconds": ("histogram", "Upstream provider attempt latency in seconds."),
            "modelmesh_streaming_ttft_seconds": ("histogram", "Time to first committed streaming chunk in seconds."),
            "modelmesh_circuit_breaker_state": ("gauge", "Current circuit breaker state per provider (1=active, 0=inactive)."),
            "modelmesh_cache_requests_total": ("counter", "Total exact-cache evaluations by status (hit, miss, bypass)."),
            "modelmesh_routing_decisions_total": ("counter", "Total routing decisions by strategy, provider, and model."),
        }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._histograms.clear()

    def inc_counter(self, name: str, value: float = 1.0, **labels: str) -> None:
        label_tuple = tuple(sorted((str(k), str(v)) for k, v in labels.items()))
        with self._lock:
            self._counters[name][label_tuple] += value

    def observe_histogram(self, name: str, value_seconds: float, **labels: str) -> None:
        label_tuple = tuple(sorted((str(k), str(v)) for k, v in labels.items()))
        val = max(0.0, float(value_seconds))
        with self._lock:
            hist = self._histograms[name].get(label_tuple)
            if hist is None:
                hist = _HistogramData(_LATENCY_BUCKETS)
                self._histograms[name][label_tuple] = hist
            hist.sum += val
            hist.count += 1
            for idx, bound in enumerate(_LATENCY_BUCKETS):
                if val <= bound:
                    hist.buckets[idx] += 1
            hist.buckets[-1] += 1

    def record_gateway_request(
        self,
        method: str,
        path: str,
        status_code: int,
        outcome: str,
        duration_seconds: float,
    ) -> None:
        self.inc_counter(
            "modelmesh_gateway_requests_total",
            method=method,
            path=path,
            status_code=str(status_code),
            outcome=outcome,
        )
        self.observe_histogram(
            "modelmesh_request_duration_seconds",
            duration_seconds,
            path=path,
            outcome=outcome,
        )

    def record_provider_attempt(
        self,
        provider: str,
        model: str,
        outcome: str,
        duration_seconds: float,
    ) -> None:
        self.inc_counter(
            "modelmesh_provider_attempts_total",
            provider=provider,
            model=model,
            outcome=outcome,
        )
        self.observe_histogram(
            "modelmesh_provider_attempt_duration_seconds",
            duration_seconds,
            provider=provider,
            model=model,
            outcome=outcome,
        )

    def record_retry(self, provider: str, model: str) -> None:
        self.inc_counter("modelmesh_retries_total", provider=provider, model=model)

    def record_fallback(self, from_provider: str, to_provider: str) -> None:
        self.inc_counter("modelmesh_fallbacks_total", from_provider=from_provider, to_provider=to_provider)

    def record_rate_limit_rejection(self, code: str) -> None:
        self.inc_counter("modelmesh_rate_limit_rejections_total", code=code)

    def record_tokens_and_cost(
        self,
        provider: str,
        model: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        usage_source: str,
        estimated_cost_usd: float | None,
        cost_source: str,
    ) -> None:
        if prompt_tokens is not None and prompt_tokens > 0:
            self.inc_counter(
                "modelmesh_tokens_total",
                value=float(prompt_tokens),
                provider=provider,
                model=model,
                token_type="prompt",
                source=usage_source,
            )
        if completion_tokens is not None and completion_tokens > 0:
            self.inc_counter(
                "modelmesh_tokens_total",
                value=float(completion_tokens),
                provider=provider,
                model=model,
                token_type="completion",
                source=usage_source,
            )
        if estimated_cost_usd is not None and estimated_cost_usd >= 0:
            self.inc_counter(
                "modelmesh_estimated_cost_usd_total",
                value=float(estimated_cost_usd),
                provider=provider,
                model=model,
                cost_source=cost_source,
            )

    def record_streaming_ttft(self, provider: str, model: str, ttft_seconds: float) -> None:
        self.observe_histogram(
            "modelmesh_streaming_ttft_seconds",
            ttft_seconds,
            provider=provider,
            model=model,
        )

    def record_cache_request(self, status: str) -> None:
        self.inc_counter("modelmesh_cache_requests_total", status=status)

    def record_routing_decision(self, strategy: str, provider: str, model: str) -> None:
        self.inc_counter(
            "modelmesh_routing_decisions_total",
            strategy=strategy,
            provider=provider,
            model=model,
        )

    def render_prometheus(self, breaker_stats: Dict[str, dict] | None = None) -> str:
        """Render all metrics in Prometheus text exposition format (0.0.4)."""
        lines: list[str] = []

        with self._lock:
            counters_snapshot = {
                name: dict(series) for name, series in self._counters.items()
            }
            histograms_snapshot = {
                name: {
                    labels: (list(h.buckets), h.sum, h.count)
                    for labels, h in series.items()
                }
                for name, series in self._histograms.items()
            }

        for metric_name in (
            "modelmesh_gateway_requests_total",
            "modelmesh_provider_attempts_total",
            "modelmesh_retries_total",
            "modelmesh_fallbacks_total",
            "modelmesh_rate_limit_rejections_total",
            "modelmesh_tokens_total",
            "modelmesh_estimated_cost_usd_total",
            "modelmesh_cache_requests_total",
            "modelmesh_routing_decisions_total",
        ):
            mtype, help_text = self._descriptions[metric_name]
            lines.append(f"# HELP {metric_name} {help_text}")
            lines.append(f"# TYPE {metric_name} {mtype}")
            series = counters_snapshot.get(metric_name, {})
            for labels, val in sorted(series.items()):
                lines.append(f"{metric_name}{_format_labels(labels)} {val:g}")

        for metric_name in (
            "modelmesh_request_duration_seconds",
            "modelmesh_provider_attempt_duration_seconds",
            "modelmesh_streaming_ttft_seconds",
        ):
            mtype, help_text = self._descriptions[metric_name]
            lines.append(f"# HELP {metric_name} {help_text}")
            lines.append(f"# TYPE {metric_name} {mtype}")
            series = histograms_snapshot.get(metric_name, {})
            for labels, (buckets, total_sum, total_count) in sorted(series.items()):
                for idx, bound in enumerate(_LATENCY_BUCKETS):
                    b_labels = labels + (("le", str(bound)),)
                    lines.append(f"{metric_name}_bucket{_format_labels(b_labels)} {buckets[idx]}")
                inf_labels = labels + (("le", "+Inf"),)
                lines.append(f"{metric_name}_bucket{_format_labels(inf_labels)} {buckets[-1]}")
                lines.append(f"{metric_name}_sum{_format_labels(labels)} {total_sum:.6f}")
                lines.append(f"{metric_name}_count{_format_labels(labels)} {total_count}")

        mtype, help_text = self._descriptions["modelmesh_circuit_breaker_state"]
        lines.append(f"# HELP modelmesh_circuit_breaker_state {help_text}")
        lines.append(f"# TYPE modelmesh_circuit_breaker_state {mtype}")
        if breaker_stats:
            for provider_name, stats in sorted(breaker_stats.items()):
                active_state = stats.get("state", "closed")
                for st in ("closed", "open", "half_open"):
                    val = 1 if active_state == st else 0
                    lbl = _format_labels((("provider", provider_name), ("state", st)))
                    lines.append(f"modelmesh_circuit_breaker_state{lbl} {val}")

        return "\n".join(lines) + "\n"


metrics_registry = MetricsRegistry()
