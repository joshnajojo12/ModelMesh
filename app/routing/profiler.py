"""Bounded SQLite telemetry profiler with short-TTL caching and cold-start smoothing."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import app.config as config
import app.storage.sqlite as sqlite_storage

PRIOR_SUCCESS_RATE = 0.95
PRIOR_LATENCY_MS = 1000.0
PRIOR_TTFT_MS = 300.0


@dataclass(frozen=True)
class ModelTelemetryProfile:
    """Blended historical performance profile for a (provider, model) pair."""

    provider: str
    model: str
    sample_count: int
    observed_success_rate: Optional[float]
    observed_avg_latency_ms: Optional[float]
    observed_p95_latency_ms: Optional[float]
    observed_avg_ttft_ms: Optional[float]
    effective_success_rate: float
    effective_latency_ms: float
    effective_ttft_ms: float
    is_cold_start: bool

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "sample_count": self.sample_count,
            "observed_success_rate": self.observed_success_rate,
            "observed_avg_latency_ms": self.observed_avg_latency_ms,
            "observed_p95_latency_ms": self.observed_p95_latency_ms,
            "observed_avg_ttft_ms": self.observed_avg_ttft_ms,
            "effective_success_rate": round(self.effective_success_rate, 4),
            "effective_latency_ms": round(self.effective_latency_ms, 3),
            "effective_ttft_ms": round(self.effective_ttft_ms, 3),
            "is_cold_start": self.is_cold_start,
        }


class TelemetryProfiler:
    """
    Caches recent SQLite provider/model telemetry for a short TTL so routing avoids
    running per-request table scans while converging smoothly past cold start.
    """

    def __init__(self, clock: Optional[Callable[[], float]] = None):
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._cached_stats: Dict[Tuple[str, str], Dict[str, object]] = {}
        self._last_refresh: Optional[float] = None

    def invalidate(self) -> None:
        """Invalidate cached profiles so the next lookup refreshes from SQLite."""
        with self._lock:
            self._last_refresh = None
            self._cached_stats = {}

    def _get_raw_stats(self, force_refresh: bool = False) -> Dict[Tuple[str, str], Dict[str, object]]:
        ttl = getattr(config, "ROUTING_PROFILE_TTL_SECONDS", 15.0)
        lookback = getattr(config, "ROUTING_LOOKBACK_HOURS", 24)
        now = self._clock()

        with self._lock:
            if (
                not force_refresh
                and self._last_refresh is not None
                and ttl > 0
                and (now - self._last_refresh) < ttl
            ):
                return self._cached_stats

        try:
            fresh = sqlite_storage.api_key_store.get_provider_model_telemetry_stats(
                lookback_hours=lookback,
                max_attempts=2000,
            )
        except Exception:
            fresh = {}

        with self._lock:
            self._cached_stats = fresh
            self._last_refresh = now
            return self._cached_stats

    def get_profile(
        self,
        provider: str,
        model: str,
        force_refresh: bool = False,
    ) -> ModelTelemetryProfile:
        """Return cold-start-smoothed historical profile for (provider, model)."""
        min_samples = max(1, int(getattr(config, "ROUTING_MIN_SAMPLES", 5)))
        raw = self._get_raw_stats(force_refresh=force_refresh).get((provider, model))

        if not raw or int(raw.get("sample_count", 0)) == 0:
            return ModelTelemetryProfile(
                provider=provider,
                model=model,
                sample_count=0,
                observed_success_rate=None,
                observed_avg_latency_ms=None,
                observed_p95_latency_ms=None,
                observed_avg_ttft_ms=None,
                effective_success_rate=PRIOR_SUCCESS_RATE,
                effective_latency_ms=PRIOR_LATENCY_MS,
                effective_ttft_ms=PRIOR_TTFT_MS,
                is_cold_start=True,
            )

        count = int(raw["sample_count"])
        obs_sr = float(raw["success_rate"])
        obs_lat = float(raw["avg_latency_ms"])
        obs_p95 = float(raw["p95_latency_ms"])
        obs_ttft = raw.get("avg_ttft_ms")

        weight = min(1.0, count / float(min_samples))
        eff_sr = weight * obs_sr + (1.0 - weight) * PRIOR_SUCCESS_RATE
        eff_lat = weight * obs_lat + (1.0 - weight) * PRIOR_LATENCY_MS
        if obs_ttft is not None:
            eff_ttft = weight * float(obs_ttft) + (1.0 - weight) * PRIOR_TTFT_MS
        else:
            eff_ttft = PRIOR_TTFT_MS

        return ModelTelemetryProfile(
            provider=provider,
            model=model,
            sample_count=count,
            observed_success_rate=obs_sr,
            observed_avg_latency_ms=obs_lat,
            observed_p95_latency_ms=obs_p95,
            observed_avg_ttft_ms=float(obs_ttft) if obs_ttft is not None else None,
            effective_success_rate=eff_sr,
            effective_latency_ms=eff_lat,
            effective_ttft_ms=eff_ttft,
            is_cold_start=count < min_samples,
        )


telemetry_profiler = TelemetryProfiler()
