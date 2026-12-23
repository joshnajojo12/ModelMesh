"""RouterEngine - Explainable multi-signal routing engine for ModelMesh."""

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from app.errors import ProviderError
from app.providers.mock import MockProvider
from app.reliability.circuit_breaker import CircuitState, circuit_breaker_registry
from app.routing.classifier import classifier as default_classifier
from app.routing.models import ModelCapability, RoutingDecision
from app.routing.policy import RoutingPolicy, RoutingStrategy, get_policy_from_config
from app.routing.profiler import telemetry_profiler
from app.schemas import ChatRequest
from app.telemetry.pricing import lookup_model_price

if TYPE_CHECKING:
    from app.providers.base import Provider
    from app.providers.registry import ProviderRegistry
else:
    from app.providers.base import Provider

logger = logging.getLogger(__name__)


@dataclass
class RoutingContext:
    """Context information for routing decisions."""
    task_category: str = "general_chat"
    task_confidence: float = 0.0
    task_signals: List[str] = None

    def __post_init__(self):
        if self.task_signals is None:
            self.task_signals = []


def _estimate_input_tokens(request: ChatRequest) -> int:
    total_chars = sum(len(m.content) for m in request.messages)
    return max(1, math.ceil(total_chars / 4)) + 4 * len(request.messages)


class RouterEngine:
    """
    Deterministic, explainable multi-signal routing engine for ModelMesh.

    Pipeline for automatic routing ('auto' and 'auto:<strategy>'):
    1. Classify task & extract request requirements (streaming, estimated input tokens, params).
    2. Filter configured & capability-compatible candidates (isolating MockProvider).
    3. Exclude OPEN circuit breakers; prefer CLOSED over HALF_OPEN.
    4. Score candidates using strategy weights (pricing, profiler latency/TTFT, reliability, task suitability).
    5. Break ties deterministically by provider priority, provider name, and model ID.
    """

    def __init__(self, registry: 'ProviderRegistry', policy: Optional[RoutingPolicy] = None):
        self._registry = registry
        self._policy = policy or get_policy_from_config()
        self._classifier = default_classifier
        self._capabilities: Dict[str, ModelCapability] = {}
        self._build_capabilities()

    def _build_capabilities(self) -> None:
        """Build normalized model capability metadata from registered providers."""
        self._capabilities.clear()
        for provider_name, provider in self._registry._providers.items():
            caps = provider.get_capabilities() if hasattr(provider, "get_capabilities") else []
            if not caps:
                caps = [
                    ModelCapability(
                        model_id=provider.model_id,
                        provider=provider_name,
                        context_window=None,
                        supported_input_modalities=["text"],
                        supported_output_modalities=["text"],
                        supported_parameters=["temperature", "top_p", "max_tokens"],
                        supports_streaming=True,
                        task_suitability={},
                        is_available=self._is_provider_available(provider_name),
                        source="configured",
                    )
                ]
            for cap in caps:
                self._capabilities[cap.model_id] = cap

    def classify_task(self, request: ChatRequest) -> Tuple[str, float, List[str]]:
        """Classify the task based on chat request content."""
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        system_prompt = ""
        for m in request.messages:
            if m.role == "system":
                system_prompt = m.content
                break

        result = self._classifier.classify(messages, system_prompt)
        return result.category.value, result.confidence, result.signals

    def _is_provider_available(self, provider_name: str) -> bool:
        """Check if a provider is registered and configured via public is_configured() contract."""
        if provider_name not in self._registry._providers:
            return False
        provider = self._registry._providers[provider_name]
        return bool(provider.is_configured())

    def _get_breaker_state(self, provider_name: str) -> CircuitState:
        """Read current circuit breaker state without blocking."""
        breaker = circuit_breaker_registry.get_breaker_sync(provider_name)
        if breaker is None:
            return CircuitState.CLOSED
        return breaker.state

    def _check_capability_compatibility(
        self,
        request: ChatRequest,
        cap: ModelCapability,
        estimated_input_tokens: int,
    ) -> Optional[str]:
        """Return None if compatible, or a short rejection reason string."""
        if not cap.is_available:
            return "capability_unavailable"
        if cap.supported_input_modalities and "text" not in cap.supported_input_modalities:
            return "input_modality_unsupported"
        if cap.supported_output_modalities and "text" not in cap.supported_output_modalities:
            return "output_modality_unsupported"
        if request.stream and not cap.supports_streaming:
            return "streaming_unsupported"
        if cap.context_window is not None and estimated_input_tokens > cap.context_window:
            return "context_window_exceeded"
        if cap.supported_parameters:
            if request.temperature is not None and "temperature" not in cap.supported_parameters:
                return "parameter_temperature_unsupported"
            if request.top_p is not None and "top_p" not in cap.supported_parameters:
                return "parameter_top_p_unsupported"
            if request.max_tokens is not None and "max_tokens" not in cap.supported_parameters:
                return "parameter_max_tokens_unsupported"
        return None

    def _is_request_compatible(self, request: ChatRequest, provider_name: str, model_id: str) -> bool:
        """Check whether known capability metadata permits handling this request."""
        cap = self._capabilities.get(model_id)
        if cap is None:
            return self._is_provider_available(provider_name)
        return self._check_capability_compatibility(request, cap, _estimate_input_tokens(request)) is None

    def _is_model_available(self, model_id: str) -> bool:
        """Check if a model is available through any registered provider."""
        if model_id in self._capabilities:
            cap = self._capabilities[model_id]
            return cap.is_available and self._is_provider_available(cap.provider)

        try:
            provider = self._registry.get_provider(model_id)
            return self._is_provider_available(provider.name)
        except ProviderError:
            pass
        return False

    def _get_provider_for_explicit_model(self, model: str) -> Tuple[str, str]:
        """Get (provider_name, model_to_use) for an explicitly selected model."""
        try:
            provider = self._registry.get_provider(model)
            return provider.name, provider.model_id
        except ProviderError:
            pass

        if model in self._registry._model_to_provider:
            provider_name = self._registry._model_to_provider[model]
            return provider_name, model

        if model.startswith("openrouter:") and self._is_provider_available("openrouter"):
            or_provider = self._registry.get_provider("openrouter")
            catalogue = getattr(or_provider, "_catalogue", None)
            upstream_id = model[len("openrouter:"):]
            if not upstream_id:
                raise ProviderError(
                    message=f"Model '{model}' not found",
                    status_code=404,
                    error_type="not_found_error",
                    retryable=False,
                )
            if (
                catalogue is not None
                and catalogue._last_fetch is not None
                and catalogue._models
                and upstream_id != "auto"
                and catalogue.get_model(upstream_id) is None
            ):
                raise ProviderError(
                    message=f"Model '{model}' not found in OpenRouter catalogue",
                    status_code=404,
                    error_type="not_found_error",
                    retryable=False,
                )
            return "openrouter", model

        raise ProviderError(
            message=f"Model '{model}' not found",
            status_code=404,
            error_type="not_found_error",
            retryable=False,
        )

    def route_explicit(self, model: str, request: Optional[ChatRequest] = None) -> RoutingDecision:
        """Route an explicitly selected model without silently rewriting it."""
        provider_name, model_to_use = self._get_provider_for_explicit_model(model)

        if not self._is_provider_available(provider_name):
            raise ProviderError(
                message=f"Provider '{provider_name}' is not available",
                status_code=404,
                error_type="not_found_error",
                retryable=False,
            )

        if request is not None and not self._is_request_compatible(request, provider_name, model_to_use):
            raise ProviderError(
                message=f"Model '{model}' capabilities are incompatible with request parameters",
                status_code=400,
                error_type="invalid_request_error",
                retryable=False,
            )

        return RoutingDecision(
            requested_model=model,
            selected_provider=provider_name,
            selected_model=model_to_use,
            routing_strategy="explicit",
            strategy="explicit",
            matched_rule="explicit_model",
            reason=f"Explicit model selection resolved to provider '{provider_name}'",
            task_category=None,
        )

    def _resolve_strategy(self, requested_model: str) -> RoutingStrategy:
        """Resolve RoutingStrategy from 'auto', 'auto:<strategy>', or policy default."""
        if requested_model.startswith("auto:"):
            raw = requested_model[len("auto:"):].strip().lower()
            try:
                strat = RoutingStrategy(raw)
                return strat
            except ValueError:
                raise ProviderError(
                    message=f"Model '{requested_model}' not found",
                    status_code=404,
                    error_type="not_found_error",
                    retryable=False,
                )
        strat = self._policy.strategy
        if isinstance(strat, str):
            strat = RoutingStrategy(strat)
        return strat

    def _gather_candidates(
        self,
        request: ChatRequest,
        strategy: RoutingStrategy,
        estimated_input_tokens: int,
    ) -> Tuple[List[Tuple[str, str, ModelCapability, CircuitState]], List[Dict[str, str]]]:
        """Collect eligible non-OPEN candidates and record filtered-out reasons."""
        filtered_out: List[Dict[str, str]] = []
        candidates: List[Tuple[str, str, ModelCapability, CircuitState]] = []

        real_configured_providers = [
            p_name
            for p_name, p in self._registry._providers.items()
            if not isinstance(p, MockProvider) and self._is_provider_available(p_name)
        ]
        has_real_providers = len(real_configured_providers) > 0

        multi_model_strategies = {
            RoutingStrategy.CHEAPEST,
            RoutingStrategy.FASTEST,
            RoutingStrategy.RELIABLE,
            RoutingStrategy.BALANCED,
            RoutingStrategy.CAPABILITY,
        }

        for provider_name in sorted(self._registry._providers.keys()):
            provider = self._registry._providers[provider_name]
            if not self._is_provider_available(provider_name):
                filtered_out.append({
                    "provider": provider_name,
                    "model": provider.model_id,
                    "reason": "provider_unconfigured",
                })
                continue

            # Strict MockProvider isolation (covers both 'mock' and mock aliases like 'mock-backup')
            if isinstance(provider, MockProvider):
                if has_real_providers:
                    filtered_out.append({
                        "provider": provider_name,
                        "model": provider.model_id,
                        "reason": "mock_isolated_when_real_providers_configured",
                    })
                    continue
                if not self._policy.allow_mock_routing:
                    filtered_out.append({
                        "provider": provider_name,
                        "model": provider.model_id,
                        "reason": "mock_routing_disabled",
                    })
                    continue

            breaker_state = self._get_breaker_state(provider_name)
            if breaker_state == CircuitState.OPEN:
                filtered_out.append({
                    "provider": provider_name,
                    "model": provider.model_id,
                    "reason": "circuit_breaker_open",
                })
                continue

            # Select candidate capabilities for this provider
            provider_caps: List[ModelCapability] = []
            if strategy in multi_model_strategies:
                for cap in self._capabilities.values():
                    if cap.provider == provider_name and cap.source in ("configured", "catalogue"):
                        provider_caps.append(cap)
            if not provider_caps:
                default_cap = self._capabilities.get(provider.model_id)
                if default_cap is None:
                    default_cap = ModelCapability(
                        model_id=provider.model_id,
                        provider=provider_name,
                        supported_input_modalities=["text"],
                        supported_output_modalities=["text"],
                        supported_parameters=["temperature", "top_p", "max_tokens"],
                        supports_streaming=True,
                        is_available=True,
                    )
                provider_caps = [default_cap]

            seen_models: set[str] = set()
            for cap in provider_caps:
                if cap.model_id in seen_models:
                    continue
                seen_models.add(cap.model_id)
                compat_err = self._check_capability_compatibility(request, cap, estimated_input_tokens)
                if compat_err is not None:
                    filtered_out.append({
                        "provider": provider_name,
                        "model": cap.model_id,
                        "reason": compat_err,
                    })
                    continue
                candidates.append((provider_name, cap.model_id, cap, breaker_state))

        return candidates, filtered_out

    def route_auto(
        self,
        request: ChatRequest,
        strategy_override: Optional[RoutingStrategy] = None,
    ) -> RoutingDecision:
        """Route an 'auto' or 'auto:<strategy>' request deterministically."""
        strategy = strategy_override or self._resolve_strategy(request.model)
        task_category, task_confidence, _signals = self.classify_task(request)
        estimated_input = _estimate_input_tokens(request)

        candidates, filtered_out = self._gather_candidates(request, strategy, estimated_input)
        if not candidates:
            raise ProviderError(
                message="No compatible healthy provider available for automatic routing",
                status_code=503,
                error_type="api_error",
                retryable=False,
            )

        expected_output = request.max_tokens if request.max_tokens is not None else 256
        priorities = self._policy.provider_priorities
        mapped_provider = self._policy.task_category_mapping.get(task_category)

        # Gather cost and telemetry signals for all surviving candidates
        raw_entries: List[Dict[str, Any]] = []
        known_costs: List[float] = []
        latencies: List[float] = []

        for provider_name, model_id, cap, breaker_state in candidates:
            price = lookup_model_price(model_id)
            if price is not None:
                est_cost = (
                    estimated_input * price.input_per_1m + expected_output * price.output_per_1m
                ) / 1_000_000.0
                known_costs.append(est_cost)
            else:
                est_cost = None

            profile = telemetry_profiler.get_profile(provider_name, model_id)
            lat_metric = (
                profile.effective_ttft_ms
                if (request.stream and profile.observed_avg_ttft_ms is not None)
                else profile.effective_latency_ms
            )
            latencies.append(lat_metric)

            raw_entries.append({
                "provider": provider_name,
                "model": model_id,
                "cap": cap,
                "breaker_state": breaker_state,
                "est_cost": est_cost,
                "pricing_known": est_cost is not None,
                "profile": profile,
                "lat_metric": lat_metric,
            })

        min_cost = min(known_costs) if known_costs else 0.0
        max_cost = max(known_costs) if known_costs else 0.0
        min_lat = min(latencies) if latencies else 1.0

        scored: List[Dict[str, Any]] = []
        for entry in raw_entries:
            provider_name = entry["provider"]
            model_id = entry["model"]
            cap: ModelCapability = entry["cap"]
            b_state: CircuitState = entry["breaker_state"]
            profile = entry["profile"]
            lat_metric = entry["lat_metric"]

            # 1. Cost score (unknown pricing penalized conservatively, never treated as $0.00)
            if entry["pricing_known"]:
                if max_cost == min_cost:
                    cost_score = 1.0
                else:
                    cost_score = 1.0 - (entry["est_cost"] - min_cost) / (max_cost - min_cost)
            else:
                if strategy == RoutingStrategy.CHEAPEST:
                    cost_score = 0.15
                elif strategy == RoutingStrategy.BALANCED:
                    cost_score = 0.30
                else:
                    cost_score = 0.50

            # 2. Latency score (ratio-preserving in (0, 1])
            latency_score = min(1.0, max(0.01, min_lat / max(lat_metric, 0.1))) if lat_metric > 0 else 1.0

            # 3. Reliability score (historical success * live breaker preference)
            breaker_factor = 1.0 if b_state == CircuitState.CLOSED else 0.65
            reliability_score = profile.effective_success_rate * breaker_factor

            # 4. Task suitability score
            base_suit = float(cap.task_suitability.get(task_category, 0.5))
            task_boost = 0.35 if (mapped_provider == provider_name and task_category != "unknown") else 0.0
            task_score = min(1.0, base_suit + task_boost)

            # 5. Strategy score
            prio = priorities.get(provider_name, 999)
            if strategy == RoutingStrategy.CHEAPEST:
                total_score = 0.80 * cost_score + 0.15 * reliability_score + 0.05 * latency_score
            elif strategy == RoutingStrategy.FASTEST:
                total_score = 0.80 * latency_score + 0.15 * reliability_score + 0.05 * cost_score
            elif strategy == RoutingStrategy.RELIABLE:
                total_score = 0.80 * reliability_score + 0.15 * latency_score + 0.05 * cost_score
            elif strategy == RoutingStrategy.BALANCED:
                total_score = (
                    0.30 * cost_score
                    + 0.25 * latency_score
                    + 0.30 * reliability_score
                    + 0.15 * task_score
                )
            elif strategy == RoutingStrategy.TASK_AWARE:
                default_model_bonus = 0.02 if model_id == self._get_model_for_provider(provider_name) else 0.0
                total_score = (
                    0.55 * task_score
                    + 0.25 * reliability_score
                    + 0.10 * latency_score
                    + 0.10 * cost_score
                    + default_model_bonus
                )
            elif strategy == RoutingStrategy.CAPABILITY:
                total_score = 0.70 * base_suit + 0.20 * reliability_score + 0.10 * latency_score
            elif strategy == RoutingStrategy.PRIORITY:
                total_score = 1.0 / (1.0 + max(0, prio))
            else:  # RoutingStrategy.DEFAULT
                is_def = 1.0 if provider_name == self._policy.default_provider else 0.0
                total_score = 0.70 * is_def + 0.15 * reliability_score + 0.15 * latency_score

            scored.append({
                "provider": provider_name,
                "model": model_id,
                "priority": prio,
                "score": round(total_score, 6),
                "cost_score": round(cost_score, 4),
                "latency_score": round(latency_score, 4),
                "reliability_score": round(reliability_score, 4),
                "task_score": round(task_score, 4),
                "breaker_state": b_state.value,
                "pricing_known": entry["pricing_known"],
                "estimated_request_cost_usd": round(entry["est_cost"], 8) if entry["est_cost"] is not None else None,
                "sample_count": profile.sample_count,
                "is_cold_start": profile.is_cold_start,
            })

        scored.sort(key=lambda s: (-s["score"], s["priority"], s["provider"], s["model"]))
        winner = scored[0]

        # Build deduplicated ordered fallback_candidates (one best model per alternative provider)
        fallback_candidates: List[Tuple[str, str]] = []
        seen_fb_providers = {winner["provider"]}
        for item in scored[1:]:
            if item["provider"] not in seen_fb_providers:
                seen_fb_providers.add(item["provider"])
                fallback_candidates.append((item["provider"], item["model"]))

        matched_rule = f"strategy:{strategy.value}"
        if strategy == RoutingStrategy.TASK_AWARE and mapped_provider == winner["provider"]:
            matched_rule = f"task_category:{task_category}"
        elif strategy == RoutingStrategy.PRIORITY:
            matched_rule = "priority_rule"
        elif strategy == RoutingStrategy.DEFAULT and winner["provider"] == self._policy.default_provider:
            matched_rule = "default_provider"

        reason = (
            f"Strategy '{strategy.value}' selected '{winner['model']}' on '{winner['provider']}' "
            f"(score={winner['score']:.4f}, task='{task_category}', confidence={task_confidence:.2f})"
        )

        return RoutingDecision(
            requested_model=request.model,
            selected_provider=winner["provider"],
            selected_model=winner["model"],
            routing_strategy="auto",
            strategy=strategy.value,
            matched_rule=matched_rule,
            reason=reason,
            task_category=task_category,
            score_breakdown=scored,
            fallback_candidates=fallback_candidates,
            filtered_out=filtered_out,
        )

    def _get_highest_priority_provider(self) -> Optional[str]:
        """Get the highest priority available provider deterministically."""
        sorted_providers = sorted(
            self._policy.provider_priorities.items(),
            key=lambda x: (x[1], x[0]),
        )
        for provider_name, _priority in sorted_providers:
            if self._is_provider_available(provider_name):
                return provider_name
        return None

    def _get_model_for_provider(self, provider_name: str) -> Optional[str]:
        """Get the default model for a provider."""
        if provider_name in self._registry._providers:
            provider = self._registry.get_provider(provider_name)
            return provider.model_id
        return None

    def resolve(self, request: ChatRequest) -> Tuple[Provider, RoutingDecision]:
        """Resolve a model request to a provider and explainable RoutingDecision."""
        model = request.model

        if model == "auto" or model.startswith("auto:"):
            strategy = self._resolve_strategy(model)
            decision = self.route_auto(request, strategy_override=strategy)
            provider = self._registry.get_provider(decision.selected_provider)
            return provider, decision

        decision = self.route_explicit(model, request=request)
        provider = self._registry.get_provider(decision.selected_provider)
        return provider, decision
