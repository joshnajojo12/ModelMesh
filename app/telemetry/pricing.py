"""Configurable model pricing table and honest USD cost calculation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Dict, Optional

import app.config as config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelPrice:
    """Reference USD pricing per 1,000,000 input and output tokens."""

    input_per_1m: float
    output_per_1m: float


@dataclass(frozen=True)
class CostResult:
    """Structured cost computation result distinguishing exact, estimated, mock, and unknown states."""

    estimated_cost_usd: Optional[float]
    cost_source: str  # "calculated" | "estimated_usage" | "unknown_pricing" | "unknown_usage" | "unknown_split" | "mock_zero"


# Reference per-1M token USD pricing (overridable via MODEL_PRICING_JSON / MODEL_PRICING_FILE)
DEFAULT_MODEL_PRICING: Dict[str, ModelPrice] = {
    # Mock provider explicit $0.00 policy
    "mock": ModelPrice(0.0, 0.0),
    "mock-1": ModelPrice(0.0, 0.0),
    "mock-backup-1": ModelPrice(0.0, 0.0),
    # Google Gemini reference pricing
    "gemini-1.5-flash": ModelPrice(0.075, 0.30),
    "gemini-1.5-pro": ModelPrice(1.25, 5.00),
    "gemini-2.0-flash-exp": ModelPrice(0.10, 0.40),
    "gemini-2.0-flash-thinking-exp": ModelPrice(0.10, 0.40),
    # OpenRouter common model reference pricing (canonical unprefixed IDs; openrouter: matches automatically)
    "anthropic/claude-3-haiku": ModelPrice(0.25, 1.25),
    "anthropic/claude-3.5-sonnet": ModelPrice(3.00, 15.00),
    "openai/gpt-4o-mini": ModelPrice(0.15, 0.60),
    "openai/gpt-4o": ModelPrice(2.50, 10.00),
    "google/gemini-pro": ModelPrice(0.50, 1.50),
    "meta-llama/llama-3-70b-instruct": ModelPrice(0.59, 0.79),
    "mistralai/mixtral-8x7b-instruct": ModelPrice(0.24, 0.24),
}


def _parse_price_entries(raw_mapping: dict, target: Dict[str, ModelPrice]) -> None:
    if not isinstance(raw_mapping, dict):
        raise ValueError("Model pricing configuration must be a JSON object")
    for model_id, entry in raw_mapping.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Pricing entry for '{model_id}' must be an object")
        inp = float(entry["input_per_1m"])
        out = float(entry["output_per_1m"])
        if inp < 0 or out < 0:
            raise ValueError(f"Pricing values for '{model_id}' must be non-negative")
        target[str(model_id)] = ModelPrice(input_per_1m=inp, output_per_1m=out)


def load_pricing_table(
    pricing_json: Optional[str] = None,
    pricing_file: Optional[str] = None,
) -> Dict[str, ModelPrice]:
    """Load default model pricing merged with JSON/file overrides."""
    table = dict(DEFAULT_MODEL_PRICING)

    file_path = pricing_file if pricing_file is not None else config.MODEL_PRICING_FILE
    if file_path:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            _parse_price_entries(data, table)
        except FileNotFoundError:
            logger.warning(f"MODEL_PRICING_FILE not found: {file_path}")
        except Exception as e:
            logger.error(f"Failed to load MODEL_PRICING_FILE '{file_path}': {e}")

    raw_json = pricing_json if pricing_json is not None else config.MODEL_PRICING_JSON
    if raw_json:
        try:
            data = json.loads(raw_json)
            _parse_price_entries(data, table)
        except Exception as e:
            logger.error(f"Failed to parse MODEL_PRICING_JSON: {e}")

    return table


def lookup_model_price(
    model_id: Optional[str],
    pricing_table: Optional[Dict[str, ModelPrice]] = None,
) -> Optional[ModelPrice]:
    """Match pricing consistently across namespaced (openrouter:<id>) and unprefixed IDs."""
    if not model_id:
        return None
    table = pricing_table if pricing_table is not None else load_pricing_table()
    if model_id in table:
        return table[model_id]
    if model_id.startswith("openrouter:"):
        unprefixed = model_id[len("openrouter:"):]
        if unprefixed in table:
            return table[unprefixed]
    else:
        prefixed = f"openrouter:{model_id}"
        if prefixed in table:
            return table[prefixed]
    return None


def calculate_cost(
    model: Optional[str],
    provider: Optional[str],
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    total_tokens: Optional[int],
    usage_source: str,
    pricing_table: Optional[Dict[str, ModelPrice]] = None,
) -> CostResult:
    """
    Calculate estimated USD cost honestly:
    - MockProvider returns 0.0 with cost_source='mock_zero'.
    - Unknown models return None with cost_source='unknown_pricing' (never silently $0.00).
    - Missing usage returns None with cost_source='unknown_usage'.
    - Total tokens without an input/output split (when input != output price) returns None with 'unknown_split'.
    """
    if provider == "mock" or (model in ("mock", "mock-1", "mock-backup-1")):
        return CostResult(estimated_cost_usd=0.0, cost_source="mock_zero")

    price = lookup_model_price(model, pricing_table=pricing_table)
    if price is None:
        return CostResult(estimated_cost_usd=None, cost_source="unknown_pricing")

    if usage_source == "unknown" or (
        prompt_tokens is None and completion_tokens is None and total_tokens is None
    ):
        return CostResult(estimated_cost_usd=None, cost_source="unknown_usage")

    if prompt_tokens is not None and completion_tokens is not None:
        cost = (
            max(0, prompt_tokens) * price.input_per_1m
            + max(0, completion_tokens) * price.output_per_1m
        ) / 1_000_000.0
        cost_source = "calculated" if usage_source == "provider_reported" else "estimated_usage"
        return CostResult(estimated_cost_usd=round(cost, 8), cost_source=cost_source)

    # Provider reported only total_tokens without prompt/completion split
    if total_tokens is not None and price.input_per_1m == price.output_per_1m:
        cost = (max(0, total_tokens) * price.input_per_1m) / 1_000_000.0
        cost_source = "calculated" if usage_source == "provider_reported" else "estimated_usage"
        return CostResult(estimated_cost_usd=round(cost, 8), cost_source=cost_source)

    return CostResult(estimated_cost_usd=None, cost_source="unknown_split")
