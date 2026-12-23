"""Model capability metadata and explainable routing decisions."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ModelCapability:
    """Normalized representation of a model's capabilities for routing decisions."""

    model_id: str
    provider: str
    context_window: Optional[int] = None
    supported_input_modalities: List[str] = field(default_factory=list)
    supported_output_modalities: List[str] = field(default_factory=list)
    supported_parameters: List[str] = field(default_factory=list)
    supports_streaming: bool = True
    task_suitability: dict = field(default_factory=dict)
    is_available: bool = True
    source: str = "configured"  # "configured" or "catalogue"


@dataclass
class RoutingDecision:
    """Structured routing decision explaining how a model was selected."""

    requested_model: str
    selected_provider: str
    selected_model: str
    routing_strategy: str  # "explicit" or "auto"
    strategy: Optional[str] = None  # Resolved strategy ("cheapest", "fastest", "task_aware", etc.)
    matched_rule: Optional[str] = None
    reason: Optional[str] = None
    task_category: Optional[str] = None
    score_breakdown: List[Dict[str, Any]] = field(default_factory=list)
    fallback_candidates: List[Tuple[str, str]] = field(default_factory=list)
    filtered_out: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert decision to dictionary for logging/testing."""
        return {
            "requested_model": self.requested_model,
            "selected_provider": self.selected_provider,
            "selected_model": self.selected_model,
            "routing_strategy": self.routing_strategy,
            "strategy": self.strategy or self.routing_strategy,
            "matched_rule": self.matched_rule,
            "reason": self.reason,
            "task_category": self.task_category,
            "score_breakdown": self.score_breakdown,
            "fallback_candidates": [list(item) for item in self.fallback_candidates],
            "filtered_out": self.filtered_out,
        }
