"""Routing policy configuration and rule evaluation."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from app.config import (
    DEFAULT_PROVIDER,
    GEMINI_API_KEY,
    OPENROUTER_API_KEY,
    ROUTING_ALLOW_MOCK,
    ROUTING_DEFAULT_PROVIDER,
    ROUTING_PROVIDER_PRIORITIES,
    ROUTING_STRATEGY,
    ROUTING_TASK_MAPPING,
)


def _parse_priorities(env_value: str) -> Dict[str, int]:
    """Parse provider priorities from environment string."""
    priorities: Dict[str, int] = {}
    if not env_value:
        return priorities
    for pair in env_value.split(","):
        pair = pair.strip()
        if "=" in pair:
            key, val = pair.split("=", 1)
            priorities[key.strip()] = int(val.strip())
    return priorities


def _parse_task_mapping(env_value: str) -> Dict[str, str]:
    """Parse task category mapping from environment string."""
    mapping: Dict[str, str] = {}
    if not env_value:
        return mapping
    for pair in env_value.split(","):
        pair = pair.strip()
        if "=" in pair:
            key, val = pair.split("=", 1)
            mapping[key.strip()] = val.strip()
    return mapping


class RoutingStrategy(Enum):
    """Supported deterministic routing strategies."""

    DEFAULT = "default"
    PRIORITY = "priority"
    CAPABILITY = "capability"
    TASK_AWARE = "task_aware"
    CHEAPEST = "cheapest"
    FASTEST = "fastest"
    RELIABLE = "reliable"
    BALANCED = "balanced"


@dataclass
class RoutingRule:
    """A single routing rule."""
    name: str
    condition: str
    priority: int
    action: str
    model: Optional[str] = None
    task_categories: List[str] = field(default_factory=list)


@dataclass
class RoutingPolicy:
    """Complete routing policy configuration."""
    strategy: RoutingStrategy = RoutingStrategy.TASK_AWARE
    default_provider: str = DEFAULT_PROVIDER
    default_model: str = ""
    provider_priorities: Dict[str, int] = field(default_factory=dict)
    rules: List[RoutingRule] = field(default_factory=list)
    task_category_mapping: Dict[str, str] = field(default_factory=dict)
    allow_mock_routing: bool = ROUTING_ALLOW_MOCK


def get_default_policy() -> RoutingPolicy:
    """Get the default routing policy based on configuration."""
    priorities = _parse_priorities(ROUTING_PROVIDER_PRIORITIES)
    if not priorities:
        if OPENROUTER_API_KEY:
            priorities["openrouter"] = 10
        if GEMINI_API_KEY:
            priorities["gemini"] = 20
        priorities["mock"] = 100

    task_mapping = _parse_task_mapping(ROUTING_TASK_MAPPING)
    if not task_mapping:
        fallback_chat = (
            ROUTING_DEFAULT_PROVIDER
            if (ROUTING_DEFAULT_PROVIDER and ROUTING_DEFAULT_PROVIDER != "mock")
            else ("gemini" if GEMINI_API_KEY else ("openrouter" if OPENROUTER_API_KEY else DEFAULT_PROVIDER))
        )
        task_mapping = {
            "coding": "openrouter" if OPENROUTER_API_KEY else ("gemini" if GEMINI_API_KEY else "mock"),
            "reasoning": "openrouter" if OPENROUTER_API_KEY else ("gemini" if GEMINI_API_KEY else "mock"),
            "summarization": "gemini" if GEMINI_API_KEY else ("openrouter" if OPENROUTER_API_KEY else "mock"),
            "general_chat": fallback_chat,
        }

    return RoutingPolicy(
        strategy=RoutingStrategy(ROUTING_STRATEGY) if ROUTING_STRATEGY else RoutingStrategy.TASK_AWARE,
        default_provider=ROUTING_DEFAULT_PROVIDER if ROUTING_DEFAULT_PROVIDER else DEFAULT_PROVIDER,
        default_model="",
        provider_priorities=priorities,
        rules=[],
        task_category_mapping=task_mapping,
        allow_mock_routing=ROUTING_ALLOW_MOCK,
    )


def get_policy_from_config() -> RoutingPolicy:
    """Get routing policy from environment configuration."""
    return get_default_policy()
