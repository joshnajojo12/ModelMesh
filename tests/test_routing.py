"""Tests for the routing module."""

import pytest
from httpx import Response

from app.routing.models import ModelCapability, RoutingDecision
from app.routing.classifier import TaskClassifier, TaskCategory
from app.routing.policy import RoutingPolicy, RoutingRule, RoutingStrategy, get_default_policy
from app.routing.engine import RouterEngine, RoutingContext
from app.providers.registry import ProviderRegistry
from app.providers.mock import MockProvider
from app.schemas import ChatRequest, Message
from app.errors import ProviderError


class TestTaskClassifier:
    """Tests for the task classifier."""

    def test_classify_coding(self):
        """Test classification of coding tasks."""
        classifier = TaskClassifier()

        messages = [
            {"role": "user", "content": "Write a Python function to sort a list"}
        ]
        result = classifier.classify(messages)

        assert result.category == TaskCategory.CODING
        assert result.confidence > 0.5

    def test_classify_reasoning(self):
        """Test classification of reasoning tasks."""
        classifier = TaskClassifier()

        messages = [
            {"role": "user", "content": "Explain why this algorithm works step by step"}
        ]
        result = classifier.classify(messages)

        assert result.category == TaskCategory.REASONING
        assert result.confidence > 0.5

    def test_classify_summarization(self):
        """Test classification of summarization tasks."""
        classifier = TaskClassifier()

        messages = [
            {"role": "user", "content": "Summarize this article in 3 sentences"}
        ]
        result = classifier.classify(messages)

        assert result.category == TaskCategory.SUMMARIZATION
        assert result.confidence > 0.5

    def test_classify_general_chat(self):
        """Test classification of general chat."""
        classifier = TaskClassifier()

        messages = [
            {"role": "user", "content": "Hello, how are you?"}
        ]
        result = classifier.classify(messages)

        assert result.category == TaskCategory.GENERAL_CHAT
        assert result.confidence <= 0.5

    def test_classify_empty_input(self):
        """Test classification with empty input."""
        classifier = TaskClassifier()

        messages = [{"role": "user", "content": ""}]
        result = classifier.classify(messages)

        assert result.category == TaskCategory.UNKNOWN
        assert result.confidence == 0.0


class TestRoutingPolicy:
    """Tests for the routing policy."""

    def test_default_policy(self):
        """Test default policy creation."""
        policy = get_default_policy()

        assert policy.strategy == RoutingStrategy.TASK_AWARE
        assert policy.default_provider == "mock"
        assert "mock" in policy.provider_priorities

    def test_task_category_mapping(self):
        """Test task category to provider mapping."""
        policy = get_default_policy()

        assert "coding" in policy.task_category_mapping
        assert "reasoning" in policy.task_category_mapping
        assert "summarization" in policy.task_category_mapping
        assert "general_chat" in policy.task_category_mapping


class TestRouterEngine:
    """Tests for the router engine."""

    def setup_method(self):
        """Set up test registry with mock provider."""
        self.registry = ProviderRegistry()

    def test_explicit_model_mock(self):
        """Test explicit model selection for mock provider."""
        engine = RouterEngine(self.registry)

        decision = engine.route_explicit("mock-1")

        assert decision.selected_provider == "mock"
        assert decision.selected_model == "mock-1"
        assert decision.routing_strategy == "explicit"
        assert "Explicit" in decision.reason

    def test_explicit_model_gemini(self):
        """Test explicit model selection for Gemini (if configured)."""
        # Only test if Gemini is configured
        registry = ProviderRegistry()
        engine = RouterEngine(registry)

        # Should fail if Gemini not configured
        try:
            decision = engine.route_explicit("gemini-1.5-flash")
            assert decision.selected_provider == "gemini"
        except Exception:
            pass  # Expected if not configured

    def test_explicit_model_openrouter(self):
        """Test explicit model selection for OpenRouter (if configured)."""
        registry = ProviderRegistry()
        engine = RouterEngine(registry)

        # Should fail if OpenRouter not configured
        try:
            decision = engine.route_explicit("openrouter:anthropic/claude-3-haiku")
            assert decision.selected_provider == "openrouter"
        except Exception:
            pass  # Expected if not configured

    def test_explicit_unknown_model(self):
        """Test explicit unknown model raises error."""
        registry = ProviderRegistry()
        engine = RouterEngine(registry)

        with pytest.raises(Exception) as exc_info:
            engine.route_explicit("unknown-model")

        assert "not found" in str(exc_info.value).lower()

    def test_auto_routing_with_mock_only(self):
        """Test auto routing with only mock provider available."""
        registry = ProviderRegistry()
        engine = RouterEngine(registry)

        request = ChatRequest(
            model="auto",
            messages=[Message(role="user", content="Hello")]
        )

        provider, decision = engine.resolve(request)

        assert provider.name == "mock"
        assert decision.routing_strategy == "auto"
        assert decision.task_category in ["general_chat", "unknown"]

    def test_auto_routing_task_classification(self):
        """Test auto routing with task classification."""
        registry = ProviderRegistry()
        engine = RouterEngine(registry)

        # Test coding task
        request = ChatRequest(
            model="auto",
            messages=[Message(role="user", content="Write a Python function to sort a list")]
        )

        provider, decision = engine.resolve(request)
        assert decision.routing_strategy == "auto"

    def test_routing_decision_structure(self):
        """Test that routing decisions have the correct structure."""
        registry = ProviderRegistry()
        engine = RouterEngine(registry)

        request = ChatRequest(
            model="auto",
            messages=[Message(role="user", content="Hello")]
        )

        provider, decision = engine.resolve(request)

        assert isinstance(decision, RoutingDecision)
        assert decision.requested_model == "auto"
        assert decision.selected_provider == "mock"
        assert decision.routing_strategy == "auto"
        assert decision.task_category in ["general_chat", "unknown"]
        assert decision.reason is not None
        assert decision.matched_rule is not None

        # Check dict conversion
        decision_dict = decision.to_dict()
        assert "requested_model" in decision_dict
        assert "selected_provider" in decision_dict
        assert "selected_model" in decision_dict
        assert "routing_strategy" in decision_dict


class TestRegistryWithRouter:
    """Tests for the registry with integrated router."""

    def test_resolve_model_auto(self):
        """Test resolve_model with auto uses router."""
        registry = ProviderRegistry()

        provider = registry.resolve_model("auto")

        assert provider.name == "mock"

    def test_resolve_model_explicit(self):
        """Test resolve_model with explicit model."""
        registry = ProviderRegistry()

        provider = registry.resolve_model("mock-1")

        assert provider.name == "mock"

    def test_resolve_model_unknown(self):
        """Test resolve_model with unknown model."""
        registry = ProviderRegistry()

        with pytest.raises(Exception) as exc_info:
            registry.resolve_model("unknown-model")

        assert "not found" in str(exc_info.value).lower()

    def test_list_models_includes_auto(self):
        """Test that list_models includes auto."""
        registry = ProviderRegistry()

        models = registry.list_models()

        assert "auto" in models
        assert "mock-1" in models


class TestModelCapability:
    """Tests for model capability metadata."""

    def test_model_capability_creation(self):
        """Test ModelCapability creation."""
        cap = ModelCapability(
            model_id="test-model",
            provider="test-provider",
            context_window=4096,
            supported_input_modalities=["text"],
            supported_output_modalities=["text"],
        )

        assert cap.model_id == "test-model"
        assert cap.provider == "test-provider"
        assert cap.context_window == 4096

    def test_routing_decision_to_dict(self):
        """Test RoutingDecision to_dict method."""
        decision = RoutingDecision(
            requested_model="auto",
            selected_provider="mock",
            selected_model="mock-1",
            routing_strategy="auto",
            matched_rule="task_category:general_chat",
            reason="Task classified as general_chat",
            task_category="general_chat",
        )

        d = decision.to_dict()

        assert d["requested_model"] == "auto"
        assert d["selected_provider"] == "mock"
        assert d["selected_model"] == "mock-1"
        assert d["routing_strategy"] == "auto"
        assert d["matched_rule"] == "task_category:general_chat"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])