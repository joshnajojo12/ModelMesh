"""Lightweight task classification for routing decisions."""

from enum import Enum
from dataclasses import dataclass
from typing import Optional, List
import re


class TaskCategory(Enum):
    """Supported task categories for routing."""
    GENERAL_CHAT = "general_chat"
    REASONING = "reasoning"
    CODING = "coding"
    SUMMARIZATION = "summarization"
    UNKNOWN = "unknown"


@dataclass
class ClassificationResult:
    """Result of task classification."""
    category: TaskCategory
    confidence: float  # 0.0 to 1.0
    signals: list[str]


class TaskClassifier:
    """Lightweight deterministic task classifier based on configurable rules."""

    def __init__(self):
        # Keywords for each category (lowercase)
        self._coding_keywords = [
            "code", "function", "class", "method", "variable", "algorithm",
            "debug", "error", "exception", "stack trace", "compile", "syntax",
            "python", "javascript", "typescript", "java", "c++", "rust", "go",
            "api", "endpoint", "database", "sql", "query", "schema",
            "git", "docker", "kubernetes", "aws", "azure", "gcp",
            "test", "unit test", "integration test", "mock", "fixture",
            "refactor", "optimize", "performance", "complexity", "big o",
        ]

        self._reasoning_keywords = [
            "reason", "logic", "deduce", "infer", "analyze", "evaluate",
            "compare", "contrast", "prove", "disprove", "hypothesis",
            "theorem", "proof", "argument", "premise", "conclusion",
            "critical thinking", "step by step", "think through",
            "explain why", "why does", "how does", "cause", "effect",
            "correlation", "causation", "evidence", "assumption",
        ]

        self._summarization_keywords = [
            "summarize", "summary", "tl;dr", "tldr", "brief", "concise",
            "key points", "main points", "highlights", "overview",
            "condense", "abstract", "digest", "recap", "gist",
        ]

    def classify(self, messages: list, system_prompt: str = "") -> "ClassificationResult":
        """
        Classify the task based on message content.

        Args:
            messages: List of message dicts with 'role' and 'content'
            system_prompt: Optional system prompt content

        Returns:
            ClassificationResult with category, confidence, and signals
        """
        # Combine all user messages and system prompt
        full_text = system_prompt.lower() if system_prompt else ""
        for msg in messages:
            if msg.get("role") == "user":
                full_text += " " + msg.get("content", "").lower()

        if not full_text.strip():
            return ClassificationResult(
                category=TaskCategory.UNKNOWN,
                confidence=0.0,
                signals=["empty_input"]
            )

        # Count keyword matches
        coding_matches = sum(1 for kw in self._coding_keywords if kw in full_text)
        reasoning_matches = sum(1 for kw in self._reasoning_keywords if kw in full_text)
        summarization_matches = sum(1 for kw in self._summarization_keywords if kw in full_text)

        signals = []
        max_matches = max(coding_matches, reasoning_matches, summarization_matches)

        if max_matches == 0:
            return ClassificationResult(
                category=TaskCategory.GENERAL_CHAT,
                confidence=0.3,
                signals=["no_specific_keywords"]
            )

        # Determine category and confidence - prioritize reasoning over coding when tied
        # because reasoning keywords like "step by step", "why", "explain" are more specific
        if reasoning_matches == max_matches:
            return ClassificationResult(
                category=TaskCategory.REASONING,
                confidence=min(0.5 + reasoning_matches * 0.1, 0.9),
                signals=[f"reasoning_keywords:{reasoning_matches}"]
            )
        elif coding_matches == max_matches:
            return ClassificationResult(
                category=TaskCategory.CODING,
                confidence=min(0.5 + coding_matches * 0.1, 0.9),
                signals=[f"coding_keywords:{coding_matches}"]
            )
        elif summarization_matches == max_matches:
            return ClassificationResult(
                category=TaskCategory.SUMMARIZATION,
                confidence=min(0.5 + summarization_matches * 0.1, 0.9),
                signals=[f"summarization_keywords:{summarization_matches}"]
            )

        return ClassificationResult(
            category=TaskCategory.GENERAL_CHAT,
            confidence=0.3,
            signals=["default"]
        )


# Global classifier instance
classifier = TaskClassifier()