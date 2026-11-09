"""Tier 3: Optional LLM-augmented label generation (stub).

Gated behind --llm-augment flag. Requires an LLM API key.
Not used in the default training pipeline.
"""

from __future__ import annotations

from typing import Any

from agent.watcher_agent.context import TriageContext
from jev.models import DecisionRequest, DecisionResult


async def augment_labels(
    alarm: dict[str, Any],
    ctx: TriageContext,
    pairs: list[tuple[DecisionRequest, DecisionResult]],
) -> list[tuple[DecisionRequest, DecisionResult]]:
    """Placeholder for LLM-based label augmentation.

    In a full implementation this would call an LLM via litellm to
    generate alternative labels for validation/diversity.
    """
    return pairs
