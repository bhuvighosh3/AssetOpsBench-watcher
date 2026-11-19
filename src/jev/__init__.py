"""Typed decision backends for the Watcher agent.

Jev, Laya, and Kev are typed decision models that answer multiple-choice,
rating, and yes/no questions with calibrated probabilities.  Unlike LLMs,
they operate on structured question schemas rather than free-form prompts.

The :class:`DecisionBackend` ABC mirrors the shape of :class:`llm.LLMBackend`
but exposes ``decide`` / ``decide_batch`` instead of ``generate``.
"""

from .base import DecisionBackend
from .factory import make_decision_backend
from .strands_backend import StrandsDeciderBackend
from .kev_backend import KevDecisionBackend
from .models import (
    ChoiceOption,
    DecisionRequest,
    DecisionResult,
    TriageBatch,
    TriageVerdict,
)

__all__ = [
    "ChoiceOption",
    "DecisionBackend",
    "DecisionRequest",
    "DecisionResult",
    "FewShotBackend",
    "FewShotRetriever",
    "StrandsDeciderBackend",
    "KevDecisionBackend",
    "TriageBatch",
    "TriageVerdict",
    "make_decision_backend",
]
