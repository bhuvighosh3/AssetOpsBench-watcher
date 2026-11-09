"""Mock decision backend for testing and offline benchmark runs."""

from __future__ import annotations

from .base import DecisionBackend
from .models import DecisionRequest, DecisionResult


# Default responses keyed by question_type.
_DEFAULTS: dict[str, tuple[str, dict[str, float]]] = {
    "multiple_choice": ("keep_watching", {"keep_watching": 0.45, "ignore": 0.30, "wake_investigator": 0.20, "alert_human": 0.05}),
    "rating": ("3", {"1": 0.05, "2": 0.15, "3": 0.50, "4": 0.25, "5": 0.05}),
    "yes_no": ("no", {"yes": 0.25, "no": 0.75}),
}


class MockDecisionBackend(DecisionBackend):
    """Returns deterministic answers from a fixture dict.

    Pass ``fixtures`` as ``{question_id: (chosen, probabilities)}``
    to override specific questions.  Un-overridden questions get a
    type-based default.
    """

    def __init__(
        self,
        fixtures: dict[str, tuple[str, dict[str, float]]] | None = None,
    ) -> None:
        self._fixtures = fixtures or {}

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        if request.question_id in self._fixtures:
            chosen, probs = self._fixtures[request.question_id]
        else:
            chosen, probs = _DEFAULTS.get(
                request.question_type, ("unknown", {})
            )

        return DecisionResult(
            question_id=request.question_id,
            chosen=chosen,
            probabilities=probs,
            latency_ms=0.1,
        )

    @property
    def provider_name(self) -> str:
        return "mock"
