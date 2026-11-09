"""Abstract base class for typed decision backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .models import DecisionRequest, DecisionResult


class DecisionBackend(ABC):
    """Provider-agnostic interface for typed decision models.

    Implementations: :class:`jev.client.JevClient` (TypeSafe API),
    :class:`jev.mock.MockDecisionBackend` (deterministic fixture-based).
    """

    @abstractmethod
    async def decide(self, request: DecisionRequest) -> DecisionResult:
        """Answer a single typed question."""
        ...

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        """Answer multiple questions.  Default impl calls decide() sequentially."""
        results = []
        for req in requests:
            results.append(await self.decide(req))
        return results

    @property
    def provider_name(self) -> str:
        return "unknown"
