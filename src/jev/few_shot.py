"""Few-shot wrapper that enriches requests with retrieved examples."""

from __future__ import annotations

from .base import DecisionBackend
from .models import DecisionRequest, DecisionResult
from .retriever import FewShotRetriever, inject_few_shot


class FewShotBackend(DecisionBackend):
    """Wraps any DecisionBackend, injecting few-shot examples into context."""

    def __init__(
        self,
        inner: DecisionBackend,
        retriever: FewShotRetriever | None = None,
        max_examples: int = 3,
    ) -> None:
        self._inner = inner
        self._retriever = retriever or FewShotRetriever(max_examples=max_examples)
        self._max_examples = max_examples

    def _enrich(self, request: DecisionRequest) -> DecisionRequest:
        examples = self._retriever.retrieve(
            question_type=request.question_type,
            context=request.context,
        )
        if not examples:
            return request
        new_ctx = inject_few_shot(request.context, examples)
        return request.model_copy(update={"context": new_ctx})

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return await self._inner.decide(self._enrich(request))

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        enriched = [self._enrich(r) for r in requests]
        return await self._inner.decide_batch(enriched)

    @property
    def provider_name(self) -> str:
        return f"{self._inner.provider_name}-fewshot"

    async def close(self) -> None:
        await self._inner.close()
