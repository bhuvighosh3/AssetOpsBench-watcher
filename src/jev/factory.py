"""Factory for decision backends."""

from __future__ import annotations

from .base import DecisionBackend


def _wrap_fewshot(inner: DecisionBackend, max_examples: int = 3) -> DecisionBackend:
    from .few_shot import FewShotBackend

    return FewShotBackend(inner, max_examples=max_examples)


def make_decision_backend(provider: str = "jev") -> DecisionBackend:
    """Create a decision backend by provider name.

    Supported providers:
        ``"jev"``              — TypeSafe System One API (zero-shot)
        ``"jev-fewshot"``      — System One with retrieved training examples
        ``"jev-stateful"``     — System One with persistent decision memory
        ``"mock"``             — deterministic fixtures
        ``"laya"``             — fine-tuned ModernBERT
        ``"laya-fewshot"``     — fine-tuned ModernBERT with retrieved examples
        ``"strands"``          — Strands Decider (self-hosted, open source)
        ``"strands-fewshot"``  — Strands Decider with retrieved examples
        ``"strands-stateful"`` — Strands Decider with persistent decision memory
        ``"kev"``              — Kev (self-hosted, open source)
    """
    if provider == "jev":
        from .client import JevClient

        return JevClient()
    if provider == "jev-fewshot":
        from .client import JevClient

        return _wrap_fewshot(JevClient())
    if provider == "jev-stateful":
        from .client import JevClient

        return JevClient(stateful=True)
    if provider == "mock":
        from .mock import MockDecisionBackend

        return MockDecisionBackend()
    if provider == "laya":
        from laya.backend import LayaDecisionBackend

        return LayaDecisionBackend()
    if provider == "laya-fewshot":
        from laya.backend import LayaDecisionBackend

        return _wrap_fewshot(LayaDecisionBackend())
    if provider == "strands":
        from .strands_backend import StrandsDeciderBackend

        return StrandsDeciderBackend()
    if provider == "strands-fewshot":
        from .strands_backend import StrandsDeciderBackend

        return _wrap_fewshot(StrandsDeciderBackend())
    if provider == "strands-stateful":
        from .strands_backend import StrandsDeciderBackend

        return StrandsDeciderBackend(stateful=True)
    if provider == "kev":
        from .kev_backend import KevDecisionBackend

        return KevDecisionBackend()
    raise ValueError(
        f"unknown decision provider {provider!r}; "
        f"expected jev, jev-fewshot, jev-stateful, mock, laya, laya-fewshot, "
        f"strands, strands-fewshot, strands-stateful, kev"
    )
