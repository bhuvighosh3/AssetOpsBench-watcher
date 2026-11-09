"""Factory for decision backends."""

from __future__ import annotations

from .base import DecisionBackend


def _wrap_fewshot(inner: DecisionBackend, max_examples: int = 3) -> DecisionBackend:
    from .few_shot import FewShotBackend

    return FewShotBackend(inner, max_examples=max_examples)


def make_decision_backend(provider: str = "jev") -> DecisionBackend:
    """Create a decision backend by provider name.

    Supported providers:
        ``"jev"``          — TypeSafe API (zero-shot)
        ``"jev-fewshot"``  — TypeSafe API with retrieved examples
        ``"mock"``         — deterministic fixtures
        ``"laya"``         — fine-tuned ModernBERT
        ``"laya-fewshot"`` — fine-tuned ModernBERT with retrieved examples
    """
    if provider == "jev":
        from .client import JevClient

        return JevClient()
    if provider == "jev-fewshot":
        from .client import JevClient

        return _wrap_fewshot(JevClient())
    if provider == "mock":
        from .mock import MockDecisionBackend

        return MockDecisionBackend()
    if provider == "laya":
        from laya.backend import LayaDecisionBackend

        return LayaDecisionBackend()
    if provider == "laya-fewshot":
        from laya.backend import LayaDecisionBackend

        return _wrap_fewshot(LayaDecisionBackend())
    raise ValueError(
        f"unknown decision provider {provider!r}; "
        f"expected jev, jev-fewshot, mock, laya, laya-fewshot"
    )
