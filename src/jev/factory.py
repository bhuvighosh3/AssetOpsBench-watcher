"""Factory for decision backends."""

from __future__ import annotations

from .base import DecisionBackend


def make_decision_backend(provider: str = "jev") -> DecisionBackend:
    """Create a decision backend by provider name.

    Supported: ``"jev"`` (TypeSafe API), ``"mock"`` (deterministic fixtures).
    Extensible to ``"laya"`` and ``"kev"`` in the future.
    """
    if provider == "jev":
        from .client import JevClient

        return JevClient()
    if provider == "mock":
        from .mock import MockDecisionBackend

        return MockDecisionBackend()
    raise ValueError(f"unknown decision provider {provider!r}; expected jev, mock")
