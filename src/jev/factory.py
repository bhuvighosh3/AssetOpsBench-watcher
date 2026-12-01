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
        ``"openai"``           — OpenAI LLM, option probabilities from logprobs
        ``"openai-verbal"``    — OpenAI LLM, JSON answers + stated confidence
        ``"openai-direct"``    — OpenAI LLM, JSON answers, no confidence
        ``"openai-decisions"`` — OpenAI Decisions API (gpt-6-luna), Jev-style input
        ``"openai-decisions-rules"`` — same, with the Strands state + decision rules
        ``"bert"``             — plain fine-tuned ModernBERT (fixed-label heads)
        ``"qwen"``             — any HF instruct LLM (default Qwen2.5-1.5B) scored via option log-probs
        ``"qwen-fewshot"``     — qwen with retrieved examples
        ``"qwen-calibrated"``  — qwen with contextual calibration
        ``"qwen-cascade"``     — Qwen2.5-1.5B, deferring low-confidence alarms to 3B
        ``"qwen-council"``     — ensemble of Qwen2.5 0.5B/1.5B/3B
        ``"qwen-reranker"``    — Qwen3-Reranker-0.6B pointwise option scoring
        ``"nli"``              — ModernBERT-large zero-shot NLI classifier
        ``"hf:<model-id>"``    — same backend, arbitrary HF model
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
    if provider in ("openai", "openai-verbal", "openai-direct"):
        from .openai_backend import OpenAIDecisionBackend

        mode = {"openai": "logprobs", "openai-verbal": "verbal", "openai-direct": "direct"}[provider]
        return OpenAIDecisionBackend(mode=mode)
    if provider in ("openai-decisions", "openai-decisions-rules"):
        from .openai_decisions_backend import OpenAIDecisionsBackend

        style = "rules" if provider.endswith("-rules") else "jev"
        return OpenAIDecisionsBackend(input_style=style)
    if provider == "bert":
        from bert_baseline.backend import PlainBertDecisionBackend

        return PlainBertDecisionBackend()
    raise ValueError(
        f"unknown decision provider {provider!r}; "
        f"expected jev, jev-fewshot, jev-stateful, mock, laya, laya-fewshot, "
        f"strands, strands-fewshot, strands-stateful, kev, "
        f"openai, openai-verbal, openai-direct, openai-decisions, openai-decisions-rules, bert"
    )
