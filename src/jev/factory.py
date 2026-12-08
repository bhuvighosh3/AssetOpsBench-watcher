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
        ``"qwen"``             — any HF instruct LLM (default Qwen2.5-1.5B) scored via option log-probs
        ``"qwen-fewshot"``     — qwen with retrieved examples
        ``"qwen-calibrated"``  — qwen with contextual calibration
        ``"qwen-cascade"``     — Qwen2.5-1.5B, deferring low-confidence alarms to 3B
        ``"qwen-council"``     — ensemble of Qwen2.5 0.5B/1.5B/3B
        ``"qwen-reranker"``    — Qwen3-Reranker-0.6B pointwise option scoring
        ``"nli"``              — ModernBERT-large zero-shot NLI classifier
        ``"hf:<model-id>"``    — same backend, arbitrary HF model
        ``"openai"``           — OpenAI LLM, option probabilities from logprobs
        ``"openai-verbal"``    — OpenAI LLM, JSON answers + stated confidence
        ``"openai-direct"``    — OpenAI LLM, JSON answers, no confidence
        ``"openai-decisions"`` — OpenAI Decisions API (gpt-6-luna), Jev-style input
        ``"openai-decisions-rules"`` — same, with the Strands state + decision rules
        ``"bert"``             — plain fine-tuned ModernBERT (fixed-label heads)
        ``"jevos"``            — jevos: open-source CPU decision model (local /v1/systemone server)
        ``"logreg"``           — classical baseline: logistic regression per question
        ``"gboost"``           — classical baseline: gradient boosting per question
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
    if provider in ("qwen", "qwen-fewshot", "qwen-calibrated"):
        from .qwen_backend import QwenDecisionBackend

        be = QwenDecisionBackend(calibrate=provider == "qwen-calibrated")
        return _wrap_fewshot(be) if provider == "qwen-fewshot" else be
    if provider == "qwen-cascade":
        import os

        from .qwen_backend import CascadeBackend, QwenDecisionBackend

        return CascadeBackend(
            QwenDecisionBackend(model=os.environ.get("QWEN_CASCADE_SMALL", "Qwen/Qwen2.5-1.5B-Instruct")),
            QwenDecisionBackend(model=os.environ.get("QWEN_CASCADE_BIG", "Qwen/Qwen2.5-3B-Instruct")),
            tau=float(os.environ.get("QWEN_CASCADE_TAU", "0.6")),
        )
    if provider == "qwen-council":
        from .qwen_backend import CouncilBackend, QwenDecisionBackend

        return CouncilBackend([
            QwenDecisionBackend(model=m)
            for m in (
                "Qwen/Qwen2.5-0.5B-Instruct",
                "Qwen/Qwen2.5-1.5B-Instruct",
                "Qwen/Qwen2.5-3B-Instruct",
            )
        ])
    if provider == "qwen-reranker":
        from .qwen_backend import RerankerDecisionBackend

        return RerankerDecisionBackend()
    if provider == "nli":
        from .nli_backend import NLIDecisionBackend

        return NLIDecisionBackend()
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
    if provider == "jevos":
        from .jevos_backend import JevosDecisionBackend

        return JevosDecisionBackend()
    if provider in ("logreg", "gboost"):
        from classical_baseline.backend import ClassicalDecisionBackend

        return ClassicalDecisionBackend(kind=provider)
    if provider.startswith("hf:"):
        from .qwen_backend import QwenDecisionBackend

        return QwenDecisionBackend(model=provider[3:])
    raise ValueError(
        f"unknown decision provider {provider!r}; "
        f"expected jev, jev-fewshot, jev-stateful, mock, laya, laya-fewshot, "
        f"strands, strands-fewshot, strands-stateful, kev, qwen, qwen-fewshot, "
        f"qwen-calibrated, qwen-cascade, qwen-council, qwen-reranker, nli, hf:<model-id>, "
        f"openai, openai-verbal, openai-direct, openai-decisions, openai-decisions-rules, bert, jevos, logreg, gboost"
    )
