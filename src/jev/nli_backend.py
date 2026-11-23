"""Zero-shot NLI classifier (cross-encoder) as a typed decision model.

Every (question, option) pair is turned into a natural-language *hypothesis*
and scored against the alarm state (the *premise*) by an NLI model trained
for zero-shot classification (default ``MoritzLaurer/ModernBERT-large-
zeroshot-v2.0``, 8k-token context).

* Multiple choice / rating: the entailment logit of each option's hypothesis
  is softmaxed across options.
* Yes / no: a single affirmative hypothesis is scored and
  ``P(yes) = softmax(entail, not_entail)[0]``.

Options are scored independently, so there is no option-order bias.  All
(premise, hypothesis) pairs of a batch of requests are scored together in
chunked forward passes.

Env vars:
    ``NLI_MODEL``   HF model id (default ModernBERT-large-zeroshot-v2.0)
    ``NLI_DEVICE``  ``cuda`` / ``mps`` / ``cpu`` (auto by default)
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Callable, Sequence

from .base import DecisionBackend
from .models import DecisionRequest, DecisionResult
from .qwen_backend import QwenDecisionBackend, _normalise

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "MoritzLaurer/ModernBERT-large-zeroshot-v2.0"
FALLBACK_MODEL = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"

#: scorer(premise, hypotheses) -> [(entail_logit, not_entail_logit), ...]
NLIScorer = Callable[[str, Sequence[str]], list[tuple[float, float]]]

YES_NO_HYPOTHESES = {
    "covered_by_wo": "This alarm is already covered by an open work order.",
    "same_root_cause": (
        "This alarm shares a root cause with another active alarm on the same equipment."
    ),
}


# ---------------------------------------------------------------------------
# HF scorer — the only part that touches torch.  Tests inject a stub.
# ---------------------------------------------------------------------------


def _entailment_index(id2label: dict[int, str]) -> int:
    for i, lab in id2label.items():
        low = str(lab).lower()
        if "entail" in low and "not" not in low and "non" not in low:
            return int(i)
    raise ValueError(f"no entailment label in id2label={id2label!r}")


class HFNLIScorer:
    """Hugging Face sequence-classification NLI scorer."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        dtype: str | None = None,
        chunk_size: int = 8,
        max_length: int | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if device is None:
            device = os.environ.get("NLI_DEVICE")
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        if dtype is None:
            dtype = "float32" if device == "cpu" else "bfloat16"
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=getattr(torch, dtype)
        ).to(device)
        self.model.eval()
        self.chunk_size = chunk_size
        # Trust the model's position budget (8192 for ModernBERT); the
        # tokenizer config of the zeroshot checkpoints still says 512.
        model_max = getattr(self.model.config, "max_position_embeddings", 512) or 512
        self.max_length = max_length or model_max
        self.tok.model_max_length = self.max_length
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.entail_idx = _entailment_index(id2label)
        self.other_idx = [i for i in id2label if i != self.entail_idx]
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def __call__(
        self, premise: str, hypotheses: Sequence[str]
    ) -> list[tuple[float, float]]:
        torch = self.torch
        out: list[tuple[float, float]] = []
        with torch.inference_mode():
            for start in range(0, len(hypotheses), self.chunk_size):
                chunk = list(hypotheses[start : start + self.chunk_size])
                enc = self.tok(
                    [premise] * len(chunk),
                    chunk,
                    truncation="only_first",
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits.float()
                ent = logits[:, self.entail_idx]
                # 3-way models: collapse neutral + contradiction into "not entailed".
                rest = torch.logsumexp(logits[:, self.other_idx], dim=-1)
                out.extend(zip(ent.tolist(), rest.tolist()))
        return out


# ---------------------------------------------------------------------------
# Hypothesis construction
# ---------------------------------------------------------------------------

_AUX = {
    "is": "is", "are": "are", "was": "was", "were": "were", "has": "has",
    "have": "has", "can": "can", "could": "could", "should": "should",
    "will": "will", "would": "would", "must": "must",
}


def _third_person(verb: str) -> str:
    if verb == "have":
        return "has"
    if verb.endswith(("ss", "sh", "ch", "x", "z", "o")):
        return verb + "es"
    if verb.endswith("s"):
        return verb
    if verb.endswith("y") and len(verb) > 1 and verb[-2] not in "aeiou":
        return verb[:-1] + "ies"
    return verb + "s"


def question_to_statement(question: str) -> str:
    """Best-effort affirmative statement from a yes/no question."""
    q = question.strip().rstrip("?").strip()
    m = re.match(r"^(\w+)\s+(this|the|that|there)\s+(.*)$", q, re.I)
    if m:
        aux, det, rest = m.group(1).lower(), m.group(2).lower(), m.group(3)
        if det == "there" and aux in _AUX:
            return f"There {_AUX[aux]} {rest}."
        words = rest.split(" ", 1)
        if aux in _AUX and len(words) == 2:
            return f"{det.capitalize()} {words[0]} {_AUX[aux]} {words[1]}."
        if aux in ("does", "do", "did") and len(words) == 2:
            noun, tail = words
            parts = tail.split(" ", 1)
            verb = parts[0] if aux == "did" else _third_person(parts[0])
            tail = verb + (" " + parts[1] if len(parts) > 1 else "")
            return f"{det.capitalize()} {noun} {tail}."
    return f'The answer to the question "{q}?" is yes.'


def _rating_parts(label: str, desc: str | None) -> tuple[str, str | None]:
    parts = str(label).split(None, 1)
    word = parts[1] if len(parts) > 1 else None
    if desc and desc.lower() != str(label).lower():
        word = f"{word}, {desc}" if word else desc
    return parts[0], word


class NLIDecisionBackend(DecisionBackend):
    """Typed decisions from a zero-shot NLI cross-encoder.

    Args:
        model: HF model id.  Defaults to ``$NLI_MODEL`` or ModernBERT-large
            zeroshot v2.0 (falls back to DeBERTa-v3-large if it cannot load).
        yes_threshold: P(yes) needed to answer "yes".
        score_mode: ``"entail"`` (softmax of entailment logits across options)
            or ``"margin"`` (softmax of entail - not_entail).
        scorer: inject an :data:`NLIScorer` callable (tests / custom runtimes).
        chunk_size: pairs per forward pass.
        max_length: token budget for premise + hypothesis (default: model max).

    Extra keyword args (``n_permutations``, ``calibrate`` ...) are accepted and
    ignored so this class can be swapped in wherever QwenDecisionBackend is.
    """

    def __init__(
        self,
        model: str | None = None,
        yes_threshold: float = 0.5,
        score_mode: str = "entail",
        scorer: NLIScorer | None = None,
        device: str | None = None,
        dtype: str | None = None,
        chunk_size: int = 8,
        max_length: int | None = None,
        **_ignored: Any,
    ) -> None:
        if score_mode not in ("entail", "margin"):
            raise ValueError(f"score_mode must be 'entail' or 'margin', got {score_mode!r}")
        self.model_name = model or os.environ.get("NLI_MODEL", DEFAULT_MODEL)
        self.yes_threshold = yes_threshold
        self.score_mode = score_mode
        self._scorer = scorer
        self._device = device
        self._dtype = dtype
        self._chunk_size = chunk_size
        self._max_length = max_length
        self._state_builder = None

    # -- lazy init ---------------------------------------------------------

    @property
    def scorer(self) -> NLIScorer:
        if self._scorer is None:
            kw = dict(device=self._device, dtype=self._dtype,
                      chunk_size=self._chunk_size, max_length=self._max_length)
            try:
                self._scorer = HFNLIScorer(self.model_name, **kw)
            except Exception as exc:
                if self.model_name != DEFAULT_MODEL:
                    raise
                logger.warning("could not load %s (%s); falling back to %s",
                               self.model_name, exc, FALLBACK_MODEL)
                self.model_name = FALLBACK_MODEL
                self._scorer = HFNLIScorer(self.model_name, **kw)
        return self._scorer

    def _build_state(self, request: DecisionRequest) -> str:
        """Premise: benchmark state if given, else the Strands state engineering."""
        if "benchmark_state" in request.context:
            return request.context["benchmark_state"]
        if self._state_builder is None:
            from .strands_backend import StrandsDeciderBackend

            self._state_builder = StrandsDeciderBackend()._build_state
        return self._state_builder(request)

    _options = staticmethod(QwenDecisionBackend._options)

    # -- hypotheses --------------------------------------------------------

    def hypotheses(self, request: DecisionRequest) -> list[str]:
        """One hypothesis per option (a single one for yes/no questions)."""
        qid = request.question_id
        if request.question_type == "yes_no":
            custom = request.context.get("nli_hypothesis")
            if custom:
                return [custom]
            return [YES_NO_HYPOTHESES.get(qid) or question_to_statement(request.question_text)]

        opts = self._options(request)
        if request.question_type == "rating":
            hi = request.rating_max or max(
                (int(p[0]) for p in (str(l).split() for l, _ in opts) if p and p[0].isdigit()),
                default=5,
            )
            out = []
            for label, desc in opts:
                n, word = _rating_parts(label, desc)
                out.append(f"The urgency of this alarm is {n} out of {hi}"
                           + (f" ({word})." if word else "."))
            return out

        out = []
        for label, desc in opts:
            has_desc = bool(desc) and desc.lower() != label.lower()
            if qid == "action":
                text = f"The correct triage action for this alarm is to {label.replace('_', ' ')}."
            elif qid == "failure_mode":
                text = f"The most likely failure mode is {label}" + (f" ({desc})." if has_desc else ".")
            elif qid == "failure_code":
                text = f"The fault is {label}: {desc}." if has_desc else f"The fault is {label}."
            else:
                q = request.question_text.strip()
                ans = label.replace("_", " ") + (f": {desc}" if has_desc else "")
                text = f'The answer to the question "{q}" is {ans}.'
            out.append(text)
        return out

    # -- DecisionBackend interface -----------------------------------------

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        if not requests:
            return []
        scorer = self.scorer

        # Group every (premise, hypothesis) pair by premise so requests that
        # share an alarm state are scored in one chunked batch.
        groups: dict[str, list[tuple[int, str]]] = {}
        for ri, req in enumerate(requests):
            premise = self._build_state(req)
            for h in self.hypotheses(req):
                groups.setdefault(premise, []).append((ri, h))

        per_req: list[list[tuple[float, float]]] = [[] for _ in requests]
        t0 = time.perf_counter()
        for premise, pairs in groups.items():
            scores = scorer(premise, [h for _, h in pairs])
            if len(scores) != len(pairs):
                raise RuntimeError(f"scorer returned {len(scores)} scores for {len(pairs)} pairs")
            for (ri, _), s in zip(pairs, scores):
                per_req[ri].append((float(s[0]), float(s[1])))
        latency_ms = (time.perf_counter() - t0) * 1000

        results = []
        for ri, req in enumerate(requests):
            scores = per_req[ri]
            if req.question_type == "yes_no":
                p_yes = _normalise(list(scores[0]))[0]
                dist = {"yes": round(p_yes, 4), "no": round(1.0 - p_yes, 4)}
                chosen = "yes" if p_yes >= self.yes_threshold else "no"
            else:
                labels = [lab for lab, _ in self._options(req)]
                logits = [e - n if self.score_mode == "margin" else e for e, n in scores]
                probs = _normalise(logits)
                dist = {lab: round(p, 4) for lab, p in zip(labels, probs)}
                chosen = labels[max(range(len(probs)), key=probs.__getitem__)]
            results.append(
                DecisionResult(
                    question_id=req.question_id,
                    chosen=chosen,
                    probabilities=dist,
                    latency_ms=latency_ms / len(requests),
                )
            )
        return results

    @property
    def provider_name(self) -> str:
        return f"nli[{self.model_name.split('/')[-1]}]"

    async def close(self) -> None:
        return None
