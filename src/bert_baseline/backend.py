"""PlainBertDecisionBackend: the plain ModernBERT baseline as a Watcher backend."""

from __future__ import annotations

import os
import time

import torch

from bert_baseline import HEADS
from bert_baseline.data import serialize_context
from bert_baseline.model import PlainBertClassifier
from jev.base import DecisionBackend
from jev.models import DecisionRequest, DecisionResult


def head_for(question_id: str) -> str:
    """Map a question id (``"action"`` or ``"ALR-CH6-001_action"``) to a head."""
    for h in sorted(HEADS, key=len, reverse=True):
        if question_id == h or question_id.endswith("_" + h):
            return h
    raise ValueError(f"cannot map question {question_id!r} to a head; expected one of {HEADS}")


def _request_labels(req: DecisionRequest) -> list[str]:
    if req.question_type == "multiple_choice" and req.options:
        return [o.label for o in req.options]
    if req.question_type == "rating":
        return [str(i) for i in range((req.rating_min or 1), (req.rating_max or 5) + 1)]
    return ["yes", "no"]


class PlainBertDecisionBackend(DecisionBackend):
    """Answers all six questions for an alarm from one forward pass.

    The model only ever sees the alarm context.  Its fixed-label output is then
    restricted to the options the request offers (e.g. the failure modes for
    this equipment class) and renormalised.  Options the model has no label
    for get zero probability.
    """

    def __init__(
        self,
        checkpoint_path: str | None = None,
        device: str = "auto",
        max_len: int = 256,
        input_format: str | None = None,
        use_temperature: bool = True,
    ) -> None:
        self._ckpt = checkpoint_path or os.environ.get(
            "BERT_CHECKPOINT", "checkpoints/bert_baseline/laya/best"
        )
        self._device_name = device
        self._max_len = max_len
        self._input_format = input_format
        self._use_temp = use_temperature
        self._model: PlainBertClassifier | None = None
        self._tok = None

    def _load(self) -> None:
        if self._model is not None:
            return
        if self._device_name == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            dev = self._device_name
        self._device = torch.device(dev)
        self._model = PlainBertClassifier.from_pretrained(self._ckpt, device=dev).eval()
        self._tok = self._model.get_tokenizer()
        if self._input_format is None:
            self._input_format = self._model.config.get("input_format", "laya")  # type: ignore[attr-defined]

    @torch.no_grad()
    def predict_contexts(self, contexts: list[dict]) -> list[dict[str, dict[str, float]]]:
        """Full fixed-vocabulary distributions for each context (used by the eval)."""
        self._load()
        assert self._model is not None
        texts = [serialize_context(c, self._input_format or "laya") for c in contexts]
        enc = self._tok(texts, max_length=self._max_len, truncation=True, padding=True, return_tensors="pt")
        out = self._model(enc["input_ids"].to(self._device), enc["attention_mask"].to(self._device))
        dists: list[dict[str, dict[str, float]]] = [{} for _ in contexts]
        for h in HEADS:
            logits = out[h].float()
            if self._use_temp:
                logits = logits / self._model.temperature(h)
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for i, row in enumerate(probs):
                dists[i][h] = dict(zip(self._model.vocab[h], row))
        return dists

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(self, requests: list[DecisionRequest]) -> list[DecisionResult]:
        if not requests:
            return []
        t0 = time.perf_counter()
        # All Watcher requests for one alarm share a context: one forward pass.
        dist = self.predict_contexts([requests[0].context])[0]
        per_q_ms = (time.perf_counter() - t0) * 1000 / len(requests)

        results = []
        for req in requests:
            head = head_for(req.question_id)
            labels = _request_labels(req)
            raw = {lbl: dist[head].get(lbl, 0.0) for lbl in labels}
            z = sum(raw.values())
            probs = {k: (v / z if z > 0 else 1.0 / len(labels)) for k, v in raw.items()}
            chosen = max(probs, key=probs.get)  # type: ignore[arg-type]
            results.append(DecisionResult(
                question_id=req.question_id,
                chosen=chosen,
                probabilities={k: round(v, 6) for k, v in probs.items()},
                latency_ms=round(per_q_ms, 3),
            ))
        return results

    @property
    def provider_name(self) -> str:
        return "bert"
