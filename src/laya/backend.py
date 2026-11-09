"""LayaDecisionBackend: local ModernBERT inference implementing DecisionBackend."""

from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from jev.base import DecisionBackend
from jev.models import DecisionRequest, DecisionResult
from laya.model import LayaTriageModel
from laya.tokenization import serialize_request


class LayaDecisionBackend(DecisionBackend):
    """Local ModernBERT-based decision backend with calibrated probabilities."""

    def __init__(
        self,
        checkpoint_path: str | None = None,
        device: str = "auto",
        max_seq_len: int = 512,
        compile: bool = False,
    ) -> None:
        self._checkpoint = checkpoint_path or os.environ.get(
            "LAYA_CHECKPOINT", "checkpoints/laya/best"
        )
        self._device_name = device
        self._max_seq_len = max_seq_len
        self._compile = compile
        self._model: LayaTriageModel | None = None
        self._tokenizer: AutoTokenizer | None = None
        self._device: torch.device | None = None

    def _load(self) -> None:
        if self._model is not None:
            return

        if self._device_name == "auto":
            if torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = torch.device("mps")
            else:
                self._device = torch.device("cpu")
        else:
            self._device = torch.device(self._device_name)

        self._model = LayaTriageModel.from_pretrained(self._checkpoint, device=str(self._device))
        self._model.eval()
        if self._compile and self._device.type in ("cuda", "cpu"):
            self._model = torch.compile(self._model)
        self._tokenizer = self._model.get_tokenizer()

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(self, requests: list[DecisionRequest]) -> list[DecisionResult]:
        self._load()
        assert self._model is not None and self._tokenizer is not None and self._device is not None

        t0 = time.perf_counter()

        texts = [serialize_request(r) for r in requests]
        enc = self._tokenizer(
            texts,
            max_length=self._max_seq_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].to(self._device)
        attention_mask = enc["attention_mask"].to(self._device)
        question_types = [r.question_type for r in requests]

        num_options = []
        for r in requests:
            if r.question_type == "multiple_choice" and r.options:
                num_options.append(len(r.options))
            elif r.question_type == "rating":
                num_options.append((r.rating_max or 5) - (r.rating_min or 1) + 1)
            elif r.question_type == "yes_no":
                num_options.append(2)
            else:
                num_options.append(self._model.max_mc_options)

        opts_mask = torch.zeros(len(requests), self._model.max_mc_options, dtype=torch.bool, device=self._device)
        for i, n in enumerate(num_options):
            opts_mask[i, :n] = True

        with torch.no_grad():
            outputs = self._model(input_ids, attention_mask, question_types, opts_mask)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        per_request_ms = elapsed_ms / max(len(requests), 1)

        results: list[DecisionResult | None] = [None] * len(requests)

        for head, logits_key, idx_key in [
            ("mc", "mc_logits", "mc_idx"),
            ("rating", "rating_logits", "rating_idx"),
            ("yn", "yn_logits", "yn_idx"),
        ]:
            idx = outputs[idx_key]
            if len(idx) == 0 or logits_key not in outputs:
                continue
            logits = outputs[logits_key]
            probs = F.softmax(logits, dim=-1)

            for i, global_i in enumerate(idx.tolist()):
                req = requests[global_i]
                prob_vec = probs[i].cpu().tolist()

                if req.question_type == "multiple_choice" and req.options:
                    labels = [o.label for o in req.options]
                elif req.question_type == "rating":
                    lo = req.rating_min or 1
                    hi = req.rating_max or 5
                    labels = [str(v) for v in range(lo, hi + 1)]
                elif req.question_type == "yes_no":
                    labels = ["yes", "no"]
                else:
                    labels = [f"opt_{j}" for j in range(len(prob_vec))]

                prob_dict = {lbl: round(prob_vec[j], 4) for j, lbl in enumerate(labels) if j < len(prob_vec)}
                chosen = max(prob_dict, key=prob_dict.get)  # type: ignore[arg-type]

                results[global_i] = DecisionResult(
                    question_id=req.question_id,
                    chosen=chosen,
                    probabilities=prob_dict,
                    latency_ms=round(per_request_ms, 2),
                )

        return [r for r in results if r is not None]

    @property
    def provider_name(self) -> str:
        return "laya"
