"""Qwen (and any open HF causal LM) as a typed decision model.

Instead of generating text and parsing it, this backend turns an
instruction-tuned LLM into a *pointer-style* decision model:

1. The alarm state is rendered once as a shared prompt prefix.  Its KV cache
   is computed a single time and re-used by every triage question
   (**shared-prefix KV caching**: one long forward pass + N short ones).
2. Each question is rendered as a lettered option list.  We read the
   next-token log-probabilities of the option letters (``A``, ``B``, ...),
   digits (ratings) or letters for Yes/No, and normalise them over the
   valid options only.  The result is a full probability distribution per
   question with zero decoding and zero parse failures.
3. **Permutation debiasing**: small LLMs have a strong position/letter bias
   ("always A").  Options are presented in several cyclic orders and the
   probabilities are averaged back in label space, cancelling that bias.
4. Optional **contextual calibration** (Zhao et al., 2021): the same
   question is scored against a content-free state and the prior is divided
   out, so the model's answer reflects evidence in the alarm rather than its
   default preference.

All question suffixes (6 questions x K permutations) are scored in a single
batched forward pass over the cached prefix.

Env vars:
    ``QWEN_MODEL``   HF model id (default ``Qwen/Qwen2.5-1.5B-Instruct``)
    ``QWEN_DEVICE``  ``cuda`` / ``mps`` / ``cpu`` (auto by default)
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Protocol, Sequence

from .base import DecisionBackend
from .models import DecisionRequest, DecisionResult

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

SYSTEM_PROMPT = (
    "You are the Watcher, an automated first-responder that triages "
    "industrial equipment alarms. Read the alarm state carefully, apply the "
    "decision rules, and answer each question with only the identifier of "
    "the single best option."
)

NULL_STATE = "CURRENT ALARM UNDER TRIAGE\n(no information available: N/A)"

_FC_LABELS = {
    "FC001": "equipment won't start",
    "FC002": "stops unexpectedly or loss of output",
    "FC003": "abnormal noise",
    "FC004": "fluid leak or flow degradation",
    "FC005": "excessive vibration",
    "FC006": "overheating or temperature exceedance",
    "FC007": "indicator light or display off",
    "FC008": "gauge or sensor malfunction",
    "FC009": "structural damage or corrosion",
    "FC010": "loose connection or misalignment",
}


_SHARED_SECTION_MARKERS = (
    "ALARM TRIAGE DECISION FRAMEWORK",
    "PAST TRIAGE DECISIONS",
    "PAST DECISIONS ON SIMILAR",
)


def null_state(state: str) -> str:
    """Content-free version of ``state`` for contextual calibration.

    Only the alarm-specific block is blanked; decision rules and few-shot
    examples are kept, so the divided-out prior comes from the same prompt
    minus the evidence.
    """
    idx = [state.find(m) for m in _SHARED_SECTION_MARKERS if m in state]
    if not idx:
        return NULL_STATE
    return NULL_STATE + "\n\n" + state[min(idx):]


# ---------------------------------------------------------------------------
# Scorer protocol — the only part that touches torch.  Tests inject a stub.
# ---------------------------------------------------------------------------


class PromptScorer(Protocol):
    def render(self, system: str, user: str) -> str:
        """Render a chat prompt that ends right where the assistant answers."""

    def score(
        self,
        prefix: str,
        suffixes: Sequence[str],
        candidates: Sequence[Sequence[str]],
    ) -> list[list[float]]:
        """For each suffix, return next-token log-probs for each candidate."""


_SENTINEL = "<<<__WATCHER_QUESTION__>>>"


class HFScorer:
    """Hugging Face causal-LM scorer with shared-prefix KV caching."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        dtype: str | None = None,
        chunk_size: int = 12,
        enable_thinking: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if device is None:
            device = os.environ.get("QWEN_DEVICE")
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
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=getattr(torch, dtype)
        ).to(device)
        self.model.eval()
        self.chunk_size = chunk_size
        self.kv_budget_gb = float(os.environ.get("QWEN_KV_BUDGET_GB", "1.0"))
        self.enable_thinking = enable_thinking
        self._cand_cache: dict[str, list[int]] = {}
        self.n_params = sum(p.numel() for p in self.model.parameters())

    # -- prompt rendering --------------------------------------------------

    def render(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except Exception:  # pragma: no cover - template without system role
            msgs = [{"role": "user", "content": system + "\n\n" + user}]
            return self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )

    def _chunk_for(self, seq_len: int) -> int:
        """Batch size whose expanded KV cache fits in ``kv_budget_gb``.

        Each batched suffix needs its own copy of the prefix cache, so the
        chunk size is bounded by memory, not compute (matters on 16GB
        unified-memory Macs and for GQA models with many KV heads).
        """
        cfg = getattr(self.model.config, "text_config", self.model.config)
        layers = getattr(cfg, "num_hidden_layers", 24)
        heads = getattr(cfg, "num_attention_heads", 16)
        kv_heads = getattr(cfg, "num_key_value_heads", None) or heads
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
        elt = 4 if self.model.dtype == self.torch.float32 else 2
        per_seq = 2 * layers * kv_heads * head_dim * elt * seq_len
        fit = int(self.kv_budget_gb * 1e9 // max(per_seq, 1))
        return max(1, min(self.chunk_size, fit))

    def _candidate_ids(self, cand: str) -> list[int]:
        """First-token ids for the surface variants of a candidate answer."""
        if cand not in self._cand_cache:
            ids: set[int] = set()
            variants = [cand, " " + cand]
            # Lower-case forms only for words (yes/no); for single letters they
            # would collide with the article " a" / pronoun " I" etc.
            if len(cand) > 1 and not cand.isdigit():
                variants += [cand.lower(), " " + cand.lower(), cand.capitalize(), " " + cand.capitalize()]
            for variant in variants:
                toks = self.tok.encode(variant, add_special_tokens=False)
                # Only single-token surface forms: " 1" -> [" ", "1"] would
                # otherwise add the shared space token to every digit.
                if len(toks) == 1:
                    ids.add(toks[0])
            if not ids:
                ids.add(self.tok.encode(cand, add_special_tokens=False)[0])
            self._cand_cache[cand] = sorted(ids)
        return self._cand_cache[cand]

    # -- scoring -----------------------------------------------------------

    def score(
        self,
        prefix: str,
        suffixes: Sequence[str],
        candidates: Sequence[Sequence[str]],
    ) -> list[list[float]]:
        torch = self.torch
        with torch.inference_mode():
            pre_ids = self.tok.encode(prefix, add_special_tokens=False)
            pre = torch.tensor([pre_ids], device=self.device)
            pre_out = self.model(input_ids=pre, use_cache=True)
            pkv = pre_out.past_key_values
            p_len = len(pre_ids)

            out: list[list[float]] = []
            suf_ids_all = [
                self.tok.encode(s, add_special_tokens=False) for s in suffixes
            ]
            pad_id = self.tok.pad_token_id
            if pad_id is None:
                pad_id = self.tok.eos_token_id or 0

            chunk_size = self._chunk_for(p_len + max(len(x) for x in suf_ids_all))
            for start in range(0, len(suffixes), chunk_size):
                chunk = suf_ids_all[start : start + chunk_size]
                b = len(chunk)
                max_len = max(len(s) for s in chunk)
                ids = torch.full((b, max_len), pad_id, device=self.device)
                mask = torch.zeros((b, p_len + max_len), dtype=torch.long, device=self.device)
                mask[:, :p_len] = 1
                for i, s in enumerate(chunk):
                    ids[i, : len(s)] = torch.tensor(s, device=self.device)
                    mask[i, p_len : p_len + len(s)] = 1
                cache = _expand_cache(pkv, b)
                res = self.model(
                    input_ids=ids,
                    attention_mask=mask,
                    past_key_values=cache,
                    use_cache=True,
                )
                last = torch.tensor([len(s) - 1 for s in chunk], device=self.device)
                logits = res.logits[torch.arange(b, device=self.device), last].float()
                logp = torch.log_softmax(logits, dim=-1)
                for i in range(b):
                    row = []
                    for cand in candidates[start + i]:
                        cids = self._candidate_ids(cand)
                        row.append(float(torch.logsumexp(logp[i, cids], dim=0)))
                    out.append(row)
            return out


def _expand_cache(pkv: Any, batch: int) -> Any:
    """Return a fresh copy of a batch-1 KV cache repeated ``batch`` times."""
    import copy

    cache = copy.deepcopy(pkv)
    if batch == 1:
        return cache
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(batch)
        return cache
    # Legacy tuple-of-tuples cache.
    return tuple(  # pragma: no cover
        tuple(t.repeat_interleave(batch, dim=0) for t in layer) for layer in cache
    )


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


def _normalise(logps: Sequence[float]) -> list[float]:
    m = max(logps)
    exps = [math.exp(lp - m) for lp in logps]
    z = sum(exps)
    return [e / z for e in exps]


class QwenDecisionBackend(DecisionBackend):
    """Typed decisions from any open instruction-tuned LLM via option log-probs.

    Args:
        model: HF model id.  Defaults to ``$QWEN_MODEL`` or Qwen2.5-1.5B.
        n_permutations: cyclic option orders averaged per multiple-choice
            question (``1`` disables debiasing; capped at #options).
        calibrate: apply contextual calibration with a content-free state.
        yes_threshold: P(yes) needed to answer "yes".
        scorer: inject a :class:`PromptScorer` (tests / custom runtimes).
    """

    def __init__(
        self,
        model: str | None = None,
        n_permutations: int = 4,
        calibrate: bool = False,
        yes_threshold: float = 0.5,
        scorer: PromptScorer | None = None,
        device: str | None = None,
        dtype: str | None = None,
        enable_thinking: bool = False,
    ) -> None:
        self.model_name = model or os.environ.get("QWEN_MODEL", DEFAULT_MODEL)
        self.n_permutations = max(1, n_permutations)
        self.calibrate = calibrate
        self.yes_threshold = yes_threshold
        self._scorer = scorer
        self._device = device
        self._dtype = dtype
        self._enable_thinking = enable_thinking
        self._state_builder = None

    # -- lazy init ---------------------------------------------------------

    @property
    def scorer(self) -> PromptScorer:
        if self._scorer is None:
            self._scorer = HFScorer(
                self.model_name,
                device=self._device,
                dtype=self._dtype,
                enable_thinking=self._enable_thinking,
            )
        return self._scorer

    def _build_state(self, request: DecisionRequest) -> str:
        """Re-use the Strands state engineering (profiles, rules, history)."""
        if "benchmark_state" in request.context:
            return request.context["benchmark_state"]
        if self._state_builder is None:
            from .strands_backend import StrandsDeciderBackend

            self._state_builder = StrandsDeciderBackend()._build_state
        return self._state_builder(request)

    # -- question rendering ------------------------------------------------

    @staticmethod
    def _options(request: DecisionRequest) -> list[tuple[str, str | None]]:
        """(label, description) pairs in canonical order."""
        if request.question_type == "yes_no":
            return [("yes", None), ("no", None)]
        if request.question_type == "rating":
            if request.options:
                return [(o.label, o.description) for o in request.options]
            lo = request.rating_min or 1
            hi = request.rating_max or 5
            return [(str(i), None) for i in range(lo, hi + 1)]
        opts = request.options or []
        return [
            (o.label, o.description or _FC_LABELS.get(o.label))
            for o in opts
        ]

    def _variants(
        self, request: DecisionRequest
    ) -> list[tuple[str, list[str], list[int]]]:
        """Build (question block, candidate tokens, option index per slot)."""
        opts = self._options(request)
        n = len(opts)
        q = request.question_text.strip()

        if request.question_type == "rating":
            # Ordinal scale: keep natural order, answer with the leading digit.
            lines = []
            cands = []
            for label, desc in opts:
                lines.append(f"{label}" + (f" ({desc})" if desc else ""))
                cands.append(str(label).split()[0])
            block = (
                f"QUESTION: {q}\nSCALE:\n" + "\n".join(lines)
                + "\nAnswer with a single digit."
            )
            return [(block, cands, list(range(n)))]

        k = min(self.n_permutations, n)
        # Spread the shifts evenly so each option visits different slots.
        shifts = sorted({round(i * n / k) % n for i in range(k)})
        variants = []
        for s in shifts:
            order = [(j + s) % n for j in range(n)]
            lines = []
            for slot, idx in enumerate(order):
                label, desc = opts[idx]
                text = label.replace("_", " ") if request.question_type != "yes_no" else label.capitalize()
                if desc and desc.lower() != label.lower():
                    text = f"{label}: {desc}"
                lines.append(f"{LETTERS[slot]}. {text}")
            block = (
                f"QUESTION: {q}\nOPTIONS:\n" + "\n".join(lines)
                + f"\nAnswer with a single letter ({', '.join(LETTERS[:n])})."
            )
            variants.append((block, list(LETTERS[:n]), order))
        return variants

    # -- DecisionBackend interface -----------------------------------------

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        if not requests:
            return []
        if any(r.context != requests[0].context for r in requests):
            raise ValueError("all questions in a batch must share one alarm context")
        scorer = self.scorer
        state = self._build_state(requests[0])

        template = scorer.render(SYSTEM_PROMPT, "ALARM STATE:\n" + state + "\n\n" + _SENTINEL)
        prefix, tail = template.split(_SENTINEL, 1)

        suffixes: list[str] = []
        cand_lists: list[list[str]] = []
        owners: list[tuple[int, list[int]]] = []
        for ri, req in enumerate(requests):
            for block, cands, order in self._variants(req):
                suffixes.append(block + tail)
                cand_lists.append(cands)
                owners.append((ri, order))

        t0 = time.perf_counter()
        logps = scorer.score(prefix, suffixes, cand_lists)
        null_logps = None
        if self.calibrate:
            null_tpl = scorer.render(SYSTEM_PROMPT, "ALARM STATE:\n" + null_state(state) + "\n\n" + _SENTINEL)
            null_prefix, null_tail = null_tpl.split(_SENTINEL, 1)
            null_suffixes = [s[: -len(tail)] + null_tail if tail else s for s in suffixes]
            null_logps = scorer.score(null_prefix, null_suffixes, cand_lists)
        latency_ms = (time.perf_counter() - t0) * 1000

        n_req = len(requests)
        sums: list[list[float]] = [[0.0] * len(self._options(r)) for r in requests]
        counts = [0] * n_req
        for vi, (ri, order) in enumerate(owners):
            slot_lp = logps[vi]
            if null_logps is not None:
                slot_lp = [a - b for a, b in zip(slot_lp, null_logps[vi])]
            probs = _normalise(slot_lp)
            for slot, idx in enumerate(order):
                sums[ri][idx] += probs[slot]
            counts[ri] += 1

        results = []
        for ri, req in enumerate(requests):
            labels = [lab for lab, _ in self._options(req)]
            probs = [p / counts[ri] for p in sums[ri]]
            dist = {lab: round(p, 4) for lab, p in zip(labels, probs)}
            if req.question_type == "yes_no":
                chosen = "yes" if probs[0] >= self.yes_threshold else "no"
            else:
                chosen = labels[max(range(len(probs)), key=probs.__getitem__)]
            results.append(
                DecisionResult(
                    question_id=req.question_id,
                    chosen=chosen,
                    probabilities=dist,
                    latency_ms=latency_ms / n_req,
                )
            )
        return results

    @property
    def provider_name(self) -> str:
        short = self.model_name.split("/")[-1]
        return f"qwen[{short}]"

    async def close(self) -> None:
        return None


class CouncilBackend(DecisionBackend):
    """Ensemble of decision backends: averages their probability distributions.

    A "council" of small models (e.g. Qwen 0.5B + 1.5B + 3B) is cheaper than
    one large model and its averaged probabilities are usually better
    calibrated, which is exactly what the Watcher's escalation gate needs.
    """

    def __init__(
        self,
        members: list[DecisionBackend],
        weights: list[float] | None = None,
        yes_threshold: float = 0.5,
    ) -> None:
        if not members:
            raise ValueError("council needs at least one member")
        self.members = members
        self.weights = weights or [1.0] * len(members)
        self.yes_threshold = yes_threshold

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        all_res = [await m.decide_batch(requests) for m in self.members]
        return combine_results(requests, all_res, self.weights, self.yes_threshold)

    @property
    def provider_name(self) -> str:
        return "council[" + ",".join(m.provider_name for m in self.members) + "]"

    async def close(self) -> None:
        for m in self.members:
            await m.close()


class CascadeBackend(DecisionBackend):
    """Small model first; defer the whole alarm to a bigger model when unsure.

    The small backend answers every question.  If its confidence on the
    *action* question (max probability) is below ``tau``, the alarm is
    re-scored by the big backend and its answers are returned instead.  The
    big model is only loaded and run for alarms that need it.

    On the 8-alarm benchmark, Qwen2.5-1.5B -> Qwen2.5-3B at tau=0.6
    (few-shot) scores 0.792 vs 0.752 for 3B alone, and keeps that score when
    tau is chosen by leave-one-alarm-out (see results/significance.md).
    """

    def __init__(
        self,
        small: DecisionBackend,
        big: DecisionBackend,
        tau: float = 0.6,
        action_question: str = "action",
    ) -> None:
        self.small = small
        self.big = big
        self.tau = tau
        self.action_question = action_question
        self.last_deferred = False

    def _action_confidence(
        self, requests: list[DecisionRequest], results: list[DecisionResult]
    ) -> float | None:
        for req, res in zip(requests, results):
            qid = req.question_id
            if qid == self.action_question or qid.endswith("_" + self.action_question):
                return max(res.probabilities.values()) if res.probabilities else 0.0
        return None

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        small_res = await self.small.decide_batch(requests)
        conf = self._action_confidence(requests, small_res)
        # No action question in the batch: fall back to the least confident answer.
        if conf is None:
            conf = min(
                (max(r.probabilities.values()) for r in small_res if r.probabilities),
                default=1.0,
            )
        self.last_deferred = conf < self.tau
        if not self.last_deferred:
            return small_res
        big_res = await self.big.decide_batch(requests)
        small_ms = sum(r.latency_ms for r in small_res) / max(len(small_res), 1)
        return [
            r.model_copy(update={"latency_ms": r.latency_ms + small_ms}) for r in big_res
        ]

    @property
    def provider_name(self) -> str:
        return f"cascade[{self.small.provider_name}->{self.big.provider_name},tau={self.tau}]"

    async def close(self) -> None:
        await self.small.close()
        await self.big.close()


def combine_results(
    requests: list[DecisionRequest],
    member_results: list[list[DecisionResult]],
    weights: list[float],
    yes_threshold: float = 0.5,
) -> list[DecisionResult]:
    """Weighted average of per-question probability distributions."""
    wsum = sum(weights)
    out = []
    for qi, req in enumerate(requests):
        agg: dict[str, float] = {}
        lat = 0.0
        for w, res in zip(weights, member_results):
            r = res[qi]
            lat += r.latency_ms
            for k, v in r.probabilities.items():
                agg[k] = agg.get(k, 0.0) + w * v / wsum
        if req.question_type == "yes_no":
            chosen = "yes" if agg.get("yes", 0.0) >= yes_threshold else "no"
        else:
            chosen = max(agg, key=agg.__getitem__)
        out.append(
            DecisionResult(
                question_id=req.question_id,
                chosen=chosen,
                probabilities={k: round(v, 4) for k, v in agg.items()},
                latency_ms=lat,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Pointwise cross-encoder variant (Qwen3-Reranker): no option-position bias.
# ---------------------------------------------------------------------------

_RERANK_SYSTEM = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    "the Query and the Instruct provided. Note that the answer can only be \"yes\" or "
    "\"no\".<|im_end|>\n<|im_start|>user\n"
)
_RERANK_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_RERANK_INSTRUCT = (
    "Given an industrial alarm and a triage question, judge whether the Document is "
    "the correct answer to the question for this alarm"
)


class RerankerDecisionBackend(QwenDecisionBackend):
    """Typed decisions from a cross-encoder reranker (default Qwen3-Reranker-0.6B).

    Every option is scored *independently* as a (query, document) pair:
    ``score = log P(yes) - log P(no)``; a softmax across options gives the
    distribution.  Because options never appear side by side there is no
    letter / position bias to correct.  The alarm state is the shared
    prefix, so all 6 questions x all options run in one cached batch.
    """

    def __init__(self, model: str | None = None, **kw: Any) -> None:
        # Pointwise scoring has no option order to permute; calibration is
        # not implemented for the reranker, so both are pinned off.
        kw["n_permutations"] = 1
        kw["calibrate"] = False
        super().__init__(model=model or "Qwen/Qwen3-Reranker-0.6B", **kw)

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        if not requests:
            return []
        scorer = self.scorer
        state = self._build_state(requests[0])
        prefix = _RERANK_SYSTEM + f"<Instruct>: {_RERANK_INSTRUCT}\n<Query>: ALARM STATE:\n{state}\n"
        suffixes, owners = [], []
        for ri, req in enumerate(requests):
            for label, desc in self._options(req):
                doc = label.replace("_", " ")
                if req.question_type == "yes_no":
                    doc = "Yes" if label == "yes" else "No"
                elif desc and desc.lower() != label.lower():
                    doc = f"{label}: {desc}"
                suffixes.append(f"QUESTION: {req.question_text}\n<Document>: {doc}{_RERANK_TAIL}")
                owners.append(ri)
        t0 = time.perf_counter()
        lps = scorer.score(prefix, suffixes, [["yes", "no"]] * len(suffixes))
        latency_ms = (time.perf_counter() - t0) * 1000
        per_req: list[list[float]] = [[] for _ in requests]
        for ri, (lp_yes, lp_no) in zip(owners, lps):
            per_req[ri].append(lp_yes - lp_no)
        results = []
        for ri, req in enumerate(requests):
            labels = [lab for lab, _ in self._options(req)]
            probs = _normalise(per_req[ri])
            dist = {lab: round(p, 4) for lab, p in zip(labels, probs)}
            if req.question_type == "yes_no":
                chosen = "yes" if probs[0] >= self.yes_threshold else "no"
            else:
                chosen = labels[max(range(len(probs)), key=probs.__getitem__)]
            results.append(DecisionResult(question_id=req.question_id, chosen=chosen,
                                          probabilities=dist, latency_ms=latency_ms / len(requests)))
        return results

    @property
    def provider_name(self) -> str:
        return f"reranker[{self.model_name.split('/')[-1]}]"
