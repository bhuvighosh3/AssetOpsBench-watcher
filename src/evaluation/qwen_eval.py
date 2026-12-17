#!/usr/bin/env python3
"""Evaluate open LLMs (Qwen family + others) as typed decision models.

Uses the exact Strands v2 benchmark (same alarms, ground truths, state
engineering, question wording and scoring weights) so results are directly
comparable with ``strands``, ``kev`` and ``laya`` in ``results/``.  By default
it runs the legacy 8 alarms; ``--all`` runs the 45-alarm test set and writes
``results/qwen_eval_results_45.json`` instead.

Usage::

    python src/evaluation/qwen_eval.py                                   # default model, all variants
    python src/evaluation/qwen_eval.py --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-3B-Instruct
    python src/evaluation/qwen_eval.py --perms 1 --tag nodebias          # ablation: no permutation debiasing
    python src/evaluation/qwen_eval.py --calibrate --tag calib           # contextual calibration
    python src/evaluation/qwen_eval.py --all --models Qwen/Qwen2.5-0.5B-Instruct   # 45-alarm test set

Writes ``results/qwen_eval_results.json`` (merged across runs, keyed by
``<model>|<variant>|<tag>``) including full per-question probabilities so
``qwen_analysis.py`` can build ensembles and escalation curves post hoc.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.alarm_loader import load_triage_dataset  # noqa: E402
from evaluation.triage_common import (  # noqa: E402
    WEIGHTS,
    build_questions,
    build_state,
    score_result,
)
from jev.models import ChoiceOption, DecisionRequest  # noqa: E402
from jev.nli_backend import NLIDecisionBackend  # noqa: E402
from jev.qwen_backend import QwenDecisionBackend, RerankerDecisionBackend  # noqa: E402

_DATASET = load_triage_dataset(legacy_only=True)
ALARMS = _DATASET["alarms"]
GROUND_TRUTHS = _DATASET["ground_truths"]

VARIANTS = ["v2-zeroshot", "v2-fewshot", "v2-contrastive"]
ALL_VARIANTS = VARIANTS + ["v2-fewshot-only"]
OUT_PATH = ROOT / "results/qwen_eval_results.json"
OUT_PATH_45 = ROOT / "results/qwen_eval_results_45.json"


def make_requests(alarm_id: str, alarm: dict, variant: str) -> list[DecisionRequest]:
    state = build_state(alarm_id, alarm, f"strands-{variant}", _DATASET)
    questions = build_questions(alarm_id, alarm, _DATASET)
    ctx = {"benchmark_state": state}
    reqs = []
    for qid, q in questions.items():
        if q["type"] == "choice":
            opts = []
            for label, desc in q["criteria"].items():
                if desc in (label, f"Action: {label}"):
                    desc = None
                elif desc.startswith(label):
                    desc = desc[len(label):].lstrip(" —-:")
                opts.append(ChoiceOption(label=label, description=desc))
            reqs.append(DecisionRequest(question_id=qid, question_text=q["instructions"],
                                        question_type="multiple_choice", options=opts, context=ctx))
        elif q["type"] == "score":
            opts = [ChoiceOption(label=c) for c in q["criteria"]]
            reqs.append(DecisionRequest(question_id=qid, question_text=q["instructions"],
                                        question_type="rating", options=opts, context=ctx))
        else:
            reqs.append(DecisionRequest(question_id=qid, question_text=q["instructions"],
                                        question_type="yes_no", context=ctx))
    return reqs


def to_prediction(req: DecisionRequest, chosen: str, probs: dict, yes_threshold: float):
    if req.question_type == "yes_no":
        return probs.get("yes", 0.0) >= yes_threshold
    if req.question_type == "rating":
        return int(str(chosen).split()[0])
    return chosen


def summarize(rows: dict, key: str, model_meta: dict) -> dict:
    n = len(rows)
    vals = list(rows.values())
    return {
        "config": key,
        **model_meta,
        "n_alarms": n,
        "avg_weighted_score": round(sum(r["scoring"]["weighted_score"] for r in vals) / n, 4),
        "avg_score_threshold_030": round(sum(r["scoring_threshold_030"]["weighted_score"] for r in vals) / n, 4),
        "action_accuracy": f"{sum(r['predicted']['action'] == r['ground_truth']['action'] for r in vals)}/{n}",
        "avg_latency_s": round(sum(r["latency_s"] for r in vals) / n, 3),
        "per_field_avg": {
            f: round(sum(r["scoring"]["fields"][f]["score"] for r in vals) / n, 4) for f in WEIGHTS
        },
    }


async def evaluate(backend: QwenDecisionBackend, variant: str, key: str, meta: dict) -> dict:
    print(f"\n{'=' * 70}\n{key}\n{'=' * 70}", flush=True)
    rows = {}
    for alarm_id, alarm in ALARMS.items():
        reqs = make_requests(alarm_id, alarm, variant)
        t0 = time.perf_counter()
        res = await backend.decide_batch(reqs)
        lat = time.perf_counter() - t0
        predicted, pred030, probs = {}, {}, {}
        for req, r in zip(reqs, res):
            probs[req.question_id] = r.probabilities
            predicted[req.question_id] = to_prediction(req, r.chosen, r.probabilities, 0.5)
            pred030[req.question_id] = to_prediction(req, r.chosen, r.probabilities, 0.3)
        gt = GROUND_TRUTHS[alarm_id]
        sc = score_result(predicted, gt)
        rows[alarm_id] = {
            "predicted": predicted,
            "probabilities": probs,
            "ground_truth": gt,
            "scoring": sc,
            "scoring_threshold_030": score_result(pred030, gt),
            "latency_s": round(lat, 3),
        }
        ok = "Y" if predicted["action"] == gt["action"] else "N"
        conf = max(probs["action"].values())
        print(f"  {alarm_id}: {lat:5.2f}s | action={predicted['action']:<17} p={conf:.2f} "
              f"gt={gt['action']:<17} [{ok}] | score={sc['weighted_score']:.3f}", flush=True)
    summary = summarize(rows, key, meta)
    print(json.dumps(summary, indent=2), flush=True)
    return {"summary": summary, "results": rows}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-1.5B-Instruct"])
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=ALL_VARIANTS)
    ap.add_argument("--perms", type=int, default=4, help="cyclic option permutations (1 = off)")
    ap.add_argument("--calibrate", action="store_true", help="contextual calibration")
    ap.add_argument("--tag", default="debias4")
    ap.add_argument("--device", default=None)
    ap.add_argument("--all", action="store_true", help="Use full 45-alarm set instead of legacy 8")
    ap.add_argument("--out", type=Path, default=None,
                    help="results file (default: qwen_eval_results.json, or qwen_eval_results_45.json with --all)")
    args = ap.parse_args()

    global _DATASET, ALARMS, GROUND_TRUTHS, OUT_PATH
    if args.all:
        _DATASET = load_triage_dataset(legacy_only=False)
        ALARMS = _DATASET["alarms"]
        GROUND_TRUTHS = _DATASET["ground_truths"]
        OUT_PATH = OUT_PATH_45
    if args.out is not None:
        OUT_PATH = args.out

    OUT_PATH.parent.mkdir(exist_ok=True)
    output = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}

    for model in args.models:
        cls = (NLIDecisionBackend if "zeroshot" in model.lower()
               else RerankerDecisionBackend if "reranker" in model.lower() else QwenDecisionBackend)
        backend = cls(model=model, n_permutations=args.perms,
                      calibrate=args.calibrate, device=args.device)
        t0 = time.perf_counter()
        scorer = backend.scorer
        load_s = time.perf_counter() - t0
        meta = {
            "model": model,
            "params_b": round(getattr(scorer, "n_params", 0) / 1e9, 3),
            "device": getattr(scorer, "device", "?"),
            "n_permutations": getattr(backend, "n_permutations", 1),
            "calibrate": getattr(backend, "calibrate", False),
            "load_s": round(load_s, 1),
        }
        print(f"Loaded {model} ({meta['params_b']}B) on {meta['device']} in {load_s:.1f}s", flush=True)
        # warm-up (MPS/CUDA kernels compile on first call)
        await backend.decide_batch(make_requests("ALR-CH6-001", ALARMS["ALR-CH6-001"], "v2-zeroshot")[:1])
        for variant in args.variants:
            key = f"{model.split('/')[-1]}|{variant}|{args.tag}"
            output[key] = await evaluate(backend, variant, key, meta)
            # Re-read before writing so concurrent eval processes merge.
            latest = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
            latest[key] = output[key]
            OUT_PATH.write_text(json.dumps(latest, indent=2, default=str))
            output = latest
        del backend, scorer
        gc.collect()
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    print(f"\nSaved -> {OUT_PATH}")
    print(f"\n{'key':<55} {'score':>7} {'@0.3':>7} {'action':>7} {'lat(s)':>7}")
    for k, v in output.items():
        s = v["summary"]
        print(f"{k:<55} {s['avg_weighted_score']:>7.4f} {s['avg_score_threshold_030']:>7.4f} "
              f"{s['action_accuracy']:>7} {s['avg_latency_s']:>7.2f}")


if __name__ == "__main__":
    asyncio.run(main())
