#!/usr/bin/env python3
"""Strands Decider v2 eval — improved prompting for better triage performance.

Usage::

    PYTHONPATH=src python src/evaluation/strands_eval.py          # legacy 8 alarms
    PYTHONPATH=src python src/evaluation/strands_eval.py --all    # full 45-alarm set
"""
import sys, os, json, time, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.alarm_loader import load_triage_dataset
from evaluation.triage_common import (
    ACTIONS, WEIGHTS, NOUL_THRESHOLD, build_state, build_questions, score_result,
)

from strands_decider.infer import load_engine, SystemOneEngine
from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion, SystemOneRequest

FC_LABELS = {
    "FC001": "FC001 — equipment won't start",
    "FC002": "FC002 — stops unexpectedly or loss of output",
    "FC003": "FC003 — abnormal noise",
    "FC004": "FC004 — fluid leak or flow degradation",
    "FC005": "FC005 — excessive vibration",
    "FC006": "FC006 — overheating or temperature exceedance",
    "FC007": "FC007 — indicator light or display off",
    "FC008": "FC008 — gauge or sensor malfunction",
    "FC009": "FC009 — structural damage or corrosion",
    "FC010": "FC010 — loose connection or misalignment",
}


def _build_strands_questions(alarm_id, alarm, dataset):
    """Convert triage_common questions into strands_decider schema objects."""
    qs = build_questions(alarm_id, alarm, dataset)
    return {
        "action": ChoiceQuestion(
            type="choice",
            instructions=qs["action"]["instructions"],
            criteria={a: f"Action: {a}" for a in ACTIONS},
        ),
        "failure_mode": ChoiceQuestion(
            type="choice",
            instructions=qs["failure_mode"]["instructions"],
            criteria=qs["failure_mode"]["criteria"],
        ),
        "failure_code": ChoiceQuestion(
            type="choice",
            instructions=qs["failure_code"]["instructions"],
            criteria={fc: desc for fc, desc in FC_LABELS.items()},
        ),
        "urgency": ScoreQuestion(
            type="score",
            instructions=qs["urgency"]["instructions"],
            criteria=["1 routine", "2 low", "3 moderate", "4 high", "5 critical"],
        ),
        "covered_by_wo": NoulQuestion(
            type="noul",
            instructions=qs["covered_by_wo"]["instructions"],
        ),
        "same_root_cause": NoulQuestion(
            type="noul",
            instructions=qs["same_root_cause"]["instructions"],
        ),
    }


def parse_response(resp, questions_dict):
    predicted = {}
    answers = resp.answers if hasattr(resp, "answers") else resp
    for qid, q in questions_dict.items():
        answer = answers.get(qid) if isinstance(answers, dict) else getattr(answers, qid, None)
        if answer is None:
            predicted[qid] = None
            predicted[f"{qid}_conf"] = 0.0
            continue

        if isinstance(q, ChoiceQuestion):
            choice_val = answer.choice if hasattr(answer, "choice") else str(answer)
            probs = {}
            if hasattr(answer, "probabilities") and answer.probabilities:
                if isinstance(answer.probabilities, dict):
                    probs = answer.probabilities
                elif isinstance(answer.probabilities, list):
                    keys = list(q.criteria.keys())
                    probs = {keys[i]: p for i, p in enumerate(answer.probabilities) if i < len(keys)}
            predicted[qid] = choice_val
            predicted[f"{qid}_probs"] = probs
            if probs:
                sorted_p = sorted(probs.values(), reverse=True)
                predicted[f"{qid}_conf"] = sorted_p[0] - sorted_p[1] if len(sorted_p) > 1 else sorted_p[0]
            else:
                predicted[f"{qid}_conf"] = 0.0

        elif isinstance(q, NoulQuestion):
            noul_val = answer.noul if hasattr(answer, "noul") else float(answer)
            predicted[qid] = noul_val >= NOUL_THRESHOLD
            predicted[f"{qid}_noul"] = noul_val
            predicted[f"{qid}_conf"] = abs(noul_val - NOUL_THRESHOLD)

        elif isinstance(q, ScoreQuestion):
            score_val = answer.score if hasattr(answer, "score") else float(answer)
            predicted[qid] = round(score_val)
            predicted[f"{qid}_raw"] = score_val
            predicted[f"{qid}_conf"] = 0.5

    return predicted


VARIANTS = ["strands-v2-zeroshot", "strands-v2-fewshot", "strands-v2-contrastive"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Use full 45-alarm set instead of legacy 8")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    args = ap.parse_args()

    dataset = load_triage_dataset(legacy_only=not args.all)
    ALARMS = dataset["alarms"]
    GROUND_TRUTHS = dataset["ground_truths"]
    n = len(ALARMS)

    print("Loading engine...")
    t0 = time.time()
    engine = load_engine("StrandsAgents/strands-decider-2B-qwen3.5-v1-2610")
    print(f"Loaded in {time.time()-t0:.1f}s")

    all_results = {}
    for variant in args.variants:
        print(f"\n{'='*60}")
        print(f"VARIANT: {variant}")
        print(f"{'='*60}")

        variant_results = {}
        for alarm_id, alarm in ALARMS.items():
            state = build_state(alarm_id, alarm, variant, dataset)
            questions = _build_strands_questions(alarm_id, alarm, dataset)

            req = SystemOneRequest(state=state, questions=questions)
            t0 = time.time()
            resp = engine.evaluate(req)
            latency = time.time() - t0

            predicted = parse_response(resp, questions)
            gt = GROUND_TRUTHS[alarm_id]
            scoring = score_result(predicted, gt)

            match = "Y" if predicted.get("action") == gt["action"] else "N"
            print(f"  {alarm_id}: {latency:.2f}s | action={predicted.get('action')} (gt={gt['action']}) [{match}] | score={scoring['weighted_score']:.3f}")

            variant_results[alarm_id] = {
                "predicted": {k: v for k, v in predicted.items() if not k.endswith("_probs") and not k.endswith("_conf") and not k.endswith("_noul") and not k.endswith("_raw")},
                "details": {k: v for k, v in predicted.items() if k.endswith("_probs") or k.endswith("_conf") or k.endswith("_noul") or k.endswith("_raw")},
                "ground_truth": gt,
                "scoring": scoring,
                "latency_s": round(latency, 3),
            }

        scored = list(variant_results.values())
        avg = sum(r["scoring"]["weighted_score"] for r in scored) / len(scored)
        action_correct = sum(1 for r in scored if r["predicted"]["action"] == r["ground_truth"]["action"])

        per_field = {}
        for field in WEIGHTS:
            fs = [r["scoring"]["fields"][field]["score"] for r in scored]
            per_field[field] = round(sum(fs) / len(fs), 4)

        print(f"\n  AVG SCORE: {avg:.4f} | ACTION: {action_correct}/{n} ({action_correct/n*100:.1f}%)")
        print(f"  Per-field: {per_field}")

        all_results[variant] = {
            "summary": {
                "variant": variant,
                "n_alarms": n,
                "avg_weighted_score": round(avg, 4),
                "action_accuracy": f"{action_correct}/{n}",
                "per_field_avg": per_field,
                "noul_threshold": NOUL_THRESHOLD,
            },
            "results": variant_results,
        }

    out_path = ROOT / "results" / "strands_v2_results.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
