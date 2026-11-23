#!/usr/bin/env python3
"""Evaluate selective automation using saved Jev action probabilities."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results/jev_eval_results.json"
OUTPUT = ROOT / "results/jev_selective_results.json"

with INPUT.open() as f:
    results = json.load(f)["results"]

thresholds = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
rows = []

for threshold in thresholds:
    accepted = []

    for alarm_id, result in results.items():
        probs = sorted(
            result["probabilities"]["action"].values(),
            reverse=True,
        )
        margin = probs[0] - probs[1]

        if margin >= threshold:
            accepted.append({
                "alarm_id": alarm_id,
                "correct": (
                    result["predicted"]["action"]
                    == result["ground_truth"]["action"]
                ),
            })

    n = len(accepted)
    errors = sum(not item["correct"] for item in accepted)

    rows.append({
        "threshold": threshold,
        "coverage": round(n / len(results), 4),
        "accepted": n,
        "reviewed": len(results) - n,
        "errors": errors,
        "selective_risk": round(errors / n, 4) if n else None,
    })

OUTPUT.write_text(json.dumps({
    "model": "jev-latest",
    "decision": "action",
    "method": "top_two_probability_margin",
    "n_alarms": len(results),
    "exploratory": True,
    "results": rows,
}, indent=2))

print(f"{'Threshold':<12} {'Coverage':<12} {'Accepted':<12} {'Errors':<10} {'Risk'}")

for row in rows:
    risk = row["selective_risk"]
    risk_text = f"{risk:.1%}" if risk is not None else "N/A"

    print(
        f"{row['threshold']:<12.0%}"
        f"{row['coverage']:<12.1%}"
        f"{row['accepted']:<12}"
        f"{row['errors']:<10}"
        f"{risk_text}"
    )

print(f"\nSaved to {OUTPUT}")
