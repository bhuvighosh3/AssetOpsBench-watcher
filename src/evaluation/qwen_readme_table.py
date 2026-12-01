#!/usr/bin/env python3
"""Print the README head-to-head rows for the open-LLM backends.

Reads ``results/qwen_analysis.json`` (run ``qwen_analysis.py`` first) and
prints the best variant per model / ensemble as markdown table rows.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
data = json.loads((ROOT / "results/qwen_analysis.json").read_text())
evals = json.loads((ROOT / "results/qwen_eval_results.json").read_text())

best: dict[str, tuple[str, dict]] = {}
for key, s in data.items():
    model, variant, tag = key.split("|")
    if tag not in ("debias4", "nli"):
        continue
    if model not in best or s["avg_weighted_score"] > best[model][1]["avg_weighted_score"]:
        best[model] = (variant, s)

rows = sorted(best.items(), key=lambda kv: -kv[1][1]["avg_weighted_score"])
print("| Model | Best variant | Avg Score | Actions | ECE | Latency/alarm (M-series MPS) |")
print("|---|---|---|---|---|---|")
for model, (variant, s) in rows:
    if model.startswith("cascade"):
        continue
    params = evals.get(f"{model}|{variant}|debias4", evals.get(f"{model}|{variant}|nli", {})).get("summary", {}).get("params_b")
    name = f"`{model}`" + (f" ({params}B)" if params else "")
    print(f"| {name} | {variant} | **{s['avg_weighted_score']:.3f}** | {s['action_correct']}/8 | "
          f"{s['calibration']['ece']:.3f} | {s['avg_latency_s']:.2f}s |")
