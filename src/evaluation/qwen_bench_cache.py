#!/usr/bin/env python3
"""Latency benchmark: naive per-question scoring vs shared-prefix KV cache.

For one alarm the Watcher scores 6 questions x K option permutations
(= 16 prompt variants at K=4).  Every variant shares the same ~1.5k-token
alarm state.  Naive scoring runs a full forward pass per variant; the
backend instead encodes the state once and runs all short question
suffixes as a single batch over the cached prefix.

    python src/evaluation/qwen_bench_cache.py --models Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.kev_eval import ALARMS  # noqa: E402
from evaluation.qwen_eval import make_requests  # noqa: E402
from jev.qwen_backend import SYSTEM_PROMPT, _SENTINEL, QwenDecisionBackend  # noqa: E402

OUT = ROOT / "results/qwen_cache_benchmark.json"


def _sync(torch, device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def build(backend, reqs):
    sc = backend.scorer
    state = backend._build_state(reqs[0])
    tpl = sc.render(SYSTEM_PROMPT, "ALARM STATE:\n" + state + "\n\n" + _SENTINEL)
    prefix, tail = tpl.split(_SENTINEL, 1)
    suffixes, cands = [], []
    for r in reqs:
        for block, c, _ in backend._variants(r):
            suffixes.append(block + tail)
            cands.append(c)
    return prefix, suffixes, cands


def naive(sc, prefix, suffixes, cands):
    torch = sc.torch
    out = []
    with torch.inference_mode():
        for s, c in zip(suffixes, cands):
            ids = torch.tensor([sc.tok.encode(prefix + s, add_special_tokens=False)], device=sc.device)
            logp = torch.log_softmax(sc.model(input_ids=ids).logits[0, -1].float(), -1)
            out.append([float(torch.logsumexp(logp[sc._candidate_ids(x)], 0)) for x in c])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B-Instruct"])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for model in args.models:
        be = QwenDecisionBackend(model=model, n_permutations=4)
        sc = be.scorer
        reqs = make_requests("ALR-CH6-001", ALARMS["ALR-CH6-001"], "v2-fewshot")
        prefix, suffixes, cands = build(be, reqs)
        n_pre = len(sc.tok.encode(prefix, add_special_tokens=False))
        n_suf = statistics.mean(len(sc.tok.encode(s, add_special_tokens=False)) for s in suffixes)
        sc.score(prefix, suffixes[:2], cands[:2])  # warm-up
        naive(sc, prefix, suffixes[:2], cands[:2])
        t_naive, t_cache = [], []
        for _ in range(args.repeats):
            _sync(sc.torch, sc.device); t0 = time.perf_counter()
            a = naive(sc, prefix, suffixes, cands)
            _sync(sc.torch, sc.device); t_naive.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            b = sc.score(prefix, suffixes, cands)
            _sync(sc.torch, sc.device); t_cache.append(time.perf_counter() - t0)
        # Numerical agreement between the two paths (argmax per variant).
        agree = sum(max(range(len(x)), key=x.__getitem__) == max(range(len(y)), key=y.__getitem__)
                    for x, y in zip(a, b)) / len(a)
        max_diff = max(abs(p - q) for x, y in zip(a, b) for p, q in zip(x, y))
        row = {
            "model": model, "device": sc.device, "variants_per_alarm": len(suffixes),
            "prefix_tokens": n_pre, "mean_suffix_tokens": round(n_suf, 1),
            "naive_s": round(statistics.median(t_naive), 3),
            "prefix_cache_batched_s": round(statistics.median(t_cache), 3),
            "speedup": round(statistics.median(t_naive) / statistics.median(t_cache), 2),
            "argmax_agreement": round(agree, 3), "max_abs_logprob_diff": round(max_diff, 4),
        }
        print(json.dumps(row, indent=2), flush=True)
        results[model.split("/")[-1]] = row
        OUT.write_text(json.dumps(results, indent=2))
        del be, sc


if __name__ == "__main__":
    main()
