#!/usr/bin/env python3
"""Statistical pass over the 45-alarm test-set benchmark.

The 45-alarm companion to ``significance.py`` (which covers the legacy 8
alarms).  Pure stdlib, CPU only: it reads the saved per-alarm results in
``results/`` and never loads a model.

* Bootstrap (10k resamples of the 45 alarms, fixed seed) 95% percentile CIs
  for mean weighted score and action accuracy of every backend/variant, plus
  exact Clopper-Pearson CIs for action accuracy.
* Exact paired sign-flip tests (2^45 sign patterns, counted exactly by an
  integer convolution) with paired-bootstrap CIs and Holm correction within
  each family of comparisons.
* Honest (leave-one-alarm-out) selection of the Qwen cascade threshold tau and
  of Qwen council membership, compared with the optimistic in-sample best.

    PYTHONPATH=src python src/evaluation/significance_45.py

Writes ``results/significance_45.json`` and ``results/significance_45.md``.
"""

from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.alarm_loader import load_triage_dataset  # noqa: E402
from evaluation.significance import clopper_pearson, holm, mean, pct, signflip_p  # noqa: E402
from evaluation.triage_common import WEIGHTS, score_result  # noqa: E402

RES = ROOT / "results"
OUT_JSON = RES / "significance_45.json"
OUT_MD = RES / "significance_45.md"

SEED = 20261215
N_BOOT = 10_000
TAUS = [round(0.30 + 0.05 * i, 2) for i in range(13)]  # 0.30 .. 0.90
YES_T = 0.5
ABLATION_TAGS = ("nodebias", "debias4-calib")

GROUND_TRUTHS = load_triage_dataset(split="test")["ground_truths"]
ALARMS = sorted(GROUND_TRUTHS)
N = len(ALARMS)
VAR_LABEL = {"zeroshot": "zero-shot", "fewshot": "few-shot", "fewshot-only": "few-shot-only",
             "contrastive": "contrastive"}


def _short(model: str) -> str:
    return model.replace("-Instruct", "")


# --------------------------------------------------------------------------
# Qwen rescoring (same rule as qwen_analysis.py: argmax, P(yes) >= 0.5)
# --------------------------------------------------------------------------
def _pred(qid: str, probs: dict):
    if qid in ("covered_by_wo", "same_root_cause"):
        return probs.get("yes", 0.0) >= YES_T
    best = max(probs, key=probs.__getitem__)
    return int(best.split()[0]) if qid == "urgency" else best


def rescore(results: dict) -> dict:
    out = {}
    for aid, row in results.items():
        pred = {q: _pred(q, p) for q, p in row["probabilities"].items()}
        out[aid] = {"predicted": pred, "probabilities": row["probabilities"],
                    "scoring": score_result(pred, GROUND_TRUTHS[aid])}
    return out


def council(entries: list[dict]) -> dict:
    merged = {}
    for aid in ALARMS:
        probs = {}
        for q in entries[0][aid]["probabilities"]:
            agg: dict[str, float] = {}
            for e in entries:
                for k, v in e[aid]["probabilities"][q].items():
                    agg[k] = agg.get(k, 0.0) + v / len(entries)
            probs[q] = agg
        merged[aid] = {"probabilities": probs}
    return rescore(merged)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _row(results: dict, summary_avg, source: str, kind: str) -> dict:
    assert set(results) == set(ALARMS), (source, len(results))
    scores = [float(results[a]["scoring"]["weighted_score"]) for a in ALARMS]
    acts = [1 if results[a]["predicted"]["action"] == GROUND_TRUTHS[a]["action"] else 0 for a in ALARMS]
    return {"scores": scores, "action": acts, "summary_avg": summary_avg, "source": source, "kind": kind}


def load_backends():
    rows: dict[str, dict] = {}

    d = json.loads((RES / "strands_v2_results_45.json").read_text())
    for var, v in d.items():
        rows[f"strands {VAR_LABEL[var.split('strands-v2-')[1]]}"] = _row(
            v["results"], v["summary"]["avg_weighted_score"], "strands_v2_results_45.json:" + var, "single")
    d = json.loads((RES / "kev_eval_results.json").read_text())
    for var, v in d.items():
        rows[f"kev {VAR_LABEL[var.split('kev-v2-')[1]]}"] = _row(
            v["results"], v["summary"]["avg_weighted_score"], "kev_eval_results.json:" + var, "single")
    d = json.loads((RES / "jev_eval_results.json").read_text())
    rows["jev zero-shot"] = _row(d["results"], d["summary"]["avg_weighted_score"], "jev_eval_results.json", "single")
    d = json.loads((RES / "laya_eval_results_45.json").read_text())
    rows["laya"] = _row(d["results"], d["summary"]["avg_weighted_score"], "laya_eval_results_45.json", "single")
    for label, f in [("bert", "bert_eval_laya_45.json"), ("logreg", "classical_eval_logreg_45.json"),
                     ("gboost", "classical_eval_gboost_45.json"), ("jevos zero-shot", "decision_eval_jevos_45.json")]:
        b = json.loads((RES / f).read_text())["benchmark"]
        rows[label] = _row(b["results"], b["summary"]["avg_weighted_score"], f, "single")
    d = json.loads((RES / "rule_baseline_results.json").read_text())
    for var, v in d.items():
        rows[f"rules {var.split('_', 2)[1]}"] = _row(
            v["results"], v["summary"]["avg_weighted_score"], "rule_baseline_results.json:" + var, "rules")

    qraw = json.loads((RES / "qwen_eval_results_45.json").read_text())
    qres: dict[str, dict] = {}
    params: dict[str, float] = {}
    for key, v in qraw.items():
        if set(v["results"]) != set(ALARMS):
            continue
        model, variant, tag = key.split("|")
        var = variant.replace("v2-", "")
        if tag == "nli":
            label = f"nli {model} {VAR_LABEL[var]}"
        elif model.startswith("Qwen3-Reranker"):
            label = f"reranker {model} {VAR_LABEL[var]}"
        else:
            label = f"qwen {_short(model)} {VAR_LABEL[var]}" + ("" if tag == "debias4" else f" [{tag}]")
        # nodebias / calibration runs are ablations of a debias4 run, not separate backends:
        # they get their own test family and stay out of the "every other backend" family.
        kind = "ablation" if tag in ABLATION_TAGS else "single"
        rows[label] = _row(v["results"], v["summary"]["avg_weighted_score"], "qwen_eval_results_45.json:" + key, kind)
        rows[label]["qwen_key"] = key
        rows[label]["device"] = str(v["summary"].get("device", "?"))
        qres[key] = rescore(v["results"])
        params[key] = v["summary"].get("params_b", 0.0)
    return rows, qres, params


def _from_results(res: dict, source: str, kind: str) -> dict:
    return _row(res, None, source, kind)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
_rng = random.Random(SEED)
BOOT = [[_rng.randrange(N) for _ in range(N)] for _ in range(N_BOOT)]


def boot_ci(xs):
    ms = sorted(mean([xs[i] for i in idx]) for idx in BOOT)
    return [pct(ms, 0.025), pct(ms, 0.975)]


def paired(a: dict, b: dict) -> dict:
    d = [x - y for x, y in zip(a["scores"], b["scores"])]
    return {
        "diff": mean(d),
        "ci95": boot_ci(d),
        "p_signflip_exact": signflip_p(d),
        "wins_ties_losses": [sum(x > 1e-12 for x in d), sum(abs(x) <= 1e-12 for x in d), sum(x < -1e-12 for x in d)],
        "action_diff": mean(a["action"]) - mean(b["action"]),
    }


def cascade_results(small: dict, big: dict, tau: float) -> tuple[dict, int]:
    out, deferred = {}, 0
    for a in ALARMS:
        if max(small[a]["probabilities"]["action"].values()) >= tau:
            out[a] = small[a]
        else:
            out[a] = big[a]
            deferred += 1
    return out, deferred


def select_idx(cands: list[list[float]], keep: list[int]) -> int:
    best, best_v = 0, None
    for j, sc in enumerate(cands):
        v = round(sum(sc[i] for i in keep), 9)
        if best_v is None or v > best_v:
            best, best_v = j, v
    return best


def loo(cands: list[list[float]]):
    opt = select_idx(cands, list(range(N)))
    held, picks = [], []
    for i in range(N):
        j = select_idx(cands, [k for k in range(N) if k != i])
        picks.append(j)
        held.append(cands[j][i])
    return opt, held, picks


# --------------------------------------------------------------------------
def main() -> None:
    rows, qres, params = load_backends()

    sanity = []
    for label, r in rows.items():
        m = round(mean(r["scores"]), 4)
        ok = abs(m - r["summary_avg"]) < 5e-5
        sanity.append({"backend": label, "recomputed": m, "summary": r["summary_avg"], "match": ok})

    notes = []
    for a, b in itertools.combinations(list(rows), 2):
        if rows[a]["scores"] == rows[b]["scores"] and rows[a]["action"] == rows[b]["action"]:
            notes.append(f"'{a}' and '{b}' have identical per-alarm scores and actions on all {N} alarms; "
                         "they are one data point, not two.")
    for label, r in rows.items():
        if r["kind"] == "ablation":
            base = rows.get(label.rsplit(" [", 1)[0])
            if base and base.get("device") != r.get("device"):
                notes.append(f"'{label}' ran on {r['device']} but its debias4 baseline ran on {base.get('device')}; "
                             "a 1.5B zero-shot re-run on MPS matched the L4 run on 266/270 decisions, so the "
                             "device effect is small but not zero.")

    # Qwen causal-LM runs (debias4) grouped by variant, for councils and cascades.
    groups: dict[str, list[str]] = {}
    for key in qres:
        model, variant, tag = key.split("|")
        if tag == "debias4":  # Qwen2.5 LLMs + Qwen3-Reranker (same as qwen_analysis.py)
            groups.setdefault(variant, []).append(model)

    # Cascades: every (small, big) pair per variant over the tau grid.
    loo_casc, all_c, all_names = [], [], []
    casc_rows: dict[str, dict] = {}
    for variant, models in groups.items():
        vl = VAR_LABEL[variant.replace("v2-", "")]
        for small, big in itertools.permutations(models, 2):
            ks, kb = f"{small}|{variant}|debias4", f"{big}|{variant}|debias4"
            if params[ks] >= params[kb]:
                continue
            cands, defs = [], []
            for t in TAUS:
                res, df = cascade_results(qres[ks], qres[kb], t)
                cands.append([res[a]["scoring"]["weighted_score"] for a in ALARMS])
                defs.append(df)
                all_c.append(cands[-1])
                all_names.append(f"{_short(small)}→{_short(big)} {vl} τ={t:.2f}")
            opt, held, picks = loo(cands)
            loo_casc.append({
                "pair": f"{_short(small)}→{_short(big)}", "variant": vl,
                "small_alone": mean(_qrow(rows, ks)["scores"]), "big_alone": mean(_qrow(rows, kb)["scores"]),
                "optimistic_tau": TAUS[opt], "optimistic_score": mean(cands[opt]), "optimistic_deferred": defs[opt],
                "loo_score": mean(held), "loo_taus": [TAUS[j] for j in picks],
                "optimism_gap": mean(cands[opt]) - mean(held),
            })
            if small.startswith("Qwen2.5-1.5B") and big.startswith("Qwen2.5-3B"):
                # The 8-alarm headline configuration, applied unchanged (τ fixed at 0.6, not re-tuned).
                res, df = cascade_results(qres[ks], qres[kb], 0.6)
                lab = f"qwen cascade 1.5B→3B τ=0.6 {vl}"
                rows[lab] = _from_results(res, f"post-hoc cascade ({df}/{N} deferred)", "cascade")
                casc_rows[lab] = {"deferred": df}
    loo_casc.sort(key=lambda x: -x["optimistic_score"])
    opt, held, picks = loo(all_c)
    loo_casc_joint = {
        "n_candidates": len(all_c), "optimistic_pick": all_names[opt], "optimistic_score": mean(all_c[opt]),
        "loo_score": mean(held), "loo_picks": sorted(set(all_names[j] for j in picks)),
        "optimism_gap": mean(all_c[opt]) - mean(held),
    }

    # Qwen councils per variant (all sizes) and LOO selection.
    councils: dict[str, dict] = {}
    for variant, models in groups.items():
        vl = VAR_LABEL[variant.replace("v2-", "")]
        for r in range(2, len(models) + 1):
            for combo in itertools.combinations(sorted(models), r):
                name = "council(" + "+".join(_short(m) for m in combo) + f") {vl}"
                councils[name] = _from_results(council([qres[f"{m}|{variant}|debias4"] for m in combo]),
                                               "post-hoc council", "council")
                councils[name]["size"] = r
    loo_council = []
    scopes = {VAR_LABEL[v.replace("v2-", "")]: [k for k in councils if k.endswith(" " + VAR_LABEL[v.replace("v2-", "")])]
              for v in groups}
    scopes["all variants"] = list(councils)
    for scope, names in scopes.items():
        if not names:
            continue
        names = sorted(names, key=lambda k: (councils[k]["size"], k))
        cands = [councils[k]["scores"] for k in names]
        o, h, p = loo(cands)
        loo_council.append({
            "scope": scope, "n_candidates": len(names), "optimistic_pick": names[o],
            "optimistic_score": mean(cands[o]), "loo_score": mean(h),
            "loo_picks": sorted(set(names[j] for j in p)), "optimism_gap": mean(cands[o]) - mean(h),
        })
    # Headline Qwen configurations named on the 8 alarms, carried over unchanged
    # (not re-selected on the 45), so they are a fair out-of-sample test.
    carried: dict[str, tuple] = {}
    hc = "council(Qwen2.5-0.5B+Qwen2.5-3B+Qwen3-Reranker-0.6B) zero-shot"
    if councils:
        best_council = max(councils, key=lambda k: (round(mean(councils[k]["scores"]), 9), -councils[k]["size"]))
        if best_council != hc:
            rows[f"qwen best {best_council} [selected in-sample]"] = councils[best_council]
        else:
            notes.append(f"The in-sample best Qwen council on the 45 alarms is the 8-alarm headline council "
                         f"({hc}), so it is listed once, under its headline name.")
    if hc in councils:
        carried["qwen council 0.5B+3B+reranker zero-shot [8-alarm headline]"] = (hc, "qwen Qwen2.5-3B zero-shot")
        rows["qwen council 0.5B+3B+reranker zero-shot [8-alarm headline]"] = councils[hc]
    if "qwen cascade 1.5B→3B τ=0.6 few-shot" in rows:
        carried["qwen cascade 1.5B→3B τ=0.6 few-shot"] = (None, "qwen Qwen2.5-3B few-shot")

    # ---- CI table
    ci_rows = []
    for label, r in rows.items():
        k = sum(r["action"])
        ci_rows.append({
            "backend": label, "kind": r["kind"], "source": r["source"],
            "mean_score": mean(r["scores"]), "score_ci95": boot_ci(r["scores"]),
            "action_correct": k, "action_acc": k / N, "action_ci95": boot_ci(r["action"]),
            "action_ci95_clopper_pearson": clopper_pearson(k, N),
            "per_alarm_scores": dict(zip(ALARMS, r["scores"])),
        })
    ci_rows.sort(key=lambda x: -x["mean_score"])

    # ---- Pairwise tests
    top = ci_rows[0]["backend"]
    qwen_singles = [l for l, r in rows.items() if r["kind"] == "single" and "qwen_key" in r and l.startswith("qwen ")]
    best_q = max(qwen_singles, key=lambda l: mean(rows[l]["scores"]))
    pairs: list[tuple[str, str, str]] = []
    seen = [rows[top]["scores"]]  # skip exact duplicates (e.g. strands few-shot == zero-shot)
    for x in ci_rows[1:]:
        if x["kind"] in ("single", "rules") and rows[x["backend"]]["scores"] not in seen:
            seen.append(rows[x["backend"]]["scores"])
            pairs.append((f"{top} vs every other single backend", top, x["backend"]))
    for v in ("few-shot", "few-shot-only", "contrastive"):
        for m in ("0.5B", "1.5B", "3B"):
            a, b = f"qwen Qwen2.5-{m} {v}", f"qwen Qwen2.5-{m} zero-shot"
            if a in rows and b in rows:
                pairs.append(("qwen prompt variant vs zero-shot", a, b))
    for tag in ABLATION_TAGS:
        for m in ("0.5B", "1.5B", "3B"):
            for v in ("zero-shot", "few-shot", "few-shot-only", "contrastive"):
                a, b = f"qwen Qwen2.5-{m} {v} [{tag}]", f"qwen Qwen2.5-{m} {v}"
                if a in rows and b in rows:
                    pairs.append((f"qwen ablation: {tag} vs debias4", a, b))
    for m_small, m_big in (("0.5B", "1.5B"), ("1.5B", "3B"), ("0.5B", "3B")):
        a, b = f"qwen Qwen2.5-{m_big} zero-shot", f"qwen Qwen2.5-{m_small} zero-shot"
        if a in rows and b in rows:
            pairs.append(("qwen model size (zero-shot)", a, b))
    for lab in casc_rows:
        vl = lab.rsplit(" ", 1)[1]
        for m in ("1.5B", "3B"):
            other = f"qwen Qwen2.5-{m} {vl}"
            if other in rows:
                pairs.append(("cascade vs its members", lab, other))
    for lab, (_, member) in carried.items():
        pairs.append(("8-alarm headline Qwen configs on 45", lab, member))
        pairs.append(("8-alarm headline Qwen configs on 45", lab, "jev zero-shot"))
    for o in ("strands zero-shot", "rules v2", "logreg", "bert"):
        if o in rows and best_q in rows:
            pairs.append(("best qwen vs reference backends", best_q, o))
    tests = [{"family": fam, "a": a, "b": b, **paired(rows[a], rows[b])} for fam, a, b in pairs]
    for fam in {t["family"] for t in tests}:
        fam_t = [t for t in tests if t["family"] == fam]
        for t, adj in zip(fam_t, holm([t["p_signflip_exact"] for t in fam_t])):
            t["p_holm_within_family"] = adj

    out = {
        "config": {"seed": SEED, "n_boot": N_BOOT, "n_alarms": N, "alarms": ALARMS, "weights": WEIGHTS, "taus": TAUS,
                   "ci": "95% percentile bootstrap over alarms", "test": "exact two-sided paired sign-flip"},
        "notes": notes, "sanity": sanity, "ci_table": ci_rows, "pairwise": tests,
        "loo_cascade": loo_casc, "loo_cascade_joint_pair_and_tau": loo_casc_joint, "loo_council": loo_council,
        "best_qwen_single": best_q, "top_backend": top,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    OUT_MD.write_text(render_md(out))
    print(OUT_MD.read_text())


def _qrow(rows: dict, qkey: str) -> dict:
    return next(r for r in rows.values() if r.get("qwen_key") == qkey)


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def render_md(o: dict) -> str:
    n = o["config"]["n_alarms"]
    L = [f"# Significance of the {n}-alarm test-set benchmark", "",
         f"All backends were scored on the same {n} test alarms (few-shot examples come only from the separate "
         f"few-shot pool). CIs: {o['config']['n_boot']:,} bootstrap resamples of the alarms (seed {o['config']['seed']}), "
         f"95% percentile. Tests: exact two-sided paired sign-flip permutation over all 2^{n} sign patterns (counted "
         "exactly by integer convolution), Holm-adjusted within each family. Rows marked post-hoc were built from "
         "saved probabilities with P(yes) ≥ 0.5; Strands, Jev and Kev rows are as published (P(yes) ≥ 0.3).", ""]
    if o["notes"]:
        L += ["**Data notes**", ""] + [f"- {x}" for x in o["notes"]] + [""]
    bad = [s for s in o["sanity"] if not s["match"]]
    L += [f"**Sanity check:** recomputed means match each file's `avg_weighted_score` to 4 dp for "
          f"{len(o['sanity']) - len(bad)}/{len(o['sanity'])} rows."
          + ("" if not bad else " Mismatches: " + "; ".join(f"{s['backend']} {s['recomputed']} vs {s['summary']}" for s in bad)), ""]

    L += ["## 1. Mean score and action accuracy with 95% CIs", "",
          "| Backend | Mean score | 95% CI | Actions | 95% bootstrap CI | 95% exact (Clopper-Pearson) |",
          "|---|---|---|---|---|---|"]
    for r in o["ci_table"]:
        L.append(f"| {r['backend']} | {r['mean_score']:.4f} | {ci(r['score_ci95'])} | {r['action_correct']}/{n} | "
                 f"{ci(r['action_ci95'])} | {ci(r['action_ci95_clopper_pearson'])} |")

    L += ["", "## 2. Paired tests (A − B, per-alarm weighted score)", "",
          "| Family | A | B | Diff | 95% paired-bootstrap CI | p (exact sign-flip) | p Holm | W/T/L | Δ action acc |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t in o["pairwise"]:
        w = t["wins_ties_losses"]
        L.append(f"| {t['family']} | {t['a']} | {t['b']} | {t['diff']:+.4f} | {ci(t['ci95'])} | "
                 f"{t['p_signflip_exact']:.4f} | {t['p_holm_within_family']:.4f} | {w[0]}/{w[1]}/{w[2]} | {t['action_diff']:+.3f} |")

    L += ["", "## 3. Honest cascades: leave-one-alarm-out τ selection", "",
          f"τ ∈ {{0.30, 0.35, …, 0.90}}; for each held-out alarm τ is chosen on the other {n - 1} (max mean score, "
          f"ties → smaller τ). Optimistic = best τ chosen on all {n}. Tag debias4; small = fewer parameters.", "",
          "| Pair | Variant | Small alone | Big alone | Optimistic τ | Optimistic score | LOO score | Optimism gap |",
          "|---|---|---|---|---|---|---|---|"]
    for c in o["loo_cascade"]:
        L.append(f"| {c['pair']} | {c['variant']} | {c['small_alone']:.4f} | {c['big_alone']:.4f} | "
                 f"{c['optimistic_tau']:.2f} ({c['optimistic_deferred']}/{n} deferred) | {c['optimistic_score']:.4f} | "
                 f"{c['loo_score']:.4f} | {c['optimism_gap']:+.4f} |")
    j = o["loo_cascade_joint_pair_and_tau"]
    L += ["", f"**Joint selection of (pair, variant, τ)** over all {j['n_candidates']} cascade candidates: optimistic "
          f"`{j['optimistic_pick']}` = {j['optimistic_score']:.4f}; leave-one-alarm-out = {j['loo_score']:.4f} "
          f"(gap {j['optimism_gap']:+.4f})."]
    L += ["", "## 4. Honest Qwen councils: leave-one-alarm-out selection", "",
          "| Scope | Candidates | Optimistic pick | Optimistic score | LOO score | Optimism gap |", "|---|---|---|---|---|---|"]
    for c in o["loo_council"]:
        L.append(f"| {c['scope']} | {c['n_candidates']} | {c['optimistic_pick']} | {c['optimistic_score']:.4f} | "
                 f"{c['loo_score']:.4f} | {c['optimism_gap']:+.4f} |")
    widths = [r["score_ci95"][1] - r["score_ci95"][0] for r in o["ci_table"]]
    L += ["", f"Resolution: mean-score CIs here are {min(widths):.2f}–{max(widths):.2f} wide (vs 0.16–0.38 on the "
          "8 alarms), and action accuracy moves in 1/45 steps.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
