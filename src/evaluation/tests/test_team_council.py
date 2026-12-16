"""Tests for the cross-team council and the 45-alarm significance helpers.

They read the saved results in ``results/`` (no model inference) and pin the
published 8-alarm council numbers so later result-file changes cannot
silently move them.
"""

from __future__ import annotations

import itertools
import json
import sys

import pytest

from evaluation import team_council as tc


def _brute(diffs):
    obs = abs(sum(diffs))
    hits = sum(
        abs(sum(s * d for s, d in zip(signs, diffs))) >= obs - 1e-12
        for signs in itertools.product((1, -1), repeat=len(diffs))
    )
    return hits / 2 ** len(diffs)


@pytest.mark.parametrize("diffs", [
    [0.1, -0.05, 0.2, 0.0, 0.0375, -0.1125, 0.25, 0.05],
    [0.0] * 8,
    [0.3125, 0.3125, -0.3125, 0.125, 0.2, 0.0, -0.05, 0.4, 0.1],
])
def test_signflip_matches_brute_force(diffs):
    assert tc.signflip(diffs) == pytest.approx(_brute(diffs))


def test_signflip_scales_to_45():
    p = tc.signflip([0.01] * 45)  # all positive: only the 2 extreme patterns qualify
    assert p == pytest.approx(2 / 2 ** 45)


def _run(monkeypatch, tmp_path, *argv):
    monkeypatch.setattr(sys, "argv", ["team_council.py", *argv])
    monkeypatch.setattr(tc, "OUT_DIR", tmp_path)
    tc.main()
    return {f.name: f.read_text() for f in tmp_path.iterdir()}


def test_legacy_council_reproduces_published_numbers(monkeypatch, tmp_path, capsys):
    out = json.loads(_run(monkeypatch, tmp_path)["team_council.json"])
    assert out["n_alarms"] == 8
    assert out["reference_score_published"] == pytest.approx(0.8578, abs=1e-4)
    pre = {" + ".join(r["members"]): r for r in out["pre_registered"]}
    assert pre["strands few-shot + jev zero-shot"]["score"] == pytest.approx(0.9016, abs=1e-3)
    assert pre["strands few-shot + jev zero-shot + kev few-shot-only"]["score"] == pytest.approx(0.9062, abs=1e-3)
    assert out["loo_selected"]["score"] == pytest.approx(0.883, abs=1e-3)


def test_45_alarm_council_runs_on_full_test_set(monkeypatch, tmp_path, capsys):
    out = json.loads(_run(monkeypatch, tmp_path, "--all")["team_council_45_vs_jev.json"])
    assert out["n_alarms"] == 45
    assert out["reference"] == "jev zero-shot"
    assert len(out["singles_yes_at_0.5"]) == len(tc.FULL_45["backends"])
    for r in out["pre_registered"]:
        assert set(r["members"]) <= set(tc.FULL_45["backends"])
        assert 0.0 <= r["vs_reference_p"] <= 1.0
        lo, hi = r["vs_reference_ci95"]
        assert lo <= r["vs_reference_diff"] <= hi


def test_significance_45_recomputes_every_published_mean(monkeypatch, tmp_path, capsys):
    from evaluation import significance_45 as s45

    monkeypatch.setattr(s45, "OUT_JSON", tmp_path / "s.json")
    monkeypatch.setattr(s45, "OUT_MD", tmp_path / "s.md")
    s45.main()
    out = json.loads((tmp_path / "s.json").read_text())
    assert out["config"]["n_alarms"] == 45
    assert all(s["match"] for s in out["sanity"]), [s for s in out["sanity"] if not s["match"]]
    for t in out["pairwise"]:
        assert 0.0 <= t["p_signflip_exact"] <= t["p_holm_within_family"] <= 1.0
