"""Tests for the plain-BERT data pipeline (no model download, no GPU)."""

from __future__ import annotations

import pytest

# laya/__init__ imports torch, and the data module reuses Laya's generator.
pytest.importorskip("torch")
pytest.importorskip("transformers")

from bert_baseline import HEADS  # noqa: E402
from bert_baseline import data  # noqa: E402


@pytest.fixture(scope="module")
def records():
    return data.build_records(n_alarms=200, seed=7)


def test_every_label_is_in_the_fixed_vocab(records):
    vocab = data.label_vocab()
    for r in records:
        for h in HEADS:
            assert r["labels"][h] in vocab[h], (h, r["labels"][h])


def test_laya_format_has_no_question_or_options(records):
    text = data.serialize_context(records[0]["context"], "laya")
    for marker in ("[QUESTION]", "[TYPE]", "[OPTIONS]", "[RANGE]"):
        assert marker not in text
    assert text.startswith("[DESCRIPTION]")
    assert "[EQUIPMENT]" in text and "[SENSORS]" in text


def test_full_format_adds_fields_the_labels_depend_on(records):
    r = next(r for r in records if r["context"]["open_work_orders"] and r["context"]["other_active_alarms"])
    laya = data.serialize_context(r["context"], "laya")
    full = data.serialize_context(r["context"], "full")
    assert full.startswith(laya)
    assert "[WO_DETAILS]" in full and "failurecode=" in full
    assert "[OTHER_ALARM_DETAILS]" in full


def test_splits_are_by_alarm_and_disjoint(tmp_path):
    counts = data.write_splits(str(tmp_path), n_alarms=100, seed=1)
    assert counts == {"train": 80, "val": 10, "test": 10}
    ids = {s: {r["alarm_id"] for r in data.read_jsonl(tmp_path / f"{s}.jsonl")} for s in counts}
    assert not (ids["train"] & ids["test"]) and not (ids["train"] & ids["val"])


def test_benchmark_context_fills_rule_id_and_related_alarms():
    from evaluation import strands_benchmark

    bench = strands_benchmark.load()
    ctx = data.context_from_benchmark("ALR-CH6-002", bench.ALARMS["ALR-CH6-002"], bench.ALARMS)
    assert ctx["alarm"]["rule_id"] == "RULE_CH_EFF_DROP"
    assert ctx["open_work_orders"] and ctx["other_active_alarms"][0]["alert_id"] == "ALR-CH6-001"
    for fm in bench.FAILURE_MODES["chiller"]:
        assert fm in data.label_vocab()["failure_mode"]


def test_head_for_question_ids():
    from bert_baseline.backend import head_for

    assert head_for("action") == "action"
    assert head_for("ALR-CH6-001_same_root_cause") == "same_root_cause"
    with pytest.raises(ValueError):
        head_for("nonsense")
