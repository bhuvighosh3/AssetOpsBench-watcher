"""Data-driven loader for the alarm triage evaluation dataset.

Replaces all hardcoded ALARMS / GROUND_TRUTHS / FAILURE_MODES / etc. with
files read from ``src/couchdb/scenarios_data/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = ROOT / "src" / "couchdb" / "scenarios_data"

LEGACY_IDS = [
    "ALR-CH6-001", "ALR-CH6-002", "ALR-CH6-003", "ALR-CH6-004",
    "ALR-P3-001", "ALR-P3-002", "ALR-MP1-001", "ALR-MP1-002",
]


def _load_alarms(data_root: Path) -> dict[str, dict]:
    """Load all alarm records from ``shared/alert/alarms_*.json``."""
    alert_dir = data_root / "shared" / "alert"
    alarms: dict[str, dict] = {}
    for path in sorted(alert_dir.glob("alarms_*.json")):
        if path.name == "alarms_fewshot.json":
            continue
        for record in json.loads(path.read_text()):
            aid = record["alert_id"]
            alarms[aid] = record
    return alarms


def _load_fewshot_alarms(data_root: Path) -> dict[str, dict]:
    """Load few-shot-only alarms from ``shared/alert/alarms_fewshot.json``."""
    path = data_root / "shared" / "alert" / "alarms_fewshot.json"
    if not path.exists():
        return {}
    return {r["alert_id"]: r for r in json.loads(path.read_text())}


def _load_ground_truths(data_root: Path) -> dict[str, dict]:
    """Load ground truths from ``scenario_triage_*/groundtruth.txt``."""
    gts: dict[str, dict] = {}
    for d in sorted(data_root.glob("scenario_triage_*")):
        gt_path = d / "groundtruth.txt"
        if not gt_path.exists():
            continue
        gt = json.loads(gt_path.read_text())
        aid = gt["alarm_id"]
        src = gt.get("same_root_cause", False)
        if isinstance(src, dict):
            gt["same_root_cause"] = src.get("yes", False)
        gts[aid] = {k: v for k, v in gt.items() if k != "alarm_id"}
    return gts


def _load_failure_modes(data_root: Path) -> dict[str, list[str]]:
    """Load failure modes per equipment class from FMEA data."""
    path = data_root / "shared" / "fmea" / "failure_modes_expanded.json"
    records = json.loads(path.read_text())
    return {r["asset_class"]: r["failure_modes"] for r in records}


def _load_failure_codes(data_root: Path) -> dict[str, str]:
    """Load failure codes from CSV."""
    path = data_root / "shared" / "failure_code" / "failure_code_sample.csv"
    codes: dict[str, str] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            codes[row["code"]] = row["description"]
    return codes


def _load_work_orders(data_root: Path) -> list[dict]:
    """Load work orders from CSV."""
    path = data_root / "shared" / "work_order" / "workorders.csv"
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _load_alarm_rules(data_root: Path) -> list[dict]:
    """Load alarm rules from JSON."""
    path = data_root / "shared" / "alert" / "alarm_rules.json"
    return json.loads(path.read_text())


def _load_equipment_profiles(data_root: Path) -> list[dict]:
    """Load asset profiles from IoT data."""
    path = data_root / "shared" / "iot" / "asset_profile_sample.json"
    return json.loads(path.read_text())


def _load_split(data_root: Path) -> dict | None:
    """Load train/test split if it exists."""
    path = data_root / "shared" / "alert" / "split.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_triage_dataset(
    data_root: Path | None = None,
    split: str = "test",
    legacy_only: bool = False,
) -> dict:
    """Load the triage evaluation dataset from data files.

    Parameters
    ----------
    data_root : Path, optional
        Root of the scenarios_data directory.
    split : str
        Which alarm IDs to include: ``"test"`` (scored alarms only),
        ``"fewshot"`` (few-shot pool only), or ``"all"`` (both).
    legacy_only : bool
        If True, restrict to the original 8 alarm IDs regardless of split.

    Returns
    -------
    dict with keys: alarms, ground_truths, fewshot_pool, test_set,
    failure_modes, failure_codes, work_orders, alarm_rules,
    equipment_profiles, fewshot_alarms.
    """
    if data_root is None:
        data_root = DEFAULT_DATA_ROOT

    all_alarms = _load_alarms(data_root)
    fewshot_alarms = _load_fewshot_alarms(data_root)
    ground_truths = _load_ground_truths(data_root)
    failure_modes = _load_failure_modes(data_root)
    failure_codes = _load_failure_codes(data_root)
    work_orders = _load_work_orders(data_root)
    alarm_rules = _load_alarm_rules(data_root)
    equipment_profiles = _load_equipment_profiles(data_root)

    split_data = _load_split(data_root)

    if split_data is not None:
        fewshot_pool = split_data["fewshot_pool"]
        test_set = split_data["test_set"]
        # Validate no contamination
        overlap = set(fewshot_pool) & set(test_set)
        if overlap:
            raise ValueError(
                f"Split contamination: {overlap} appear in both fewshot_pool and test_set"
            )
    else:
        fewshot_pool = []
        test_set = list(all_alarms.keys())

    if legacy_only:
        test_set = [a for a in LEGACY_IDS if a in all_alarms]
        fewshot_pool = []

    if split == "test":
        alarms = {k: v for k, v in all_alarms.items() if k in test_set}
    elif split == "fewshot":
        alarms = {k: v for k, v in fewshot_alarms.items() if k in fewshot_pool}
    elif split == "all":
        alarms = {**all_alarms, **fewshot_alarms}
    else:
        raise ValueError(f"Unknown split: {split!r}")

    return {
        "alarms": alarms,
        "ground_truths": {k: v for k, v in ground_truths.items() if k in alarms},
        "fewshot_pool": fewshot_pool,
        "fewshot_alarms": fewshot_alarms,
        "test_set": test_set,
        "failure_modes": failure_modes,
        "failure_codes": failure_codes,
        "work_orders": work_orders,
        "alarm_rules": alarm_rules,
        "equipment_profiles": equipment_profiles,
    }
