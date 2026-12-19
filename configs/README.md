# Configuration

Runs are configured with command-line flags and a few small config files that live next to the code that reads them. This page lists where each setting is, so every reported number can be traced to its configuration.

| Setting | Where it lives |
|---|---|
| Benchmark (45 test alarms, ground truths, equipment profiles, work orders) | `src/couchdb/scenarios_data/scenario_triage_*/`, `src/couchdb/scenarios_data/shared/` |
| Separate 8-alarm few-shot pool | loaded by `src/evaluation/alarm_loader.py`, which refuses test alarms as examples |
| Scoring weights (action 0.25, failure mode 0.20, failure code 0.15, urgency 0.15, work order 0.15, root cause 0.10) | `src/evaluation/triage_common.py` |
| Prompt variants (zero-shot, few-shot, few-shot-only, contrastive) | `--variant` / positional variant names of each `src/evaluation/*_eval.py` |
| Qwen debiasing (`--perms`, default 4; `--perms 1` turns it off), calibration (`--calibrate`), KV-memory budget (`QWEN_KV_BUDGET_GB`, default 1.0) | `src/evaluation/qwen_eval.py`, `src/jev/qwen_backend.py` |
| Laya training (epochs, batch size, learning rate) | `src/laya/config/train_default.yaml` (GPU), `src/laya/config/train_cpu_fast.yaml` (CPU) |
| Councils and cascades (members, τ) | `src/evaluation/team_council.py`, `src/evaluation/team_council_45.py`, `src/evaluation/qwen_eval.py` |
| Bootstrap and permutation settings (10,000 resamples, seed 20261215, exact sign-flip) | `src/evaluation/significance_45.py` |
| Gate thresholds (margin 0.0–0.5) | `src/evaluation/jev_selective_eval.py` |
| Dependencies | `pyproject.toml`, `uv.lock`, `requirements.txt` |

Exact commands for every run are in the README, Section 6.
