"""Classical ML baselines for the Watcher: logistic regression and gradient boosting.

The proposal's "Classical models" row: cheap, well-understood models on
hand-built alarm features (severity, state, alarm history, rule, equipment
class, description words, work-order and related-alarm signals).  One model
per triage question, trained on the same synthetic alarms as the plain
ModernBERT baseline (``bert_baseline.data``), and scored on the team's
45-alarm benchmark through the same ``DecisionBackend`` interface.

Modules:
    features  alarm context -> feature dict (no ML libraries needed)
    train     fit + save one model per question (``logreg`` or ``gboost``)
    backend   DecisionBackend for the Watcher (providers ``logreg``, ``gboost``)
"""

HEADS = ["action", "failure_mode", "failure_code", "urgency", "covered_by_wo", "same_root_cause"]
MODEL_KINDS = ["logreg", "gboost"]
