"""Plain fine-tuned ModernBERT baseline for the Watcher.

The proposal's "Plain fine-tuned encoder" row: the same ModernBERT backbone
as Laya, but with a *standard* classification head per question (fixed label
sets, hard-label cross-entropy) and no typed interface — the question and its
options are never written into the input.  Comparing it with Laya shows
whether the typed design itself adds value.

Modules:
    data      synthetic train/val/test splits (same generator as Laya) + text serialization
    model     ModernBERT encoder + 6 linear heads + per-head temperature
    train     fine-tuning + temperature scaling
    backend   DecisionBackend for the Watcher (provider "bert")
"""

HEADS = ["action", "failure_mode", "failure_code", "urgency", "covered_by_wo", "same_root_cause"]
