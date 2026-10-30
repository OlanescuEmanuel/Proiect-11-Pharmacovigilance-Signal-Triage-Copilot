"""
Step 4 - common data loading and evaluation, used by every model of the team.

In a notebook (from software-solution/stage2/):

    from evaluate import load_stage2, evaluate, baselines, compare

    X_train, y_train, X_val, y_val, X_test, y_test = load_stage2()
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]          # probability that the pair is a real signal
    my_results = evaluate(y_test, scores)
    compare({"My model": my_results, **baselines("test")})

Run it directly to see the results of the classic (non-AI) baselines:

    python evaluate.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

DATA = Path(__file__).resolve().parents[2] / "data"

# The inputs of the models: one row per drug-event pair (see build_features.py).
FEATURES = ["log_a", "log_prr", "log_ror", "log_ror_lo", "ic", "log_chi2",
            "serious_pct", "death_pct", "trend_12m", "log_n_drug"]


def load_split(stage="stage2"):
    """All columns of the pairs, with the split they belong to (train / val / test / unused)."""
    data = pd.read_csv(DATA / "omop_features.csv")
    splits = pd.read_csv(DATA / "splits.csv")
    return data.merge(splits, on="pair_id")[lambda d: d[f"split_{stage}"] != "unused"]


def load_stage2(features=FEATURES):
    """X (features) and y (labels: 1 = real signal, 0 = not) for train, validation and test."""
    data = load_split("stage2")
    parts = [data[data.split_stage2 == name] for name in ("train", "val", "test")]
    return tuple(item for part in parts for item in (part[features], part["label"]))


def precision_at_k(y_true, y_score, k):
    """Share of real signals among the k pairs with the highest score (the top of the triage list)."""
    top = np.argsort(-np.asarray(y_score), kind="stable")[:k]
    return float(np.asarray(y_true)[top].mean())


def evaluate(y_true, y_score, y_pred=None, k=10):
    """
    Metrics of one model on one split.

    y_score - the model's score for every pair (higher = more likely a real signal), used for the
              ranking metrics (ROC-AUC, PR-AUC, Precision@k)
    y_pred  - the yes/no decision (default: score >= 0.5), used for precision, recall and F1
    """
    y_true, y_score = np.asarray(y_true), np.asarray(y_score, dtype=float)
    y_pred = (y_score >= 0.5).astype(int) if y_pred is None else np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        f"precision@{k}": precision_at_k(y_true, y_score, k),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def baselines(split="test", stage="stage2"):
    """
    The classic methods the AI models must beat, on the same pairs:
    - Evans rule: signal if at least 3 cases, PRR >= 2 and chi-square >= 4 (yes/no only);
    - ROR ranking: pairs ordered by ROR alone, signal if ROR >= 2.
    """
    data = load_split(stage)
    part = data[data[f"split_{stage}"] == split]
    return {
        "Evans rule (baseline)": evaluate(part["label"], part["evans_signal"], part["evans_signal"]),
        "ROR ranking (baseline)": evaluate(part["label"], part["log_ror"], (part["ror"] >= 2).astype(int)),
    }


def compare(results):
    """Table with one row per model, for the notebooks and the report."""
    return pd.DataFrame(results).T.round(3)


if __name__ == "__main__":
    for split in ("val", "test"):
        print(f"\n=== Classic baselines on the Stage 2 {split} set ===")
        print(compare(baselines(split)).to_string())
