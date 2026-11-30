"""
Step 4 - common data loading and evaluation, used by every model of the team.

Stage 2 (200 pairs) - in a notebook from software-solution/stage2/:

    from evaluate import load_stage2, evaluate, baselines, compare

    X_train, y_train, X_val, y_val, X_test, y_test = load_stage2()
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]          # probability that the pair is a real signal
    compare({"My model": evaluate(y_test, scores), **baselines("test")})

Stage 3 (all 399 pairs), with 95% confidence intervals - in a notebook from software-solution/stage3/:

    import sys; sys.path.insert(0, "../stage2")
    from evaluate import load_stage3, evaluate_ci, baselines_ci, compare_ci, compare_two

    X_train, y_train, X_val, y_val, X_test, y_test = load_stage3()
    ...
    compare_ci({"My model": evaluate_ci(y_test, scores), **baselines_ci("test", "stage3")})
    compare_two(y_test, scores_model_a, scores_model_b)     # do two models really differ?

External test (Stage 3) - the EU-ADR reference set, pairs that are NOT in OMOP (86 pairs, 54 of them
on 6 outcomes the models never saw). The model is trained on OMOP only, then:

    X_ext, y_ext = load_euadr()                            # or load_euadr(new_outcomes_only=True)
    compare_ci({"My model": evaluate_ci(y_ext, model.predict_proba(X_ext)[:, 1]), **baselines_euadr_ci()})

Run it directly to see the results of the classic (non-AI) baselines:

    python evaluate.py
"""

from pathlib import Path

import pickle
import time
from sklearn.base import clone
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

DATA = Path(__file__).resolve().parents[2] / "data"

# The inputs of the models: one row per drug-event pair (see build_features.py).
FEATURES = ["log_a", "log_prr", "log_ror", "log_ror_lo", "ic", "log_chi2",
            "serious_pct", "death_pct", "trend_12m", "log_n_drug"]

# Stage 4 features. suspect_pct is left out: openFDA cannot tie the "suspect" role to OUR drug (it matches
# reports where ANY drug is suspect), so it is ~100% for every pair and carries no information.
FEATURES_NEW = [
    "indication_pct", "age_under40_pct",
    "hosp_pct", "lifethreat_pct", "physician_pct", "n_countries"
]
FEATURES_STAGE4 = FEATURES + FEATURES_NEW


def load_split(stage="stage2"):
    """All columns of the pairs, with the split they belong to (train / val / test / unused)."""
    data = pd.read_csv(DATA / "omop_features.csv")
    splits = pd.read_csv(DATA / "splits.csv")
    return data.merge(splits, on="pair_id")[lambda d: d[f"split_{stage}"] != "unused"]


def load_stage(stage, features=FEATURES):
    """X (features) and y (labels: 1 = real signal, 0 = not) for train, validation and test."""
    data = load_split(stage)
    parts = [data[data[f"split_{stage}"] == name] for name in ("train", "val", "test")]
    return tuple(item for part in parts for item in (part[features], part["label"]))


def load_stage2(features=FEATURES):
    """Stage 2: the balanced sample of 200 pairs (120 / 40 / 40)."""
    return load_stage("stage2", features)


def load_stage3(features=FEATURES):
    """Stage 3: all 399 pairs of the OMOP reference set (239 / 80 / 80)."""
    return load_stage("stage3", features)

def load_stage4(features=FEATURES_STAGE4):
    """Stage 4: all 399 OMOP pairs (same split as Stage 3) with old + new features."""
    return load_stage("stage3", features)


def load_euadr_pairs(new_outcomes_only=False):
    """All columns of the EU-ADR external test pairs (the 7 pairs also in OMOP are left out)."""
    data = pd.read_csv(DATA / "euadr_features.csv")
    data = data[data["in_omop"] == 0]
    return data[data["new_outcome"] == 1] if new_outcomes_only else data


def load_euadr(features=FEATURES, new_outcomes_only=False):
    """X and y of the EU-ADR external test set (never used for training or for choosing hyperparameters)."""
    data = load_euadr_pairs(new_outcomes_only)
    return data[features], data["label"]


def precision_at_k(y_true, y_score, k):
    """
    Share of real signals among the k pairs with the highest score (the top of the triage list).
    Ties at the cut-off are broken at random in expectation: the pairs tied with the k-th score
    count with the share of real signals among them. Without this, a yes/no method such as the
    Evans rule (many identical scores) would depend on the order of the rows.
    """
    y_true, y_score = np.asarray(y_true, dtype=float), np.asarray(y_score, dtype=float)
    k = min(k, len(y_score))
    threshold = np.sort(y_score)[::-1][k - 1]
    above, tied = y_score > threshold, y_score == threshold
    from_tied = k - int(above.sum())
    return float((y_true[above].sum() + from_tied * y_true[tied].mean()) / k)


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


def _bootstrap_samples(y_true, n_boot, seed):
    """Indices of n_boot resamples (with replacement) that contain both classes."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() != y_true[idx].max():      # ROC-AUC needs both real and not-real pairs
            yield idx


def evaluate_ci(y_true, y_score, y_pred=None, k=10, n_boot=1000, seed=42):
    """
    Like evaluate(), plus a 95% confidence interval for every metric (bootstrap: the test pairs are
    resampled with replacement n_boot times and the metric is recomputed each time; the interval is
    the 2.5th - 97.5th percentile). Returns {metric: (value, low, high)}.
    """
    y_true, y_score = np.asarray(y_true), np.asarray(y_score, dtype=float)
    y_pred = (y_score >= 0.5).astype(int) if y_pred is None else np.asarray(y_pred)
    point = evaluate(y_true, y_score, y_pred, k)
    metrics = ["precision", "recall", "f1", "roc_auc", "pr_auc", f"precision@{k}"]
    samples = {m: [] for m in metrics}
    for idx in _bootstrap_samples(y_true, n_boot, seed):
        values = evaluate(y_true[idx], y_score[idx], y_pred[idx], k)
        for m in metrics:
            samples[m].append(values[m])
    return {m: (point[m], *np.percentile(samples[m], [2.5, 97.5])) for m in metrics}


def compare_two(y_true, score_a, score_b, metric="roc_auc", n_boot=1000, seed=42):
    """
    Do two models really differ? Paired bootstrap: both models are evaluated on the SAME resampled
    pairs; returns the difference (a - b), its 95% interval and the share of resamples where a is better.
    If the interval contains 0, the difference is not statistically clear.
    """
    y_true = np.asarray(y_true)
    score_a, score_b = np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)
    diff = evaluate(y_true, score_a)[metric] - evaluate(y_true, score_b)[metric]
    diffs = [evaluate(y_true[i], score_a[i])[metric] - evaluate(y_true[i], score_b[i])[metric]
             for i in _bootstrap_samples(y_true, n_boot, seed)]
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"metric": metric, "difference": diff, "ci_low": low, "ci_high": high,
            "a_better_share": float(np.mean(np.array(diffs) > 0)),
            "clear_difference": bool(low > 0 or high < 0)}


def _baselines(part, metric_fn, **kwargs):
    """
    The classic methods the AI models must beat, on the same pairs:
    - Evans rule: signal if at least 3 cases, PRR >= 2 and chi-square >= 4 (yes/no only);
    - ROR ranking: pairs ordered by ROR alone, signal if ROR >= 2.
    """
    return {
        "Evans rule (baseline)": metric_fn(part["label"], part["evans_signal"], part["evans_signal"], **kwargs),
        "ROR ranking (baseline)": metric_fn(part["label"], part["log_ror"], (part["ror"] >= 2).astype(int), **kwargs),
    }


def baselines(split="test", stage="stage2"):
    """The classic baselines on one split (see _baselines)."""
    data = load_split(stage)
    return _baselines(data[data[f"split_{stage}"] == split], evaluate)


def baselines_ci(split="test", stage="stage3", n_boot=1000, seed=42):
    """The classic baselines with 95% confidence intervals (see evaluate_ci)."""
    data = load_split(stage)
    return _baselines(data[data[f"split_{stage}"] == split], evaluate_ci, n_boot=n_boot, seed=seed)


def baselines_euadr_ci(new_outcomes_only=False, n_boot=1000, seed=42):
    """The classic baselines on the EU-ADR external test set, with 95% confidence intervals."""
    return _baselines(load_euadr_pairs(new_outcomes_only), evaluate_ci, n_boot=n_boot, seed=seed)


def compare(results):
    """Table with one row per model, for the notebooks and the report."""
    return pd.DataFrame(results).T.round(3)


def compare_ci(results):
    """Table "value [low-high]" per model and metric, from evaluate_ci results."""
    return pd.DataFrame({name: {m: f"{v:.3f} [{lo:.2f}-{hi:.2f}]" for m, (v, lo, hi) in metrics.items()}
                         for name, metrics in results.items()}).T


def model_cost(model, X, y=None, n_repeats=50):
    """
    Model size (KB), training time (ms, if y is provided), and prediction time per pair (ms).
    """
    train_ms = None
    if y is not None:
        m = clone(model)
        t0 = time.perf_counter()
        m.fit(X, y)
        train_ms = (time.perf_counter() - t0) * 1000
        model = m

    size_kb = len(pickle.dumps(model)) / 1024

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        model.predict_proba(X)
    predict_ms_per_pair = ((time.perf_counter() - t0) * 1000) / (n_repeats * len(X))

    return {
        "size_kb": round(size_kb, 2),
        "train_time_ms": round(train_ms, 2) if train_ms is not None else None,
        "predict_ms_per_pair": round(predict_ms_per_pair, 4),
    }


if __name__ == "__main__":
    for split in ("val", "test"):
        print(f"\n=== Classic baselines on the Stage 2 {split} set ===")
        print(compare(baselines(split)).to_string())
    print("\n=== Classic baselines on the Stage 3 test set (95% confidence intervals) ===")
    print(compare_ci(baselines_ci("test", "stage3")).to_string())
    print("\n=== Classic baselines on the EU-ADR external test (86 pairs not in OMOP) ===")
    print(compare_ci(baselines_euadr_ci()).to_string())
    print("\n=== ... only the 54 pairs on outcomes that are not in OMOP ===")
    print(compare_ci(baselines_euadr_ci(new_outcomes_only=True)).to_string())
