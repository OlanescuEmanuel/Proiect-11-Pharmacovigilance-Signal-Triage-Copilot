"""
Stage 3 model comparison, used by the "Stage 3" tab of the "Model comparison" page of the app.

The final model of each Stage 3 notebook (same hyperparameters, same seed) is retrained on the
Stage 3 train split (239 pairs) and scored on three test sets, next to the classic baselines:
the OMOP test split (80 pairs), the EU-ADR external test (86 pairs) and its 54 pairs on outcomes
that are not in OMOP. Training takes a few seconds; the app caches the result.

The 95% confidence intervals and the paired tests are bootstrap results (1000 resamples each, a few
minutes in total), so they are NOT computed in the app: this file, run as a script, writes them to
data/stage3_results.json and the app only reads that file.

    python model_comparison_stage3.py        # recompute data/stage3_results.json

Final hyperparameters (chosen on the validation split in the notebooks):
- Logistic Regression: L1, C = 0.1                   (stage3/logistic_regression.ipynb)
- Random Forest: max_depth = 3, n_estimators = 200   (stage3/random_forest.ipynb)
- MLP: one hidden layer of 32 neurons, alpha = 0.01  (stage3/mlp.ipynb)
The decision threshold is the team's common one, 0.3.
"""

import json
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "stage2"))
from evaluate import (FEATURES, compare_two, evaluate, evaluate_ci, load_euadr_pairs,  # noqa: E402
                      load_split, load_stage3)

RESULTS_FILE = Path(__file__).resolve().parent.parent / "data" / "stage3_results.json"
THRESHOLD = 0.3

MODELS = {
    "Logistic Regression (L1, C=0.1)": lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, l1_ratio=1.0, solver="saga", max_iter=10000, random_state=42)),
    "Random Forest (depth 3, 200 trees)": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=3, random_state=42),
    "MLP (32 neurons, alpha=0.01)": lambda: make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32,), alpha=0.01, activation="relu", solver="adam",
                      max_iter=2000, random_state=42)),
}
BASELINES = ["Evans rule (baseline)", "ROR ranking (baseline)"]
TEST_SETS = {                                 # key in the results file -> label in the app
    "omop_test": "OMOP test (80 pairs)",
    "euadr": "EU-ADR external test (86 pairs)",
    "euadr_new": "EU-ADR, new outcomes only (54 pairs)",
}
CI_METRICS = ["precision", "recall", "f1", "roc_auc", "pr_auc", "precision@10"]


def run():
    """
    Returns {test set key: (pairs, scores)}:
    pairs  - the test pairs (drug, outcome, label, ...)
    scores - {model or baseline name: score of every pair}, same order as the pairs
    """
    X_train, y_train, *_ = load_stage3()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # sklearn 1.8 warns that l1_ratio without penalty will change meaning later
        fitted = {name: make().fit(X_train, y_train) for name, make in MODELS.items()}

    pairs_by_set = {
        "omop_test": load_split("stage3").query("split_stage3 == 'test'"),
        "euadr": load_euadr_pairs(),
        "euadr_new": load_euadr_pairs(new_outcomes_only=True),
    }
    results = {}
    for key, pairs in pairs_by_set.items():
        scores = {name: model.predict_proba(pairs[FEATURES])[:, 1] for name, model in fitted.items()}
        scores[BASELINES[0]] = pairs["evans_signal"].to_numpy().astype(float)
        scores[BASELINES[1]] = pairs["log_ror"].to_numpy()
        results[key] = (pairs, scores)
    return results


def decision(name, pairs, score):
    """The yes/no decision of a method: its own rule for the baselines, score >= 0.3 for the models."""
    if name == BASELINES[0]:
        return pairs["evans_signal"].to_numpy()
    if name == BASELINES[1]:
        return (pairs["ror"] >= 2).astype(int).to_numpy()
    return (np.asarray(score) >= THRESHOLD).astype(int)


def confusion(name, pairs, score):
    """tp / fp / fn / tn of a method on one test set, with the decision above."""
    result = evaluate(pairs["label"], score, decision(name, pairs, score))
    return {k: int(result[k]) for k in ("tp", "fp", "fn", "tn")}


def load_precomputed():
    """
    The bootstrap results written by this script, or None if the file is missing:
    {test set key: {"metrics": {method: {metric: [value, low, high]}},
                    "paired":  {"A vs B": {difference, ci_low, ci_high, a_better_share, clear_difference}}}}
    """
    if not RESULTS_FILE.exists():
        return None
    return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))


def compute():
    """Confidence intervals of every method and paired tests between all methods, on every test set."""
    output = {"threshold": THRESHOLD, "n_boot": 1000, "seed": 42}
    for key, (pairs, scores) in run().items():
        y = pairs["label"]
        metrics = {name: {m: [float(x) for x in ci] for m, ci in
                          evaluate_ci(y, s, decision(name, pairs, s)).items()} for name, s in scores.items()}
        paired = {}
        for a, b in combinations(scores, 2):
            result = compare_two(y, scores[a], scores[b])
            paired[f"{a} vs {b}"] = {"a": a, "b": b, **{k: float(result[k]) for k in
                                                        ("difference", "ci_low", "ci_high", "a_better_share")},
                                     "clear_difference": bool(result["clear_difference"])}
        output[key] = {"pairs": int(len(y)), "real": int(y.sum()), "metrics": metrics, "paired": paired}
        print(f"{TEST_SETS[key]}: " + ", ".join(f"{n.split(' (')[0]} {m['roc_auc'][0]:.3f}" for n, m in metrics.items()))
    return output


if __name__ == "__main__":
    RESULTS_FILE.write_text(json.dumps(compute(), indent=1), encoding="utf-8")
    print("written", RESULTS_FILE)
