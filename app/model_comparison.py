"""
Stage 2 model comparison, used by the "Model comparison" page of the app.

Retrains the final model of each Stage 2 notebook (same hyperparameters, same seed) on the train
split and evaluates it on the test split, next to the classic baselines. The data is small
(120 train pairs), so this takes about a second; the app caches the result.

Final hyperparameters (chosen on the validation split in the notebooks):
- Logistic Regression: L1, C = 0.1                 (stage2/logistic_regression.ipynb)
- Random Forest: max_depth = 2, n_estimators = 100 (stage2/random_forest.ipynb)
- MLP: one hidden layer of 8 neurons, alpha = 1    (stage2/mlp.ipynb)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "stage2"))
from evaluate import evaluate, load_split, load_stage2  # noqa: E402

MODELS = {
    "Logistic Regression (L1, C=0.1)": lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, l1_ratio=1.0, solver="saga", max_iter=10000, random_state=42)),
    "Random Forest (depth 2, 100 trees)": lambda: RandomForestClassifier(
        n_estimators=100, max_depth=2, random_state=42),
    "MLP (8 neurons, alpha=1)": lambda: make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(8,), alpha=1, activation="relu", solver="adam",
                      max_iter=2000, random_state=42)),
}
BASELINES = ["Evans rule (baseline)", "ROR ranking (baseline)"]


def run():
    """
    Returns (metrics, scores, test_pairs):
    metrics    - DataFrame, one row per model / baseline, the columns of evaluate()
    scores     - {name: test scores}, for the ROC curves and the per-pair table
    test_pairs - the 40 test pairs (drug, outcome, label, ...), same order as the scores
    """
    X_train, y_train, _, _, X_test, y_test = load_stage2()
    test_pairs = load_split("stage2").query("split_stage2 == 'test'")

    scores, metrics = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for name, make in MODELS.items():
            scores[name] = make().fit(X_train, y_train).predict_proba(X_test)[:, 1]
            metrics[name] = evaluate(y_test, scores[name])

    evans, ror = test_pairs["evans_signal"].to_numpy(), test_pairs["log_ror"].to_numpy()
    scores[BASELINES[0]], scores[BASELINES[1]] = evans.astype(float), ror
    metrics[BASELINES[0]] = evaluate(y_test, evans, evans)
    metrics[BASELINES[1]] = evaluate(y_test, ror, (test_pairs["ror"] >= 2).astype(int))
    return pd.DataFrame(metrics).T, scores, test_pairs


def roc_points(y_true, scores):
    """Long-format ROC curves (model, FPR, TPR) for an Altair line chart."""
    frames = []
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        frames.append(pd.DataFrame({"model": name, "FPR": fpr, "TPR": tpr}))
    return pd.concat(frames, ignore_index=True)


def decision(name, test_pairs, score):
    """The yes/no decision of a model, the same rule evaluate() used."""
    if name == BASELINES[0]:
        return test_pairs["evans_signal"].to_numpy()
    if name == BASELINES[1]:
        return (test_pairs["ror"] >= 2).astype(int).to_numpy()
    return (np.asarray(score) >= 0.5).astype(int)
