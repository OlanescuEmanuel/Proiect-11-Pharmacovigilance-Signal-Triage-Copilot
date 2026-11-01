"""
Stage 2 - comparison of the three models of the team and the classic baselines, on the same data.

Retrains the final model of each notebook with the hyperparameters chosen there on the validation set:
    Logistic Regression  (logistic_regression.ipynb): L1, C = 0.1
    Random Forest        (random_forest.ipynb):       max_depth = 2, n_estimators = 100
    MLP                  (mlp.ipynb):                 one hidden layer of 8 neurons, alpha = 1
then evaluates all of them, and the Evans rule / ROR ranking, on the same validation and test pairs.

Outputs:
    ../../data/stage2_results.csv                              - the comparison table
    ../../documentation/figures/stage2_comparison_roc.png      - ROC curves of all methods on the test set

Run:  python compare_models.py
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import baselines, evaluate, load_split, load_stage2

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS_FILE = ROOT / "data" / "stage2_results.csv"
FIGURE_FILE = ROOT / "documentation" / "figures" / "stage2_comparison_roc.png"

MODELS = {
    "Logistic Regression (L1, C=0.1)": lambda: make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, l1_ratio=1.0, solver="saga", max_iter=10000, random_state=42)),
    "Random Forest (max_depth=2, 100 arbori)": lambda: RandomForestClassifier(
        n_estimators=100, max_depth=2, random_state=42),
    "MLP (8 neuroni, alpha=1)": lambda: make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(8,), alpha=1, activation="relu", solver="adam",
                      max_iter=2000, random_state=42)),
}


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_stage2()
    pairs = load_split("stage2")
    test_pairs = pairs[pairs.split_stage2 == "test"]

    rows, test_scores = {}, {}
    for name, build in MODELS.items():
        model = build().fit(X_train, y_train)
        test_scores[name] = model.predict_proba(X_test)[:, 1]
        val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        rows[name] = {"val_roc_auc": val_auc, **evaluate(y_test, test_scores[name])}
    for name, metrics in baselines("test").items():
        rows[name] = {"val_roc_auc": np.nan, **metrics}

    table = pd.DataFrame(rows).T
    table.index.name = "method"
    table.round(3).to_csv(RESULTS_FILE)
    print(table.round(3).to_string())

    # which test pairs every model gets wrong (decision threshold 0.5)
    wrong = pd.DataFrame({name: (scores >= 0.5).astype(int) != y_test.values
                          for name, scores in test_scores.items()}, index=X_test.index)
    common = test_pairs.loc[wrong.all(axis=1), ["drug", "outcome", "label", "a", "prr"]]
    print(f"\nPairs wrong for all three models ({len(common)}):")
    print(common.round(2).to_string())

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, scores in test_scores.items():
        RocCurveDisplay.from_predictions(y_test, scores, name=name, ax=ax)
    RocCurveDisplay.from_predictions(y_test, test_pairs["log_ror"], name="Ordonare după ROR (baseline)", ax=ax,
                                     linestyle="--")
    RocCurveDisplay.from_predictions(y_test, test_pairs["evans_signal"], name="Regula Evans (baseline)", ax=ax,
                                     linestyle="--")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="ghicit (AUC = 0.5)")
    ax.set_xlabel("Rata alarmelor false (FPR)")
    ax.set_ylabel("Rata semnalelor găsite (recall / TPR)")
    ax.set_title("Etapa 2 — curbele ROC pe setul de test (40 de perechi)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURE_FILE, dpi=150)
    print(f"\nSaved {RESULTS_FILE.name} and {FIGURE_FILE.name}")


if __name__ == "__main__":
    main()
