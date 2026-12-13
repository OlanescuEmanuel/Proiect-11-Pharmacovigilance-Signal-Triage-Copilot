"""
Stage 4 model comparison, used by the "Stage 4" tab of the "Model comparison" page of the app.

The final models of the three Stage 4 notebooks (same hyperparameters and seeds as in
stage4/final_comparison.ipynb) are retrained on the Stage 3 train split (239 pairs, 16 Stage 4
features) and scored on four test sets next to the classic baselines: the OMOP test split (80 pairs),
the EU-ADR external test (86), its 54 pairs on outcomes not in OMOP, and OMOP test + EU-ADR (166).

Training the ensembles and the bootstrap (1000 resamples) take a few minutes, so nothing is computed
in the app: this file, run as a script, writes everything to data/stage4_results.json and the app only
reads it.

    python model_comparison_stage4.py        # recompute data/stage4_results.json

The model chosen for the app follows the rule fixed in the notebook: the simplest model is kept unless
a more complex one is significantly better (paired bootstrap on ROC-AUC, 166 pairs).
"""

import json
import pickle
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "stage2"))
from evaluate import (FEATURES_STAGE4, compare_two, evaluate_ci, load_euadr_pairs,  # noqa: E402
                      load_split, load_stage4)

RESULTS_FILE = Path(__file__).resolve().parent / "data" / "stage4_results.json"
THRESHOLD = 0.3


# ---------------------------------------------------------------- the team's Stage 4 models
def make_lr(seed=42):            # Emanuel: L1, C = 0.1
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, l1_ratio=1.0, solver="saga", max_iter=20000,
                                                              random_state=seed))


def make_rf(seed=42):            # Yanira: 200 trees, unlimited depth
    return RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=1, random_state=seed)


def make_gb(seed=42):            # Yanira
    return GradientBoostingClassifier(learning_rate=0.05, max_depth=4, n_estimators=200, subsample=0.8,
                                      random_state=seed)


def make_hgb(seed=42):           # Yanira
    return HistGradientBoostingClassifier(learning_rate=0.1, max_depth=5, min_samples_leaf=20, max_iter=150,
                                          random_state=seed)


def make_mlp(seed=0):            # Otniel: 32 neurons, alpha = 1, SGD with Nesterov momentum
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, solver="sgd",
                                                         learning_rate_init=0.1, momentum=0.9, nesterovs_momentum=True,
                                                         max_iter=2000, random_state=seed))


def make_mlp_ensemble(seed=0):   # Otniel: the average of 10 networks
    return VotingClassifier([(f"mlp_seed{s}", make_mlp(seed + s)) for s in range(10)], voting="soft")


def make_voting(seed=42):
    return VotingClassifier([("LR", make_lr(seed)), ("RF", make_rf(seed)), ("MLP", make_mlp_ensemble(0))],
                            voting="soft")


def make_stacking(seed=42):
    return StackingClassifier([("LR", make_lr(seed)), ("RF", make_rf(seed)), ("MLP", make_mlp_ensemble(0))],
                              final_estimator=LogisticRegression(), stack_method="predict_proba",
                              cv=StratifiedKFold(5, shuffle=True, random_state=42))


# Ordered from the simplest to the most complex: the order of the model-choice rule.
MODELS = {
    "Logistic Regression": make_lr,
    "Random Forest": make_rf,
    "GradientBoosting": make_gb,
    "HistGradientBoosting": make_hgb,
    "MLP (10-network ensemble)": make_mlp_ensemble,
    "Voting LR+RF+MLP": make_voting,
    "Stacking LR+RF+MLP": make_stacking,
}
AUTHOR = {"Logistic Regression": "Emanuel", "Random Forest": "Yanira", "GradientBoosting": "Yanira",
          "HistGradientBoosting": "Yanira", "MLP (10-network ensemble)": "Otniel", "Voting LR+RF+MLP": "Otniel",
          "Stacking LR+RF+MLP": "Otniel"}
SHAP_METHOD = {"Logistic Regression": "exact (linear)", "Random Forest": "exact (TreeExplainer)",
               "GradientBoosting": "exact (TreeExplainer)", "HistGradientBoosting": "exact (TreeExplainer)",
               "MLP (10-network ensemble)": "approximate (KernelSHAP)", "Voting LR+RF+MLP": "approximate (KernelSHAP)",
               "Stacking LR+RF+MLP": "approximate (KernelSHAP)"}
BASELINES = ["Evans rule (baseline)", "ROR ranking (baseline)"]
TEST_SETS = {                                 # key in the results file -> label in the app
    "all": "OMOP test + EU-ADR (166 pairs)",
    "omop_test": "OMOP test (80 pairs)",
    "euadr": "EU-ADR external test (86 pairs)",
    "euadr_new": "EU-ADR, new outcomes only (54 pairs)",
}


def _test_pairs():
    omop = load_split("stage3").query("split_stage3 == 'test'")
    euadr = load_euadr_pairs()
    return {"omop_test": omop, "euadr": euadr, "euadr_new": load_euadr_pairs(new_outcomes_only=True),
            "all": pd.concat([omop, euadr], ignore_index=True)}


def decision(name, pairs, score):
    """The yes/no decision of a method: its own rule for the baselines, score >= 0.3 for the models."""
    if name == BASELINES[0]:
        return pairs["evans_signal"].to_numpy()
    if name == BASELINES[1]:
        return (pairs["ror"] >= 2).astype(int).to_numpy()
    return (np.asarray(score) >= THRESHOLD).astype(int)


def _used_features(model):
    if isinstance(model, (RandomForestClassifier, GradientBoostingClassifier)):
        return int((model.feature_importances_ > 0).sum())
    if hasattr(model, "steps") and isinstance(model[-1], LogisticRegression):
        return int((np.abs(model[-1].coef_[0]) > 1e-8).sum())
    return len(FEATURES_STAGE4)


def compute():
    X_train, y_train, *_ = load_stage4()
    fitted, cost = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, make in MODELS.items():
            start = time.perf_counter()
            fitted[name] = make().fit(X_train, y_train)
            cost[name] = {"train_ms": 1000 * (time.perf_counter() - start),
                          "size_kb": len(pickle.dumps(fitted[name])) / 1024,
                          "used_features": _used_features(fitted[name]),
                          "shap": SHAP_METHOD[name], "author": AUTHOR[name]}

    output = {"threshold": THRESHOLD, "n_boot": 1000, "seed": 42, "models": list(MODELS), "baselines": BASELINES,
              "cost": cost}
    for key, pairs in _test_pairs().items():
        y = pairs["label"].reset_index(drop=True)
        scores = {name: model.predict_proba(pairs[FEATURES_STAGE4])[:, 1] for name, model in fitted.items()}
        scores[BASELINES[0]] = pairs["evans_signal"].to_numpy().astype(float)
        scores[BASELINES[1]] = pairs["log_ror"].to_numpy()
        metrics = {name: {m: [float(x) for x in ci] for m, ci in
                          evaluate_ci(y, s, decision(name, pairs, s)).items()} for name, s in scores.items()}
        paired = {}
        for a, b in combinations(scores, 2):
            result = compare_two(y, scores[a], scores[b])
            paired[f"{a} vs {b}"] = {"a": a, "b": b, **{k: float(result[k]) for k in
                                                        ("difference", "ci_low", "ci_high", "a_better_share")},
                                     "clear_difference": bool(result["clear_difference"])}
        table = pairs[["drug", "outcome", "label", "a", "prr", "ror"]].reset_index(drop=True)
        output[key] = {"pairs": int(len(y)), "real": int(y.sum()), "metrics": metrics, "paired": paired,
                       "table": json.loads(table.to_json(orient="records")),
                       "scores": {name: [float(v) for v in s] for name, s in scores.items()}}
        print(f"{TEST_SETS[key]}: " + ", ".join(f"{n} {m['roc_auc'][0]:.3f}" for n, m in metrics.items()))

    # the model-choice rule of the notebook: keep the simpler model unless a more complex one is significantly
    # better on the 166 test pairs
    chosen = list(MODELS)[0]
    for candidate in list(MODELS)[1:]:
        pair = output["all"]["paired"].get(f"{chosen} vs {candidate}")
        if pair and pair["ci_high"] < 0:
            chosen = candidate
    output["chosen"] = chosen
    return output


def load_precomputed():
    """The results written by this script, or None if the file is missing."""
    if not RESULTS_FILE.exists():
        return None
    return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    RESULTS_FILE.write_text(json.dumps(compute(), indent=1), encoding="utf-8")
    print("written", RESULTS_FILE)
