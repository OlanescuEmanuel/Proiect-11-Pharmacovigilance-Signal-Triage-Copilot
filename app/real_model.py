"""
Real AI model of the app (PPI Milestone 3): replaces the hard-coded mock_model.

Model: the logistic regression of MIRPR Stage 4 (standardization + L1 regularization, C = 0.1,
seed 42), trained on the 239 training pairs of the OMOP reference set (labels from experts, features
from FAERS), WITHOUT the 4 volume features (number of reports, of the drug's reports, chi-square and
number of reporting countries). It runs locally, inside the app process: no data leaves the application.

Why without volume (Stage 5): the app shows the most reported events of widely used drugs, with a
median of 49 reporting countries against 7 in the OMOP training pairs. The Stage 4 model read
"many countries" as evidence and put 95% of the app's signals in High (atorvastatin - headache, PRR 1.2:
0.85). Without the volume features the model keeps the same quality on the 166 test pairs (OMOP + EU-ADR:
-0.010 ROC-AUC vs the Stage 4 model, 95% CI [-0.054, +0.036]; +0.013 vs ROR, CI [+0.001, +0.025]) and
scores what does not depend on how much a drug is used: PRR, IC, the 12-month trend and the share of
patients under 40 (the 4 features the L1 penalty keeps).

Same interface as mock_model, so the UI does not change:

    predict(signal, stats, latency_s=0.0, fail=False) -> dict    (raises AIServiceError)

    signal - one drug-event pair as saved by fetch_faers.py (a, b, c, d, serious, deaths, monthly,
             n_countries, age_known, age_under40)
    stats  - the indicators of signal_stats.compute_all() (used for the explanation text)

The output keeps the keys of the mock: score, label, base_score, factors, explanation,
recommendations, model. The factors are exact Shapley values (the method behind SHAP) of the
model's probability: base_score + sum of the contributions = score.

See ../doc/ppi/MODEL.md for the choice of the model, its limits and the data it uses.
"""

import itertools
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "stage2"))
from evaluate import FEATURES_STAGE4, load_stage4  # noqa: E402

VOLUME_FEATURES = ["log_a", "log_n_drug", "log_chi2", "n_countries"]
FEATURES = [f for f in FEATURES_STAGE4 if f not in VOLUME_FEATURES]       # 12 features

MODEL_VERSION = "Logistic Regression (Stage 4 features without volume: L1, C=0.1), trained on OMOP - local"

# Priority bands on the model probability, chosen on the 80 Stage 3-4 validation pairs (never on the test):
#   >= HIGH: 64% of the validation pairs are real adverse reactions (test, for confirmation: 75%);
#   <  LOW : the team's decision threshold (0.3, chosen for a high recall); 27% real (test: 17%).
HIGH_THRESHOLD = 0.50
LOW_THRESHOLD = 0.30

FEATURE_NAMES = {
    "log_a": "Number of reports with the drug and the event",
    "log_prr": "Disproportionality",
    "log_ror": "Disproportionality",
    "log_ror_lo": "Lower confidence bound of ROR",
    "ic": "Reported more often than expected",
    "log_chi2": "Statistical strength of the association",
    "serious_pct": "Share of serious reports",
    "death_pct": "Share of reports with a fatal outcome",
    "trend_12m": "Change of reports in the last 12 months",
    "log_n_drug": "How widely the drug is reported",
    "indication_pct": "Share of reports for a disease that can cause the event",
    "age_under40_pct": "Share of patients under 40",
    "hosp_pct": "Share of reports with hospitalization",
    "lifethreat_pct": "Share of life-threatening reports",
    "physician_pct": "Share of reports from physicians",
    "n_countries": "Number of countries reporting it",
}


class AIServiceError(Exception):
    """The AI model could not produce a prediction (invalid input, model not available...)."""


# ---------------------------------------------------------------- model
@lru_cache(maxsize=1)
def _model():
    """Trains the model once (under a second) and keeps it in memory."""
    X_train, y_train, *_ = load_stage4(FEATURES)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, l1_ratio=1.0, solver="saga", max_iter=10000, random_state=42))
    return model.fit(X_train, y_train)


# ---------------------------------------------------------------- features (same as stage2/build_features.py)
def _trend_12m(monthly, end):
    end_index = int(end[:4]) * 12 + int(end[5:])
    index = {m: int(m[:4]) * 12 + int(m[5:]) for m in monthly}
    recent = sum(n for m, n in monthly.items() if end_index - 12 < index[m] <= end_index)
    previous = sum(n for m, n in monthly.items() if end_index - 24 < index[m] <= end_index - 12)
    return (recent - previous) / previous if previous else 0.0


def features(signal, end_month):
    """
    The 12 model features of one drug-event pair, computed exactly as for the training data
    (stage2/build_features.py). The app downloads only the inputs the model uses: a feature the
    L1 penalty set to zero is filled with its training mean (no effect on the score), and a missing
    input the model does use is an error, never a silent default.
    """
    a, b, c, d = signal["a"], signal["b"], signal["c"], signal["d"]
    if min(a, b, c, d) < 0 or a + b == 0 or a + c == 0:
        raise AIServiceError("Invalid report counts for this signal: the model cannot score it.")
    n_total = a + b + c + d
    # +0.5 on every cell (Haldane correction), as in training
    ac, bc, cc, dc = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    prr = (ac / (ac + bc)) / (cc / (cc + dc))
    ror = (ac * dc) / (bc * cc)
    ror_lo = math.exp(math.log(ror) - 1.96 * math.sqrt(1 / ac + 1 / bc + 1 / cc + 1 / dc))
    expected = (a + b) * (a + c) / n_total
    chi2 = (n_total * (abs(a * d - b * c) - n_total / 2) ** 2
            / ((a + b) * (c + d) * (a + c) * (b + d))) if a else 0.0
    row = {
        "log_a": math.log1p(a),
        "log_prr": math.log(prr),
        "log_ror": math.log(ror),
        "log_ror_lo": math.log(ror_lo),
        "ic": math.log2((a + 0.5) / (expected + 0.5)),
        "log_chi2": math.log1p(chi2),
        "serious_pct": 100 * signal["serious"] / a if a else 0.0,
        "death_pct": 100 * signal["deaths"] / a if a else 0.0,
        "trend_12m": _trend_12m(signal.get("monthly", {}), end_month) if end_month else 0.0,
        "log_n_drug": math.log1p(a + b),
    }
    if "n_countries" in signal:
        row["n_countries"] = signal["n_countries"]
    if "age_known" in signal:
        known = signal["age_known"]
        row["age_under40_pct"] = 100 * signal["age_under40"] / known if known else 0.0
    scaler, lr = _model()[0], _model()[-1]
    for i, feature in enumerate(FEATURES):
        if feature not in row:
            if lr.coef_[0][i] != 0:
                raise AIServiceError(f"The input '{feature}' is missing for this signal: run fetch_faers.py again.")
            row[feature] = scaler.mean_[i]
    return row


# ---------------------------------------------------------------- explanation: exact Shapley values
def _shapley(x_row):
    """
    Exact Shapley values of the model probability, with the training mean as the reference
    (a standardized feature equal to 0). Only features with a non-zero weight can contribute,
    so the computation is exact and fast. Returns (base probability, {feature: contribution}).
    """
    scaler, lr = _model()[0], _model()[-1]
    z = (x_row - scaler.mean_) / scaler.scale_
    weights, intercept = lr.coef_[0], lr.intercept_[0]
    active = [i for i, w in enumerate(weights) if w != 0]

    def prob(subset):
        logit = intercept + sum(weights[i] * z[i] for i in subset)
        return 1 / (1 + math.exp(-logit))

    n = len(active)
    contributions = {}
    for i in active:
        others = [j for j in active if j != i]
        value = 0.0
        for size in range(n):
            for subset in itertools.combinations(others, size):
                weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
                value += weight * (prob(subset + (i,)) - prob(subset))
        contributions[FEATURES[i]] = value
    return prob(()), contributions


def priority_label(score):
    if score >= HIGH_THRESHOLD:
        return "High"
    if score >= LOW_THRESHOLD:
        return "Medium"
    return "Low"


def _average(feature):
    """The value of a feature for the average training pair (the reference of the Shapley values)."""
    scaler = _model()[0]
    return scaler.mean_[FEATURES.index(feature)]


def _factor_text(feature, x, stats):
    """
    Short readable name of a factor, with the value of this signal and, in brackets, the value of the
    average training pair: a factor raises or lowers the score depending on which side of the average
    the signal is (and on the sign of the model weight).
    """
    if feature == "n_countries":
        return f"Reported from {x['n_countries']:.0f} countries"
    if feature == "age_under40_pct":
        return f"Patients under 40: {x['age_under40_pct']:.0f}% (avg {_average(feature):.0f}%)"
    if feature == "trend_12m":
        return f"Reports in the last 12 months: {x['trend_12m']:+.0%} (avg {_average(feature):+.0%})"
    if feature == "log_prr" and stats:
        return f"Disproportionality: PRR = {stats['prr']:.2f} (avg {math.exp(_average(feature)):.2f})"
    if feature == "ic" and stats:
        return f"Reported more often than expected: IC = {stats['ic']:.2f} (avg {_average(feature):.2f})"
    detail = {
        "log_chi2": f"chi-square = {stats['chi2']:,.0f}" if stats else "",
        "log_ror": f"ROR = {stats['ror']:.2f}" if stats else "",
    }.get(feature, "")
    name = FEATURE_NAMES[feature]
    return f"{name} ({detail})" if detail else name


def _recommendations(label, stats):
    if label == "High":
        recs = ["Prioritize this signal for a full assessment.",
                "Review the individual cases: time to onset, dechallenge / rechallenge, concomitant drugs.",
                "Check whether the reaction is already in the product label and in the literature (PubMed)."]
    elif label == "Medium":
        recs = ["Assess when the high-priority signals are done.",
                "Check whether the reaction is already in the label: if so, focus on new aspects "
                "(severity, risk groups, interactions)."]
    else:
        recs = ["No immediate action: keep under routine monitoring.",
                "Re-check if the number of reports or the share of serious reports increases."]
    if stats and stats["cases"] < 10:
        recs.append("Few reports: the statistics are unstable, look at the individual cases.")
    return recs


# ---------------------------------------------------------------- public interface
def predict(signal, stats, latency_s=0.0, fail=False, end_month=None):
    """
    Same interface as mock_model.predict. `latency_s` and `fail` only simulate a slow or failing
    service, to demo the UI states; the model itself answers in milliseconds.
    `end_month` (YYYY-MM) is the last month of the data, for the 12-month trend (default: the
    signal's own last month).
    """
    if latency_s:
        time.sleep(latency_s)
    if fail:
        raise AIServiceError("The AI model service did not respond (simulated failure).")
    try:
        end = end_month or (max(signal["monthly"]) if signal.get("monthly") else None)
        row = pd.DataFrame([features(signal, end)])[FEATURES]
        score = float(_model().predict_proba(row)[0, 1])
        base, contributions = _shapley(row.iloc[0].to_numpy(dtype=float))
    except AIServiceError:
        raise
    except Exception as error:   # the app shows the error state instead of crashing
        raise AIServiceError(f"The AI model could not score this signal ({type(error).__name__}).") from error

    label = priority_label(score)
    x = row.iloc[0]
    factors = sorted(((_factor_text(f, x, stats), round(v, 3)) for f, v in contributions.items()),
                     key=lambda item: -abs(item[1]))
    up = [name for name, v in factors if v >= 0.005]          # contributions under half a point are not mentioned
    down = [name for name, v in factors if v <= -0.005]
    parts = [f"Estimated probability that this is a real adverse reaction of the drug: {score:.0%} "
             f"({label.lower()} priority)."]
    if up:
        parts.append("Raised by: " + "; ".join(up) + ".")
    if down:
        parts.append("Lowered by: " + "; ".join(down) + ".")
    if stats:
        parts.append(f"Key figures: {stats['cases']:,} reports, PRR = {stats['prr']:.2f}, "
                     f"{stats['serious_pct']:.0f}% serious.")
    parts.append("The model only looks at reporting statistics: it does not know whether the reaction is "
                 "already in the label or whether the disease itself could explain it.")
    return {
        "score": round(score, 3),
        "label": label,
        "base_score": round(base, 3),
        "factors": factors,
        "explanation": " ".join(parts),
        "recommendations": _recommendations(label, stats),
        "model": MODEL_VERSION,
    }
