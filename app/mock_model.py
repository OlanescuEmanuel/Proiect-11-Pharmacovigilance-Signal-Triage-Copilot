"""
PLACEHOLDER for the AI prioritization model (MVP / walking skeleton).

The priority scores, factor contributions and explanations below are HARD-CODED by hand.
The interface is the one the real model will implement:

    predict(signal, stats) -> dict      (raises AIServiceError when the model is unavailable)

In the final stage this module is replaced by the best trained model (e.g. a classifier
trained on a reference set of confirmed signals + SHAP values), and the app does not change.

To let the UI show every AI state (waiting / result / error), the mock can simulate the
latency and the failures of a real model service.
"""

import time

BASE_SCORE = 0.30  # average prior probability that a candidate signal is relevant
MODEL_VERSION = "hard-coded MVP placeholder (v0)"


class AIServiceError(Exception):
    """The AI model could not produce a prediction (service down, timeout, invalid input...)."""

# score in [0, 1]; factors = (feature, contribution to the score), like SHAP values
HARDCODED_PREDICTIONS = {
    "montelukast__suicidal_ideation": {
        "score": 0.91,
        "factors": [
            ("Similarity to confirmed signals (neuropsychiatric)", +0.22),
            ("High seriousness rate", +0.20),
            ("Disproportionality (PRR / ROR)", +0.12),
            ("Vulnerable population (children / adolescents)", +0.11),
            ("Decrease of reports in the last 12 months", -0.04),
        ],
        "reason": "Serious neuropsychiatric event, strongly over-reported compared to other "
                  "drugs, in a drug frequently used in children. The pattern is very similar "
                  "to previously confirmed neuropsychiatric signals.",
        "recommendations": [
            "Review the age distribution of the cases (pediatric vs. adult).",
            "Check time-to-onset after treatment start in the case narratives.",
            "Compare with the existing boxed warning and look for new sub-patterns.",
        ],
    },
    "semaglutide__pancreatitis": {
        "score": 0.87,
        "factors": [
            ("Fast growth of reports in the last 12 months", +0.21),
            ("High seriousness rate", +0.19),
            ("Disproportionality (PRR / ROR)", +0.11),
            ("New drug on the market, high exposure", +0.08),
            ("Event partially listed in the label", -0.02),
        ],
        "reason": "Serious event for a relatively new drug whose use is growing very fast "
                  "(including off-label use for weight loss), with a strong increase of the "
                  "reports in the last year.",
        "recommendations": [
            "Separate reports for diabetes vs. weight-loss indication.",
            "Check concomitant risk factors (gallstones, alcohol, hypertriglyceridemia).",
            "Search PubMed for recent case series and observational studies.",
        ],
    },
    "levofloxacin__tendon_rupture": {
        "score": 0.82,
        "factors": [
            ("Very high disproportionality (PRR / ROR)", +0.26),
            ("Similarity to confirmed signals (fluoroquinolone class)", +0.16),
            ("High seriousness rate", +0.10),
            ("Increase of reports in the last 12 months", +0.06),
            ("Event already in boxed warning", -0.06),
        ],
        "reason": "One of the strongest disproportionality values in the list. The event is "
                  "a known class effect of fluoroquinolones, so the priority comes mostly from "
                  "the magnitude of the signal and its seriousness.",
        "recommendations": [
            "Analyse risk factors: age > 60, concomitant corticosteroids.",
            "Check whether reports continue despite the boxed warning (prescribing problem).",
        ],
    },
    "atorvastatin__rhabdomyolysis": {
        "score": 0.68,
        "factors": [
            ("High seriousness and fatality rate", +0.27),
            ("Disproportionality (PRR / ROR)", +0.22),
            ("Event already listed in the label", -0.08),
            ("Decrease of reports in the last 12 months", -0.03),
        ],
        "reason": "Serious, potentially fatal event with strong disproportionality, but already "
                  "known and described in the label. Relevant mainly to monitor interactions "
                  "(e.g. with CYP3A4 inhibitors).",
        "recommendations": [
            "Look for drug-drug interactions in the concomitant medication of the cases.",
            "Monitor dose-dependency (80 mg vs. lower doses).",
        ],
    },
    "pioglitazone__bladder_cancer": {
        "score": 0.55,
        "factors": [
            ("Very high disproportionality (PRR / ROR)", +0.27),
            ("Serious event (cancer)", +0.15),
            ("Reporting likely stimulated (litigation / media)", -0.12),
            ("Strong decline of recent reports", -0.05),
        ],
        "reason": "Extremely high disproportionality, but most reports were sent in a short "
                  "period, which suggests stimulated reporting (notoriety bias). The signal is "
                  "real but already investigated, so the priority is medium.",
        "recommendations": [
            "Check the reporter type (lawyer / consumer vs. health professional).",
            "Do not use the raw count alone - deduplicate and adjust for reporting bias.",
        ],
    },
    "metformin__nausea": {
        "score": 0.12,
        "factors": [
            ("Mostly non-serious reports", -0.08),
            ("Very common, well known side effect", -0.06),
            ("Weak disproportionality (PRR < 2)", -0.04),
        ],
        "reason": "Very frequent but expected and mostly non-serious side effect, already in "
                  "the label. Large number of reports reflects the very high exposure, not a "
                  "new risk.",
        "recommendations": ["No action needed - routine monitoring."],
    },
    "atorvastatin__headache": {
        "score": 0.08,
        "factors": [
            ("Weak disproportionality (PRR < 2)", -0.12),
            ("Common background event in the population", -0.06),
            ("Lower seriousness rate than real signals", -0.04),
        ],
        "reason": "Headache is a very common background event and is only slightly more "
                  "reported with this drug than with other drugs (below the PRR >= 2 "
                  "threshold); this is most likely noise, not a safety signal.",
        "recommendations": ["No action needed - routine monitoring."],
    },
}

DEFAULT_PREDICTION = {
    "score": BASE_SCORE,
    "factors": [],
    "reason": "No prediction available for this signal in the MVP (hard-coded model).",
    "recommendations": ["Manual assessment needed."],
}


def priority_label(score):
    if score >= 0.75:
        return "High"
    if score >= 0.40:
        return "Medium"
    return "Low"


def predict(signal, stats, latency_s=0.0, fail=False):
    """
    Returns the (hard-coded) AI prediction for a signal: score, label, factors, explanation.

    signal     - one drug-event pair as saved by fetch_faers.py (counts, monthly reports, cases)
    stats      - the indicators computed by signal_stats.compute_all() (the model's features)
    latency_s  - simulated response time of the model service, in seconds
    fail       - simulate a failure of the model service (raises AIServiceError)
    """
    if latency_s:
        time.sleep(latency_s)
    if fail:
        raise AIServiceError("The AI model service did not respond (simulated failure).")

    prediction = HARDCODED_PREDICTIONS.get(signal["id"], DEFAULT_PREDICTION)
    trend = stats["trend_12m"]
    trend_text = f"{trend:+.0%}" if trend is not None else "n/a"
    explanation = (
        f"{prediction['reason']} "
        f"Key figures: {stats['cases']:,} reports, PRR = {stats['prr']:.2f}, "
        f"{stats['serious_pct']:.0f}% serious, change in the last 12 months: {trend_text}."
    )
    return {
        "score": prediction["score"],
        "label": priority_label(prediction["score"]),
        "base_score": BASE_SCORE,
        "factors": prediction["factors"],
        "explanation": explanation,
        "recommendations": prediction["recommendations"],
        "model": MODEL_VERSION,
    }
