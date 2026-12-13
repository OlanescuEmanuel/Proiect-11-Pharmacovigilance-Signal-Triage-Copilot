"""
Weighted priority score of a signal (MIRPR Stage 5): the expert's adjustable ranking.

The client asked for a priority the expert can adjust (meeting with Nagarro, 2026-11-06), combining four
components, each between 0 and 1 (higher = more urgent):

    evidence     - the AI model's probability that the reaction is real (real_model.predict()["score"]);
    seriousness  - average severity of the reports: 0 for a non-serious report, 0.5 for a serious one,
                   1 for a fatal one, i.e. (serious % + fatal %) / 200;
    trend        - change in reports over the last 12 months vs the previous 12, both ending at the last
                   month of the data: -100% -> 0, no change -> 0.5, +100% or more -> 1. A positive sign on
                   purpose: inside the model the trend has a negative weight (in OMOP the real reactions
                   are old, with stable or falling reports), but for triage a growing signal is more urgent;
    novelty      - 1 if the event is not in the drug's FDA label (a new signal), 0 if it is,
                   unknown (None) if the drug has no FDA label or the novelty module is not available.

    priority = sum(w_k * c_k) / sum(w_k), over the components that are known.

A missing component (None) is left out and the remaining weights are renormalized, so a signal is never
pushed down just because a component could not be computed; the app shows which components were used.

Default weights (EMA GVP Module IX, Signal management, Rev 1, EMA/827661/2011 Rev 1, IX.B.3-IX.B.4).
GVP IX separates two steps:
- validation: is there enough evidence of a new causal association to look further? This is what the
  AI model estimates, so `evidence` has the largest weight (0.4): a signal the evidence does not support
  should not reach the top only because it is serious or new;
- prioritisation of validated signals, by the impact on patients (seriousness, outcome), whether the
  reaction is already in the product information (novelty) and changes over time, such as an increase
  in reporting (trend). GVP IX gives no order between these criteria, so they share the rest equally
  (0.2 each).
The public-health criterion of GVP IX (how many patients are exposed) is not a component: FAERS has no
exposure data, and the Stage 4 model leaves out the volume features for the same reason.

    from priority import components, weighted_score, DEFAULT_WEIGHTS
    comps = components(signal, stats, prediction, end_month="2026-09")
    result = weighted_score(comps, DEFAULT_WEIGHTS)
    # -> {"score": 0.61, "contributions": {"evidence": 0.27, ...}, "used": [...], "missing": [...]}
"""

COMPONENTS = ["evidence", "seriousness", "trend", "novelty"]

COMPONENT_NAMES = {
    "evidence": "AI evidence",
    "seriousness": "Seriousness",
    "trend": "Trend (12 months)",
    "novelty": "Novelty (not in label)",
}

COMPONENT_HELP = {
    "evidence": "The AI model's probability that the reaction is real (0-1).",
    "seriousness": "Average severity of the reports: (serious % + fatal %) / 200.",
    "trend": "Reports in the last 12 months vs the 12 before: -100% -> 0, no change -> 0.5, doubling -> 1.",
    "novelty": "1 if the event is not in the drug's FDA label (a new signal), 0 if it is.",
}

# Default weights (they sum to 1); the expert changes them with the sliders of the sidebar (app.py).
DEFAULT_WEIGHTS = {"evidence": 0.4, "seriousness": 0.2, "trend": 0.2, "novelty": 0.2}

TREND_CAP = 1.0   # +100% (doubling) or more counts as the maximum growth


# ---------------------------------------------------------------- components
def _month_index(month):
    return int(month[:4]) * 12 + int(month[5:7])


def trend_change(monthly, end_month):
    """
    Relative change of the reports in the 12 months ending at `end_month` vs the 12 months before.
    The windows end at the last month of the whole dataset (not of this signal), so a signal with no
    recent reports shows a fall. Returns None when there are no reports in either window, and
    +inf when the event is new (no reports before, some now).
    """
    if not monthly or not end_month:
        return None
    end = _month_index(end_month)
    recent = sum(n for m, n in monthly.items() if end - 12 < _month_index(m) <= end)
    previous = sum(n for m, n in monthly.items() if end - 24 < _month_index(m) <= end - 12)
    if previous == 0:
        return float("inf") if recent else None
    return (recent - previous) / previous


def trend_component(change):
    """-100% -> 0, 0% -> 0.5, >= +100% -> 1 (linear in between); None stays None."""
    if change is None:
        return None
    change = max(-1.0, min(TREND_CAP, change))
    if change < 0:
        return (change + 1.0) / 2.0          # -100% .. 0%  ->  0 .. 0.5
    return 0.5 + 0.5 * change / TREND_CAP    #    0% .. cap ->  0.5 .. 1


def seriousness_component(stats):
    """(serious % + fatal %) / 200: 0 non-serious, 0.5 serious, 1 fatal, averaged over the reports."""
    if not stats or not stats.get("cases"):
        return None
    value = (stats["serious_pct"] + stats["death_pct"]) / 200.0
    return max(0.0, min(1.0, value))


def novelty_component(on_label):
    """on_label from novelty.novelty(): True -> 0 (known risk), False -> 1 (new), None -> unknown."""
    if on_label is None:
        return None
    return 0.0 if on_label else 1.0


def lookup_novelty(drug, event):
    """
    Result of the novelty module (app/novelty.py, PR #32) for one pair, or None when the module is not
    available yet or the check fails: the novelty component is then left out, never guessed.
    """
    try:
        from novelty import novelty
    except ImportError:
        return None
    try:
        return novelty(drug, event)
    except Exception:          # network or parsing error: unknown, the app keeps working
        return None


def components(signal, stats, prediction, end_month, novelty_result=None):
    """
    The 4 components (0-1, or None if unknown) of one signal.

    signal          - the signal dict saved by fetch_faers.py (uses `monthly`)
    stats           - signal_stats.compute_all(signal)
    prediction      - real_model.predict(...) or None if the AI call failed
    end_month       - last month of the data (YYYY-MM), for the trend windows
    novelty_result  - the dict of novelty.novelty() ({"on_label": ...}) or None if not checked
    """
    on_label = novelty_result.get("on_label") if novelty_result else None
    return {
        "evidence": float(prediction["score"]) if prediction else None,
        "seriousness": seriousness_component(stats),
        "trend": trend_component(trend_change(signal.get("monthly", {}), end_month)),
        "novelty": novelty_component(on_label),
    }


# ---------------------------------------------------------------- weighted sum
def normalize_weights(weights):
    """Non-negative weights for the known component names; missing names get 0."""
    unknown = set(weights) - set(COMPONENTS)
    if unknown:
        raise ValueError(f"Unknown priority components: {sorted(unknown)}")
    clean = {k: float(weights.get(k, 0.0)) for k in COMPONENTS}
    if any(w < 0 for w in clean.values()):
        raise ValueError("Priority weights must be non-negative.")
    return clean


def weighted_score(comps, weights=None):
    """
    priority = sum(w_k * c_k) / sum(w_k) over the known components (c_k is not None) with w_k > 0.

    Returns {"score": float | None, "contributions": {component: w_k * c_k / sum(w)},
             "used": [components in the score], "missing": [components with weight > 0 but unknown]}.
    The contributions add up to the score. The score is None if no weighted component is known
    (for example all weights are 0).
    """
    weights = normalize_weights(DEFAULT_WEIGHTS if weights is None else weights)
    used = [k for k in COMPONENTS if weights[k] > 0 and comps.get(k) is not None]
    missing = [k for k in COMPONENTS if weights[k] > 0 and comps.get(k) is None]
    total = sum(weights[k] for k in used)
    if total == 0:
        return {"score": None, "contributions": {}, "used": [], "missing": missing}
    contributions = {k: weights[k] * comps[k] / total for k in used}
    return {"score": sum(contributions.values()), "contributions": contributions,
            "used": used, "missing": missing}


def rank(items, weights=None):
    """
    Sorts (id, comps) pairs by weighted score, highest first; signals without a score go last.
    Returns [(id, result of weighted_score)].
    """
    scored = [(sid, weighted_score(comps, weights)) for sid, comps in items]
    return sorted(scored, key=lambda item: (item[1]["score"] is None, -(item[1]["score"] or 0.0)))
