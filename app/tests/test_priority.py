"""
Tests of the weighted priority score (app/priority.py).

    cd app
    python -m pytest tests -q

The last tests run on the real data of the app (data/signals_faers.json, 605 signals) and the real
model, without network: the novelty component is passed in, not downloaded.
"""

import json
import math
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

import priority  # noqa: E402
from priority import (COMPONENTS, DEFAULT_WEIGHTS, components, seriousness_component,  # noqa: E402
                      trend_change, trend_component, weighted_score)


# ---------------------------------------------------------------- components
def test_default_weights_cover_all_components_and_sum_to_one():
    assert set(DEFAULT_WEIGHTS) == set(COMPONENTS)
    assert math.isclose(sum(DEFAULT_WEIGHTS.values()), 1.0)


@pytest.mark.parametrize("change, expected", [
    (-1.0, 0.0), (-0.5, 0.25), (0.0, 0.5), (0.5, 0.75), (1.0, 1.0),
    (3.0, 1.0), (float("inf"), 1.0), (-2.0, 0.0), (None, None),
])
def test_trend_component_mapping(change, expected):
    assert trend_component(change) == expected


def test_trend_change_uses_the_end_of_the_data_not_of_the_signal():
    monthly = {"2024-10": 10, "2025-03": 10}            # nothing after 2025-03
    assert trend_change(monthly, "2025-09") == float("inf")   # 20 in 2024-10..2025-09, 0 before
    assert trend_change(monthly, "2026-09") == -1.0           # 0 recent vs 20 in 2024-10..2025-09


def test_trend_change_windows_and_edge_cases():
    monthly = {"2024-12": 4, "2025-06": 6, "2025-12": 15}
    # recent = 2025-01..2025-12 = 21, previous = 2024-01..2024-12 = 4
    assert trend_change(monthly, "2025-12") == pytest.approx((21 - 4) / 4)
    assert trend_change({"2026-05": 3}, "2026-09") == float("inf")   # new event: nothing before
    assert trend_change({"2020-01": 3}, "2026-09") is None           # nothing in either window
    assert trend_change({}, "2026-09") is None
    assert trend_change({"2026-05": 3}, None) is None


def test_seriousness_component():
    assert seriousness_component({"cases": 10, "serious_pct": 0, "death_pct": 0}) == 0.0
    assert seriousness_component({"cases": 10, "serious_pct": 100, "death_pct": 0}) == 0.5
    assert seriousness_component({"cases": 10, "serious_pct": 100, "death_pct": 100}) == 1.0
    assert seriousness_component({"cases": 0, "serious_pct": 0, "death_pct": 0}) is None
    assert seriousness_component(None) is None


def test_components_without_prediction_or_novelty_are_unknown():
    signal = {"monthly": {"2025-06": 5, "2026-06": 5}}
    stats = {"cases": 10, "serious_pct": 50, "death_pct": 10}
    comps = components(signal, stats, prediction=None, end_month="2026-09")
    assert comps == {"evidence": None, "seriousness": 0.3, "trend": 0.5, "novelty": None}
    comps = components(signal, stats, {"score": 0.8}, "2026-09", novelty_result={"on_label": False})
    assert comps["evidence"] == 0.8 and comps["novelty"] == 1.0
    assert components(signal, stats, None, "2026-09", {"on_label": True})["novelty"] == 0.0
    assert components(signal, stats, None, "2026-09", {"on_label": None})["novelty"] is None


# ---------------------------------------------------------------- weighted score
FULL = {"evidence": 0.8, "seriousness": 0.4, "trend": 0.6, "novelty": 1.0}


def test_weighted_score_is_the_weighted_mean_and_contributions_add_up():
    result = weighted_score(FULL, DEFAULT_WEIGHTS)
    assert result["score"] == pytest.approx(0.4 * 0.8 + 0.2 * 0.4 + 0.2 * 0.6 + 0.2 * 1.0)
    assert sum(result["contributions"].values()) == pytest.approx(result["score"])
    assert result["used"] == COMPONENTS and result["missing"] == []


def test_weights_do_not_need_to_sum_to_one():
    a = weighted_score(FULL, {"evidence": 2, "seriousness": 1, "trend": 1, "novelty": 1})
    b = weighted_score(FULL, {"evidence": 0.4, "seriousness": 0.2, "trend": 0.2, "novelty": 0.2})
    assert a["score"] == pytest.approx(b["score"])


def test_a_single_weight_gives_that_component():
    for k in COMPONENTS:
        assert weighted_score(FULL, {k: 1})["score"] == pytest.approx(FULL[k])


def test_unknown_component_is_left_out_and_weights_renormalized():
    comps = dict(FULL, novelty=None)
    result = weighted_score(comps, DEFAULT_WEIGHTS)
    assert result["missing"] == ["novelty"]
    assert result["score"] == pytest.approx((0.4 * 0.8 + 0.2 * 0.4 + 0.2 * 0.6) / 0.8)
    assert 0.0 <= result["score"] <= 1.0


def test_all_weights_zero_or_all_unknown_gives_no_score():
    assert weighted_score(FULL, {k: 0 for k in COMPONENTS})["score"] is None
    assert weighted_score({k: None for k in COMPONENTS})["score"] is None


def test_invalid_weights_are_rejected():
    with pytest.raises(ValueError):
        weighted_score(FULL, {"evidence": -0.1})
    with pytest.raises(ValueError):
        weighted_score(FULL, {"severity": 1})


def test_rank_puts_signals_without_score_last():
    items = [("low", dict(FULL, evidence=0.1)), ("none", {k: None for k in COMPONENTS}),
             ("high", dict(FULL, evidence=0.9))]
    assert [sid for sid, _ in priority.rank(items)] == ["high", "low", "none"]


def test_lookup_novelty_never_raises(monkeypatch):
    """Without the novelty module (or if it fails) the result is None, not an exception."""
    monkeypatch.setitem(sys.modules, "novelty", None)          # makes `from novelty import ...` fail
    assert priority.lookup_novelty("atorvastatin", "headache") is None


# ---------------------------------------------------------------- on the real data of the app
@pytest.fixture(scope="module")
def app_signals():
    import real_model
    import signal_stats
    data = json.loads((APP / "data" / "signals_faers.json").read_text(encoding="utf-8"))
    end = max(m for s in data["signals"] for m in s["monthly"])
    out = []
    for s in data["signals"]:
        stats = signal_stats.compute_all(s)
        out.append((s["id"], components(s, stats, real_model.predict(s, stats, end_month=end), end)))
    return out


def test_real_data_components_are_in_range(app_signals):
    assert len(app_signals) == 605
    for _, comps in app_signals:
        for k in ("evidence", "seriousness"):
            assert 0.0 <= comps[k] <= 1.0
        assert comps["trend"] is None or 0.0 <= comps["trend"] <= 1.0
        assert comps["novelty"] is None                       # not checked in this test


def test_evidence_only_weights_reproduce_the_model_ranking(app_signals):
    ranked = priority.rank(app_signals, {"evidence": 1})
    scores = [r["score"] for _, r in ranked]
    assert scores == sorted(scores, reverse=True)
    by_evidence = sorted(app_signals, key=lambda item: -item[1]["evidence"])
    assert [c["evidence"] for _, c in by_evidence] == scores


def test_raising_the_trend_weight_moves_growing_signals_up(app_signals):
    """Sanity check of the sliders: more weight on the trend -> the fastest-growing signals rise."""
    def mean_trend_of_top(weights, n=50):
        top = {sid for sid, _ in priority.rank(app_signals, weights)[:n]}
        return sum(c["trend"] or 0 for sid, c in app_signals if sid in top) / n
    assert mean_trend_of_top({"evidence": 0.5, "trend": 0.5}) > mean_trend_of_top({"evidence": 1})
