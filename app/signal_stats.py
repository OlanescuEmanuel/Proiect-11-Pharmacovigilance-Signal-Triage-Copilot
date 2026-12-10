"""
Standard pharmacovigilance disproportionality statistics, computed from the 2x2 table:

                    event     other events
    drug              a            b
    other drugs       c            d

These are the classic (non-AI) indicators used by FDA / EMA / WHO-UMC and will also serve
as features and as the rule-based baseline for the AI model in the next stages.
"""

import math


def prr(a, b, c, d):
    """Proportional Reporting Ratio with 95% confidence interval (Evans et al., 2001)."""
    value = (a / (a + b)) / (c / (c + d))
    se = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    return value, value * math.exp(-1.96 * se), value * math.exp(1.96 * se)


def ror(a, b, c, d):
    """Reporting Odds Ratio with 95% confidence interval."""
    value = (a * d) / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return value, value * math.exp(-1.96 * se), value * math.exp(1.96 * se)


def information_component(a, b, c, d):
    """Simplified (shrunk) Information Component, as in BCPNN (Bate et al., 1998)."""
    n = a + b + c + d
    expected = (a + b) * (a + c) / n
    return math.log2((a + 0.5) / (expected + 0.5))


def chi_square(a, b, c, d):
    """Chi-square with Yates correction."""
    n = a + b + c + d
    numerator = n * (abs(a * d - b * c) - n / 2) ** 2
    return numerator / ((a + b) * (c + d) * (a + c) * (b + d))


def evans_signal(a, prr_value, chi2):
    """Classic rule-based signal criterion: PRR >= 2, chi2 >= 4, at least 3 cases."""
    return a >= 3 and prr_value >= 2 and chi2 >= 4


def trend_last_12_months(monthly):
    """Reports in the last 12 months vs. the previous 12 months (relative change)."""
    months = sorted(monthly)
    if not months:
        return 0, 0, None
    last_year, _ = map(int, months[-1].split("-"))
    _, last_month = map(int, months[-1].split("-"))
    # index months as year*12+month so we can compare windows
    idx = {m: int(m[:4]) * 12 + int(m[5:]) for m in months}
    end = last_year * 12 + last_month
    recent = sum(monthly[m] for m in months if end - 12 < idx[m] <= end)
    previous = sum(monthly[m] for m in months if end - 24 < idx[m] <= end - 12)
    change = (recent - previous) / previous if previous else None
    return recent, previous, change


def compute_all(signal):
    """All indicators for one signal dict (as saved by fetch_faers.py)."""
    a, b, c, d = signal["a"], signal["b"], signal["c"], signal["d"]
    prr_v, prr_lo, prr_hi = prr(a, b, c, d)
    ror_v, ror_lo, ror_hi = ror(a, b, c, d)
    chi2 = chi_square(a, b, c, d)
    recent, previous, change = trend_last_12_months(signal["monthly"])
    return {
        "cases": a,
        "prr": prr_v, "prr_lo": prr_lo, "prr_hi": prr_hi,
        "ror": ror_v, "ror_lo": ror_lo, "ror_hi": ror_hi,
        "ic": information_component(a, b, c, d),
        "chi2": chi2,
        "evans_signal": evans_signal(a, prr_v, chi2),
        "serious_pct": 100 * signal["serious"] / a if a else 0,
        "death_pct": 100 * signal["deaths"] / a if a else 0,
        "reports_last_12m": recent,
        "reports_prev_12m": previous,
        "trend_12m": change,
    }
