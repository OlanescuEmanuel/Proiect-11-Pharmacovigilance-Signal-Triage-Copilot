"""
Collects real FAERS data from the openFDA API for a small list of drug-event pairs
(candidate signals) and saves it to ../data/signals_faers.json.

For each pair we collect:
  - the 2x2 contingency table counts (a, b, c, d) needed for PRR / ROR / IC
  - the number of serious reports and deaths
  - the monthly evolution of the reports
  - the sex distribution
  - a few recent example cases (raw drug names included, to show the normalization problem)

Run:  python fetch_faers.py
openFDA without an API key allows 240 requests/minute and 1000/day - this script uses ~50.
"""

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.fda.gov/drug/event.json"
OUT_FILE = Path(__file__).resolve().parent.parent / "data" / "signals_faers.json"

# Candidate signals monitored in the MVP.
# drug = active ingredient (matched on the FDA-normalized generic name),
# event = MedDRA Preferred Term, as coded in FAERS.
CANDIDATE_SIGNALS = [
    {"drug": "atorvastatin", "event": "RHABDOMYOLYSIS"},
    {"drug": "levofloxacin", "event": "TENDON RUPTURE"},
    {"drug": "semaglutide", "event": "PANCREATITIS"},
    {"drug": "montelukast", "event": "SUICIDAL IDEATION"},
    {"drug": "pioglitazone", "event": "BLADDER CANCER"},
    {"drug": "metformin", "event": "NAUSEA"},
    {"drug": "atorvastatin", "event": "HEADACHE"},
]


def drug_query(drug):
    return f'patient.drug.openfda.generic_name:"{drug}"'


def event_query(event):
    return f'patient.reaction.reactionmeddrapt.exact:"{event}"'


def get(params):
    """GET with a small delay and retries (openFDA rate limit)."""
    for attempt in range(4):
        response = requests.get(API, params=params, timeout=60)
        if response.status_code == 404:  # openFDA returns 404 when nothing matches
            return {"meta": {"results": {"total": 0}}, "results": []}
        if response.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        response.raise_for_status()
        time.sleep(0.3)
        return response.json()
    raise RuntimeError(f"openFDA request failed: {params}")


def total(search=None):
    params = {"limit": 1}
    if search:
        params["search"] = search
    return get(params)["meta"]["results"]["total"]


def count_by(search, field):
    return get({"search": search, "count": field}).get("results", [])


def monthly_counts(search):
    """openFDA counts per day -> aggregated per month (YYYY-MM)."""
    months = defaultdict(int)
    for row in count_by(search, "receivedate"):
        months[f"{row['time'][:4]}-{row['time'][4:6]}"] += row["count"]
    return dict(sorted(months.items()))


def example_cases(search, n=5):
    data = get({"search": search, "limit": n, "sort": "receivedate:desc"})
    cases = []
    for report in data.get("results", []):
        patient = report.get("patient", {})
        cases.append({
            "report_id": report.get("safetyreportid"),
            "received": report.get("receivedate"),
            "country": report.get("occurcountry") or report.get("primarysourcecountry"),
            "serious": report.get("serious") == "1",
            "death": report.get("seriousnessdeath") == "1",
            "age": patient.get("patientonsetage"),
            "age_unit": patient.get("patientonsetageunit"),
            "sex": {"1": "M", "2": "F"}.get(patient.get("patientsex"), "?"),
            # raw names as written by the reporter (brand names, typos, combinations...)
            "drugs_as_reported": [d.get("medicinalproduct") for d in patient.get("drug", [])][:6],
            "reactions": [r.get("reactionmeddrapt") for r in patient.get("reaction", [])][:6],
        })
    return cases


def main():
    print("Fetching total number of FAERS reports...")
    n_total = total()
    drug_totals, event_totals = {}, {}
    signals = []

    for signal in CANDIDATE_SIGNALS:
        drug, event = signal["drug"], signal["event"]
        print(f"  {drug} - {event}")
        dq, eq = drug_query(drug), event_query(event)
        pair = f"{dq} AND {eq}"

        if drug not in drug_totals:
            drug_totals[drug] = total(dq)
        if event not in event_totals:
            event_totals[event] = total(eq)

        a = total(pair)
        b = drug_totals[drug] - a
        c = event_totals[event] - a
        d = n_total - a - b - c

        signals.append({
            "id": f"{drug}__{event}".lower().replace(" ", "_"),
            "drug": drug,
            "event": event,
            "a": a, "b": b, "c": c, "d": d,
            "serious": total(f"{pair} AND serious:1"),
            "deaths": total(f"{pair} AND seriousnessdeath:1"),
            "monthly": monthly_counts(pair),
            "sex": {
                {"0": "Unknown", "1": "Male", "2": "Female"}.get(str(r["term"]), "Unknown"): r["count"]
                for r in count_by(pair, "patient.patientsex")
            },
            "examples": example_cases(pair),
        })

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps({
        "source": "openFDA FAERS drug/event API (https://open.fda.gov/apis/drug/event/)",
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_reports": n_total,
        "signals": signals,
    }, indent=2), encoding="utf-8")
    print(f"Saved {len(signals)} signals to {OUT_FILE}")


if __name__ == "__main__":
    main()
