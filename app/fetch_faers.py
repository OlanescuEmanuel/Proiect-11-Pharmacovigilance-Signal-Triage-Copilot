"""
Collects real FAERS data from the openFDA API for the signals shown in the app and saves it to
data/signals_faers.json.

Which signals: for every monitored drug (MONITORED_DRUGS), its most reported adverse events
(TOP_EVENTS_PER_DRUG, administrative terms such as "off label use" or "drug ineffective" left out),
plus a few pairs kept on purpose (EXTRA_PAIRS). About 600 drug-event pairs in all.

For each pair we collect:
  - the 2x2 contingency table counts (a, b, c, d) needed for PRR / ROR / IC
  - the number of serious reports and deaths
  - the monthly evolution of the reports
  - the sex distribution and a few recent example cases (raw drug names included)
  - the Stage 4 model inputs: number of reporting countries, reports with a known age and
    reports of patients under 40 (same queries as stage2/build_features.py)

Most counts come from one "count" query per drug (e.g. "for this drug, how many serious reports
per event?"), so the cost grows with the number of drugs, not of pairs; only the monthly counts,
the countries, the sex and the example cases need one query per pair.

Run:  python fetch_faers.py             (about 3,000 requests, ~40 min; set OPENFDA_API_KEY for 120,000 / day)
      python fetch_faers.py --refresh   (new FAERS quarter: ignore the cached answers)
The answers are cached in data/.openfda_cache.json (not in git, ~0.9 GB), so a stopped run resumes where
it left off and a change of the lists only asks for what is new.
"""

import json
import os
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.fda.gov/drug/event.json"
API_KEY = os.environ.get("OPENFDA_API_KEY")
DATA = Path(__file__).resolve().parent / "data"
OUT_FILE = DATA / "signals_faers.json"
CACHE_FILE = DATA / ".openfda_cache.json"

# Widely used drugs from different therapeutic classes, matched on the active ingredient.
MONITORED_DRUGS = [
    "atorvastatin", "simvastatin", "rosuvastatin",            # statins
    "levofloxacin", "ciprofloxacin", "amoxicillin",           # antibiotics
    "metformin", "pioglitazone", "empagliflozin", "semaglutide", "tirzepatide",   # diabetes / obesity
    "amlodipine", "lisinopril", "warfarin", "apixaban",      # cardiovascular / anticoagulants
    "sertraline", "escitalopram", "quetiapine", "aripiprazole",   # psychiatry
    "gabapentin", "pregabalin",                               # neuropathic pain / epilepsy
    "montelukast", "omeprazole", "ibuprofen", "naproxen", "prednisone",
    "methotrexate", "isotretinoin", "finasteride", "varenicline",
]
TOP_EVENTS_PER_DRUG = 20

# Pairs kept even if they are not among the drug's most reported events (the first demo signals).
EXTRA_PAIRS = [
    ("atorvastatin", "RHABDOMYOLYSIS"), ("levofloxacin", "TENDON RUPTURE"), ("semaglutide", "PANCREATITIS"),
    ("montelukast", "SUICIDAL IDEATION"), ("pioglitazone", "BLADDER CANCER"), ("metformin", "NAUSEA"),
    ("atorvastatin", "HEADACHE"), ("tirzepatide", "PANCREATITIS"),
]

# MedDRA terms that describe how the drug was used, not a reaction of the patient.
ADMINISTRATIVE = re.compile(
    r"PRODUCT|OFF LABEL|INEFFECTIVE|DOSE|WRONG|INCORRECT|NO ADVERSE|ADMINISTRATION|MEDICATION ERROR|"
    r"UNAPPROVED|EXPOSURE|DRUG INTERACTION|THERAPY|THERAPEUTIC|TREATMENT NONCOMPLIANCE|INTENTIONAL|TOXICITY TO VARIOUS|"
    r"CONDITION AGGRAVATED|DISEASE PROGRESSION|^DEATH$|INSURANCE|PRESCRIBED|LABEL|DRUG ABUSE|DEPENDENCE|"
    r"OVERDOSE|ILLNESS$|INAPPROPRIATE|MISUSE|INFUSION|INJECTION SITE|DEVICE|UNEVALUABLE"
)
SEX = {"0": "Unknown", "1": "Male", "2": "Female"}
YEARS = "patient.patientonsetageunit:801"                    # 801 = age given in years


# ---------------------------------------------------------------- openFDA queries (cached)
_cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
_new_answers = 0
_lock = threading.Lock()
WORKERS = 4                                                  # parallel requests (openFDA: 240 / minute with a key)


def get(params):
    """GET with retries (rate limit, slow connection); every answer is cached on disk."""
    global _new_answers
    key = json.dumps(params, sort_keys=True)
    if key in _cache:
        return _cache[key]
    query = {**params, "api_key": API_KEY} if API_KEY else params
    for attempt in range(6):
        try:
            response = requests.get(API, params=query, timeout=60)
        except (requests.Timeout, requests.ConnectionError):
            time.sleep(5 * (attempt + 1))
            continue
        if response.status_code == 404:                     # openFDA: nothing matches
            answer = {"meta": {"results": {"total": 0}}, "results": []}
            break
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        response.raise_for_status()
        answer = response.json()
        time.sleep(WORKERS * 0.26 if API_KEY else 0.5)       # stay under 240 requests / minute
        break
    else:
        raise RuntimeError(f"openFDA request failed: {params}")
    with _lock:
        _cache[key] = answer
        _new_answers += 1
    return answer


def save_cache():
    with _lock:
        text = json.dumps(_cache)
    CACHE_FILE.write_text(text, encoding="utf-8")


# Recent drugs that openFDA has not mapped to their ingredient yet: reporters write the brand name
# (tirzepatide: 3,776 reports under its own name, about 180,000 as Mounjaro / Zepbound).
ALIASES = {
    "tirzepatide": ["mounjaro", "zepbound"],
    "semaglutide": ["ozempic", "wegovy", "rybelsus"],
}


def drug_query(drug):
    # as in stage2/build_features.py: generic name (FDA-normalized) or the name as reported, + brand aliases
    names = [drug] + ALIASES.get(drug, [])
    parts = [f'patient.drug.openfda.generic_name:"{n}" OR patient.drug.medicinalproduct:"{n}"' for n in names]
    return "(" + " OR ".join(parts) + ")"


def event_query(event):
    return f'patient.reaction.reactionmeddrapt.exact:"{event}"'


def total(search=None):
    params = {"limit": 1} | ({"search": search} if search else {})
    return get(params)["meta"]["results"]["total"]


def count_by(search, field, limit=1000):
    return get({"search": search, "count": field, "limit": limit}).get("results", [])


def per_event(search):
    """For the reports matching `search`: number of reports per MedDRA event (top 1000 events)."""
    return {r["term"]: r["count"] for r in count_by(search, "patient.reaction.reactionmeddrapt.exact")}


def monthly_counts(search):
    """openFDA counts per day -> aggregated per month (YYYY-MM)."""
    months = defaultdict(int)
    for row in get({"search": search, "count": "receivedate"}).get("results", []):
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


# ---------------------------------------------------------------- main
def main():
    if not API_KEY:
        print("No OPENFDA_API_KEY set: openFDA allows only 1,000 requests a day without a key.")
    n_total = total()
    event_totals = {}
    signals = []
    extra = defaultdict(list)
    for drug, event in EXTRA_PAIRS:
        extra[drug].append(event)

    for i, drug in enumerate(MONITORED_DRUGS, 1):
        dq = drug_query(drug)
        n_drug = total(dq)
        # one count query per drug and per field: number of reports per event
        reports = per_event(dq)
        serious = per_event(f"{dq} AND serious:1")
        deaths = per_event(f"{dq} AND seriousnessdeath:1")
        age_known = per_event(f"{dq} AND _exists_:patient.patientonsetage AND {YEARS}")
        age_under40 = per_event(f"{dq} AND patient.patientonsetage:[0 TO 39] AND {YEARS}")

        # "^" stands for an apostrophe in FAERS (CROHN^S DISEASE) and cannot be searched in openFDA
        top = [e for e in reports if not ADMINISTRATIVE.search(e) and "^" not in e][:TOP_EVENTS_PER_DRUG]
        events = top + [e for e in extra[drug] if e not in top]
        print(f"[{i}/{len(MONITORED_DRUGS)}] {drug}: {n_drug:,} reports, {len(events)} events")

        for event in events:
            if event not in event_totals:
                event_totals[event] = total(event_query(event))

        def pair_data(event):
            pair = f"{dq} AND {event_query(event)}"
            a = reports[event] if event in reports else total(pair)
            b = n_drug - a
            c = event_totals[event] - a
            return {
                "id": f"{drug}__{event}".lower().replace(" ", "_"),
                "drug": drug,
                "event": event,
                "a": a, "b": b, "c": c, "d": n_total - a - b - c,
                "serious": serious.get(event, 0),
                "deaths": deaths.get(event, 0),
                "age_known": age_known.get(event, 0),
                "age_under40": age_under40.get(event, 0),
                "n_countries": len(count_by(pair, "occurcountry.exact")),
                "monthly": monthly_counts(pair),
                "sex": {SEX.get(str(r["term"]), "Unknown"): r["count"] for r in count_by(pair, "patient.patientsex")},
                "examples": example_cases(pair),
                "top_event_rank": top.index(event) + 1 if event in top else None,
            }

        with ThreadPoolExecutor(WORKERS) as pool:
            signals.extend(pool.map(pair_data, events))
        save_cache()

    OUT_FILE.write_text(json.dumps({
        "source": "openFDA FAERS drug/event API (https://open.fda.gov/apis/drug/event/)",
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_reports": n_total,
        "monitored_drugs": MONITORED_DRUGS,
        "signals": signals,
    }, indent=1), encoding="utf-8")
    print(f"Saved {len(signals)} signals to {OUT_FILE}")


if __name__ == "__main__":
    import sys
    if "--refresh" in sys.argv:        # new FAERS quarter: forget the cached answers and ask openFDA again
        CACHE_FILE.unlink(missing_ok=True)
        _cache.clear()
    main()
