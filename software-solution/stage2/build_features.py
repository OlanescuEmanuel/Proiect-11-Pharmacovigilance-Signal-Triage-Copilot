"""
Step 2 - the features: FAERS statistics for every pair of the reference set.

For each drug-outcome pair in ../../data/reference_set.csv this script asks openFDA for the
2x2 table counts (a, b, c, d), the serious and fatal reports and the monthly reports, then computes
the features the models learn from. Output: ../../data/omop_features.csv (one row per pair).

Matching rules (the same for every pair):
- drug:    FDA-normalized generic name OR the raw name written by the reporter (medicinalproduct),
           plus a few aliases for names written differently in OMOP (ALIASES). The raw name is
           needed for withdrawn drugs (e.g. trovafloxacin), which have no FDA normalization.
- outcome: at least one of the MedDRA terms in reference_set.OUTCOME_TERMS.

Raw counts are cached in ../../data/omop_counts.json, so the script can be stopped and resumed.

The same pipeline builds the EU-ADR external test set (Stage 3): euadr_reference_set.csv ->
euadr_counts.json -> euadr_features.csv (run with the argument "euadr").

Run:  $env:OPENFDA_API_KEY = "<your key>"   (PowerShell; free key: https://open.fda.gov/apis/authentication/)
      python build_features.py           (OMOP)
      python build_features.py euadr     (EU-ADR)
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from evaluate import FEATURES
from reference_set import OUTCOME_TERMS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import signal_stats  # noqa: E402  (PRR / chi-square of the classic Evans rule)

API = "https://api.fda.gov/drug/event.json"
API_KEY = os.environ.get("OPENFDA_API_KEY")
DATA = Path(__file__).resolve().parents[2] / "data"
REFERENCE_FILE = DATA / "reference_set.csv"
CACHE_FILE = DATA / "omop_counts.json"
OUT_FILE = DATA / "omop_features.csv"

# dataset -> (reference pairs, cache of raw counts, output features)
DATASETS = {
    "omop": (REFERENCE_FILE, CACHE_FILE, OUT_FILE),
    "euadr": (DATA / "euadr_reference_set.csv", DATA / "euadr_counts.json", DATA / "euadr_features.csv"),
}

# OMOP names that FAERS writes differently (or ingredients sold inside another product)
ALIASES = {
    "chlorazepate": ["clorazepate"],
    "mefenamate": ["mefenamic acid"],
    "estrogens, conjugated (usp)": ["conjugated estrogens", "estrogens, conjugated"],
    "tetrahydrocannabinol": ["dronabinol"],
    "lithium citrate": ["lithium"],
    "factor viia": ["coagulation factor viia", "eptacog alfa"],
    "amylases": ["pancrelipase"],
    "endopeptidases": ["pancrelipase"],
    "thyroxine": ["levothyroxine"],          # EU-ADR; written "levothyroxine" in FAERS (~40x more reports)
}

# Stage 4 - indications that can themselves cause the outcome (confounding by indication), e.g. lactulose
# is given for cirrhosis, which itself causes GI bleeding. All terms checked to exist in FAERS
# (patient.drug.drugindication; "CIRRHOSIS" and "OESOPHAGEAL VARICES" do not exist as written).
CONFOUNDING_INDICATIONS = {
    "acute_liver_injury": [
        "HEPATIC CIRRHOSIS", "CIRRHOSIS ALCOHOLIC", "HEPATITIS B", "HEPATITIS C",
        "CHRONIC HEPATITIS", "HEPATIC ENCEPHALOPATHY", "LIVER DISORDER", "ALCOHOLISM"
    ],
    "upper_gi_bleeding": [
        "HEPATIC CIRRHOSIS", "CIRRHOSIS ALCOHOLIC", "PEPTIC ULCER", "GASTRIC ULCER", "DUODENAL ULCER",
        "GASTROINTESTINAL HAEMORRHAGE", "GASTRITIS", "VARICES OESOPHAGEAL", "OESOPHAGEAL VARICES HAEMORRHAGE",
        "PORTAL HYPERTENSION"
    ],
    "acute_kidney_injury": [
        "CHRONIC KIDNEY DISEASE", "RENAL FAILURE", "RENAL IMPAIRMENT",
        "DIABETES MELLITUS", "HYPERTENSION", "NEPHROPATHY", "SEPSIS"
    ],
    "acute_myocardial_infarction": [
        "CORONARY ARTERY DISEASE", "ANGINA PECTORIS", "MYOCARDIAL INFARCTION",
        "ISCHAEMIC HEART DISEASE", "ARTERIOSCLEROSIS", "ATRIAL FIBRILLATION", "HYPERTENSION"
    ],
    # the 6 EU-ADR outcomes that are not in OMOP (otherwise indication_pct would be 0 for all of them)
    "anaphylaxis": ["ANAPHYLACTIC REACTION", "HYPERSENSITIVITY", "URTICARIA", "PREMEDICATION",
                    "ANAPHYLAXIS PROPHYLAXIS"],
    "aplastic_anaemia": ["APLASTIC ANAEMIA", "MYELODYSPLASTIC SYNDROME", "BONE MARROW FAILURE",
                         "PAROXYSMAL NOCTURNAL HAEMOGLOBINURIA"],
    "leukopenia_neutropenia": ["NEUTROPENIA", "FEBRILE NEUTROPENIA", "LEUKOPENIA", "ACUTE MYELOID LEUKAEMIA",
                               "ACUTE LYMPHOCYTIC LEUKAEMIA"],
    "rhabdomyolysis": ["SEPSIS", "SEIZURE", "STATUS EPILEPTICUS", "ALCOHOLISM"],
    "stevens_johnson_syndrome": ["STEVENS-JOHNSON SYNDROME", "TOXIC EPIDERMAL NECROLYSIS", "MYCOPLASMA INFECTION"],
    "cardiac_valve_fibrosis": ["CARDIAC FAILURE", "CARDIAC FAILURE CONGESTIVE", "MITRAL VALVE INCOMPETENCE",
                               "AORTIC VALVE STENOSIS", "ATRIAL FIBRILLATION", "HYPERTENSION"],
}


# ---------------------------------------------------------------- openFDA queries

def indication_query(outcome):
    terms = CONFOUNDING_INDICATIONS.get(outcome, [])
    if not terms:
        return None
    joined = " ".join(f'"{t}"' for t in terms)
    return f"patient.drug.drugindication.exact:({joined})"


def drug_query(drug):
    names = [drug] + ALIASES.get(drug, [])
    parts = [f'patient.drug.openfda.generic_name:"{n}" OR patient.drug.medicinalproduct:"{n}"' for n in names]
    return "(" + " OR ".join(parts) + ")"


def event_query(outcome):
    terms = " ".join(f'"{t}"' for t in OUTCOME_TERMS[outcome])   # space-separated terms = OR
    return f"patient.reaction.reactionmeddrapt.exact:({terms})"


def get(params):
    if API_KEY:
        params = {**params, "api_key": API_KEY}
    for attempt in range(5):
        try:
            response = requests.get(API, params=params, timeout=60)
        except (requests.Timeout, requests.ConnectionError):  # slow / dropped connection: retry
            time.sleep(5 * (attempt + 1))
            continue
        if response.status_code == 404:          # openFDA: nothing matches
            return {"meta": {"results": {"total": 0}}, "results": []}
        if response.status_code == 429 or response.status_code >= 500:   # rate limit / server hiccup: retry
            time.sleep(5 * (attempt + 1))
            continue
        response.raise_for_status()
        time.sleep(0.26 if API_KEY else 0.5)     # stay under 240 requests / minute
        return response.json()
    raise RuntimeError(f"openFDA request failed: {params}")


def total(search=None):
    params = {"limit": 1} | ({"search": search} if search else {})
    return get(params)["meta"]["results"]["total"]


def monthly_counts(search):
    months = {}
    for row in get({"search": search, "count": "receivedate"}).get("results", []):
        month = f"{row['time'][:4]}-{row['time'][4:6]}"
        months[month] = months.get(month, 0) + row["count"]
    return months


# ---------------------------------------------------------------- collect raw counts (cached)
def collect_counts(reference, cache_file=CACHE_FILE):
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    if "N" not in cache:
        cache["N"] = total()
    for i, row in enumerate(reference.itertuples(), 1):
        drug_key, event_key = f"drug:{row.drug}", f"event:{row.outcome}"
        if drug_key not in cache:
            cache[drug_key] = total(drug_query(row.drug))
        if event_key not in cache:
            cache[event_key] = total(event_query(row.outcome))
        if row.pair_id not in cache:
            pair = f"{drug_query(row.drug)} AND {event_query(row.outcome)}"
            a = total(pair)
            cache[row.pair_id] = {
                "a": a,
                "serious": total(f"{pair} AND serious:1") if a else 0,
                "deaths": total(f"{pair} AND seriousnessdeath:1") if a else 0,
                "monthly": monthly_counts(pair) if a else {},
            }

        # Stage 4: new fields, downloaded TOGETHER with their own denominators (a, n_drug), so that every
        # share has its numerator and denominator from the same FAERS snapshot (FAERS grows between
        # downloads: the Stage 2 counts are from June 2026). The Stage 2-3 features are not touched.
        # No "suspect drug" share: openFDA cannot tie the suspect role (drugcharacterization) to OUR drug -
        # it matches reports where ANY drug is suspect, i.e. almost all of them.
        if "s4" not in cache[row.pair_id]:
            pair = f"{drug_query(row.drug)} AND {event_query(row.outcome)}"
            s4_drug_key = f"drug_s4:{row.drug}"
            if s4_drug_key not in cache:
                cache[s4_drug_key] = total(drug_query(row.drug))
            a = total(pair)
            ind_q = indication_query(row.outcome)
            years = "patient.patientonsetageunit:801"            # 801 = age given in years
            cache[row.pair_id]["s4"] = {
                "a": a,
                "n_drug": cache[s4_drug_key],
                "hosp": total(f"{pair} AND seriousnesshospitalization:1") if a else 0,
                "lifethreat": total(f"{pair} AND seriousnesslifethreatening:1") if a else 0,
                "physician": total(f"{pair} AND primarysource.qualification:1") if a else 0,
                "age_known": total(f"{pair} AND _exists_:patient.patientonsetage AND {years}") if a else 0,
                "age_under40": total(f"{pair} AND patient.patientonsetage:[0 TO 39] AND {years}") if a else 0,
                "n_countries": len(get({"search": pair, "count": "occurcountry.exact", "limit": 1000})
                                   .get("results", [])) if a else 0,
                # % of the drug's reports with an indication that itself causes the outcome (approximate:
                # openFDA cannot tie the indication to OUR drug either, only to the report)
                "indication": total(f"{drug_query(row.drug)} AND {ind_q}") if ind_q and cache[s4_drug_key] else 0,
            }

        if i % 20 == 0 or i == len(reference):
            cache_file.write_text(json.dumps(cache))
            print(f"  {i}/{len(reference)} pairs")
    return cache


# ---------------------------------------------------------------- features
def last_month(cache):
    months = [m for value in cache.values() if isinstance(value, dict) for m in value["monthly"]]
    return max(months)


def trend_12m(monthly, end):
    """Relative change of the reports in the 12 months before `end` vs the 12 months before that."""
    end_index = int(end[:4]) * 12 + int(end[5:])
    index = {m: int(m[:4]) * 12 + int(m[5:]) for m in monthly}
    recent = sum(n for m, n in monthly.items() if end_index - 12 < index[m] <= end_index)
    previous = sum(n for m, n in monthly.items() if end_index - 24 < index[m] <= end_index - 12)
    return (recent - previous) / previous if previous else 0.0


def features(row, cache, end):
    counts = cache[row.pair_id]
    n_total, n_drug, n_event = cache["N"], cache[f"drug:{row.drug}"], cache[f"event:{row.outcome}"]
    a = counts["a"]
    b, c = n_drug - a, n_event - a
    d = n_total - a - b - c

    # +0.5 on every cell (Haldane correction), for all pairs: many negative pairs have a = 0
    ac, bc, cc, dc = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    prr = (ac / (ac + bc)) / (cc / (cc + dc))
    ror = (ac * dc) / (bc * cc)
    ror_lo = math.exp(math.log(ror) - 1.96 * math.sqrt(1 / ac + 1 / bc + 1 / cc + 1 / dc))
    expected = (a + b) * (a + c) / n_total
    chi2 = signal_stats.chi_square(a, b, c, d) if a else 0.0

    # classic Evans rule, on the uncorrected values (it needs at least 3 cases anyway)
    evans = a >= 3 and signal_stats.evans_signal(a, signal_stats.prr(a, b, c, d)[0], chi2)

    extra = {k: getattr(row, k) for k in ("in_omop", "new_outcome") if hasattr(row, k)}   # EU-ADR only
    return {
        "pair_id": row.pair_id, "drug": row.drug, "outcome": row.outcome, "label": row.label, **extra,
        "a": a, "n_drug": n_drug, "n_event": n_event,
        "log_a": math.log1p(a),
        "log_prr": math.log(prr),
        "log_ror": math.log(ror),
        "log_ror_lo": math.log(ror_lo),
        "ic": math.log2((a + 0.5) / (expected + 0.5)),
        "log_chi2": math.log1p(chi2),
        "serious_pct": 100 * counts["serious"] / a if a else 0.0,
        "death_pct": 100 * counts["deaths"] / a if a else 0.0,
        "trend_12m": trend_12m(counts["monthly"], end),
        "log_n_drug": math.log1p(n_drug),
        "prr": prr, "ror": ror,
        "evans_signal": int(evans),
        **stage4_features(counts["s4"]),
    }


def stage4_features(s4):
    """Stage 4 features: each share uses the numerator and denominator of the same (Stage 4) download."""
    a4, n_drug4, known = s4["a"], s4["n_drug"], s4["age_known"]
    return {
        "indication_pct": 100 * s4["indication"] / n_drug4 if n_drug4 else 0.0,
        "age_under40_pct": 100 * s4["age_under40"] / known if known else 0.0,
        "hosp_pct": 100 * s4["hosp"] / a4 if a4 else 0.0,
        "lifethreat_pct": 100 * s4["lifethreat"] / a4 if a4 else 0.0,
        "physician_pct": 100 * s4["physician"] / a4 if a4 else 0.0,
        "n_countries": s4["n_countries"],
    }


def main(dataset="omop"):
    reference_file, cache_file, out_file = DATASETS[dataset]
    if not API_KEY:
        print("No OPENFDA_API_KEY set: limited to 1,000 requests/day, the script will need several days.")
    reference = pd.read_csv(reference_file)
    print(f"Collecting FAERS counts for {len(reference)} {dataset} pairs (cached in {cache_file.name})...")
    cache = collect_counts(reference, cache_file)
    end = last_month(cache)
    table = pd.DataFrame([features(row, cache, end) for row in reference.itertuples()])
    table.to_csv(out_file, index=False)
    print(f"Saved {len(table)} pairs x {len(FEATURES)} features to {out_file} (FAERS data until {end})")
    print(table.groupby("label")[["a", "prr", "serious_pct", "evans_signal"]].median().to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "omop")
