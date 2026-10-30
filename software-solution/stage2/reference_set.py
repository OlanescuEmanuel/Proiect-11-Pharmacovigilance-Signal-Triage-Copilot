"""
Step 1 - the labels: OMOP reference set.

Downloads the OMOP reference set (Ryan et al., 2013) from the OHDSI MethodEvaluation repository
and saves it as ../../data/reference_set.csv, one row per drug-outcome pair:

    drug, outcome, label   (label 1 = the drug causes the outcome, 0 = it does not)

399 pairs = 165 positive controls + 234 negative controls, for 4 outcomes. The reference set
was built by experts from drug labels and the literature, so it is our ground truth.

FAERS codes reactions as MedDRA Preferred Terms, so each OMOP outcome is mapped below to the
list of MedDRA terms that describe it (OUTCOME_TERMS); a report "has the outcome" if it contains
at least one of these terms.

Run:  python reference_set.py        (needs: pip install pyreadr)
"""

import tempfile
from pathlib import Path

import pandas as pd
import pyreadr
import requests

SOURCE_URL = "https://raw.githubusercontent.com/OHDSI/MethodEvaluation/main/data/omopReferenceSet.rda"
OUT_FILE = Path(__file__).resolve().parents[2] / "data" / "reference_set.csv"

OMOP_OUTCOMES = {
    "OMOP Acute Liver Failure 1": "acute_liver_injury",
    "OMOP Acute myocardial Infarction  1": "acute_myocardial_infarction",
    "OMOP Acute Renal Failure 1": "acute_kidney_injury",
    "HOI Upper GI #3": "upper_gi_bleeding",
}

# MedDRA Preferred Terms used to find each outcome in FAERS (all checked to exist in FAERS).
# Unspecific terms are left out on purpose: RENAL FAILURE (can be chronic) and
# GASTROINTESTINAL HAEMORRHAGE (can be lower GI).
OUTCOME_TERMS = {
    "acute_liver_injury": [
        "ACUTE HEPATIC FAILURE", "HEPATIC FAILURE", "DRUG-INDUCED LIVER INJURY", "LIVER INJURY",
        "HEPATOTOXICITY", "HEPATITIS ACUTE", "HEPATITIS FULMINANT", "HEPATOCELLULAR INJURY",
    ],
    "acute_myocardial_infarction": ["ACUTE MYOCARDIAL INFARCTION", "MYOCARDIAL INFARCTION"],
    "acute_kidney_injury": ["ACUTE KIDNEY INJURY", "RENAL FAILURE ACUTE", "RENAL INJURY", "NEPHROPATHY TOXIC"],
    "upper_gi_bleeding": [
        "UPPER GASTROINTESTINAL HAEMORRHAGE", "GASTRIC HAEMORRHAGE", "DUODENAL ULCER HAEMORRHAGE",
        "GASTRIC ULCER HAEMORRHAGE", "PEPTIC ULCER HAEMORRHAGE", "OESOPHAGEAL HAEMORRHAGE",
        "HAEMATEMESIS", "MELAENA",
    ],
}


def download_reference_set():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "omopReferenceSet.rda"
        response = requests.get(SOURCE_URL, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
        return next(iter(pyreadr.read_r(str(path)).values()))


def main():
    raw = download_reference_set()
    reference = pd.DataFrame({
        "drug": raw["exposureName"].str.strip().str.lower(),
        "outcome": raw["outcomeName"].astype(str).map(OMOP_OUTCOMES),
        "label": raw["groundTruth"].astype(int),
    })
    reference.insert(0, "pair_id", reference["drug"].str.replace(r"\W+", "_", regex=True)
                     + "__" + reference["outcome"])
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    reference.to_csv(OUT_FILE, index=False)

    print(f"Saved {len(reference)} pairs to {OUT_FILE}")
    print(reference.groupby("outcome")["label"].agg(pairs="count", positives="sum").to_string())


if __name__ == "__main__":
    main()
