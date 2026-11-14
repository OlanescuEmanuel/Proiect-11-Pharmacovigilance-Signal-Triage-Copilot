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
EUADR_URL = "https://raw.githubusercontent.com/OHDSI/MethodEvaluation/main/data/euadrReferenceSet.rda"
DATA = Path(__file__).resolve().parents[2] / "data"
OUT_FILE = DATA / "reference_set.csv"
EUADR_OUT_FILE = DATA / "euadr_reference_set.csv"

OMOP_OUTCOMES = {
    "OMOP Acute Liver Failure 1": "acute_liver_injury",
    "OMOP Acute myocardial Infarction  1": "acute_myocardial_infarction",
    "OMOP Acute Renal Failure 1": "acute_kidney_injury",
    "HOI Upper GI #3": "upper_gi_bleeding",
}

# EU-ADR reference set (Coloma et al., 2013): 93 pairs, 10 outcomes - 4 shared with OMOP, 6 new.
# Used in Stage 3 as an EXTERNAL test set: do the models work on outcomes they never saw?
EUADR_OUTCOMES = {
    **OMOP_OUTCOMES,
    "Anaphylaxis #1": "anaphylaxis",
    "OMOP Aplastic Anemia 1": "aplastic_anaemia",
    "Leukopenia Including Neutropenia and Agranulocytosis": "leukopenia_neutropenia",
    "Rhabdomyolysis #1": "rhabdomyolysis",
    "Stevens-Johnson Syndrome #1": "stevens_johnson_syndrome",
    "Cardiac Valve Fibrosis #1": "cardiac_valve_fibrosis",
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
    # the 6 EU-ADR outcomes that are not in OMOP (all checked to exist in FAERS). Left out on purpose:
    # PANCYTOPENIA (broader), FEBRILE NEUTROPENIA (mostly chemotherapy), MYOPATHY (broader);
    # "cardiac valve fibrosis" has no MedDRA term of its own in FAERS, so valve disease / regurgitation is used.
    "anaphylaxis": ["ANAPHYLACTIC REACTION", "ANAPHYLACTIC SHOCK", "ANAPHYLACTOID REACTION", "ANAPHYLACTOID SHOCK"],
    "aplastic_anaemia": ["APLASTIC ANAEMIA", "BONE MARROW FAILURE"],
    "leukopenia_neutropenia": ["LEUKOPENIA", "NEUTROPENIA", "AGRANULOCYTOSIS"],
    "rhabdomyolysis": ["RHABDOMYOLYSIS"],
    "stevens_johnson_syndrome": ["STEVENS-JOHNSON SYNDROME", "TOXIC EPIDERMAL NECROLYSIS"],
    "cardiac_valve_fibrosis": ["CARDIAC VALVE DISEASE", "MITRAL VALVE INCOMPETENCE", "AORTIC VALVE INCOMPETENCE",
                               "TRICUSPID VALVE INCOMPETENCE"],
}


def download_reference_set(url=SOURCE_URL):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reference_set.rda"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
        return next(iter(pyreadr.read_r(str(path)).values()))


def to_pairs(raw, outcomes):
    """drug, outcome, label (+ pair_id) from an OHDSI reference set."""
    reference = pd.DataFrame({
        "drug": raw["exposureName"].str.strip().str.lower(),
        "outcome": raw["outcomeName"].astype(str).map(outcomes),
        "label": raw["groundTruth"].astype(int),
    })
    reference.insert(0, "pair_id", reference["drug"].str.replace(r"\W+", "_", regex=True)
                     + "__" + reference["outcome"])
    return reference


def main():
    reference = to_pairs(download_reference_set(SOURCE_URL), OMOP_OUTCOMES)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    reference.to_csv(OUT_FILE, index=False)
    print(f"Saved {len(reference)} pairs to {OUT_FILE}")
    print(reference.groupby("outcome")["label"].agg(pairs="count", positives="sum").to_string())

    # EU-ADR, with a flag for the pairs that are also in OMOP (to be excluded from the external test)
    euadr = to_pairs(download_reference_set(EUADR_URL), EUADR_OUTCOMES)
    euadr["in_omop"] = euadr["pair_id"].isin(reference["pair_id"]).astype(int)
    euadr["new_outcome"] = (~euadr["outcome"].isin(OMOP_OUTCOMES.values())).astype(int)
    euadr.to_csv(EUADR_OUT_FILE, index=False)
    print(f"\nSaved {len(euadr)} EU-ADR pairs to {EUADR_OUT_FILE} "
          f"({euadr['in_omop'].sum()} also in OMOP, {euadr['new_outcome'].sum()} on outcomes not in OMOP)")
    print(euadr.groupby("outcome")[["label", "in_omop"]].agg(["count", "sum"]).to_string())


if __name__ == "__main__":
    main()
