"""
Stage 5 - Novelty module: checks whether a drug-event pair is already listed
in the FDA drug label (openFDA drug/label.json).

Usage:
    from novelty import novelty
    res = novelty("levofloxacin", "tendon rupture")
    # -> {"on_label": True, "section": "boxed_warning", "snippet": "..."}
"""

import json
import os
import re
import time
from pathlib import Path

import requests

LABEL_API = "https://api.fda.gov/drug/label.json"
API_KEY = os.environ.get("OPENFDA_API_KEY")
DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_FILE = DATA_DIR / "label_cache.json"

SECTIONS = ["boxed_warning", "warnings_and_cautions", "warnings", "adverse_reactions"]

DRUG_ALIASES = {
    "chlorazepate": ["clorazepate"],
    "mefenamate": ["mefenamic acid"],
    "estrogens, conjugated (usp)": ["conjugated estrogens", "estrogens, conjugated"],
    "tetrahydrocannabinol": ["dronabinol"],
    "lithium citrate": ["lithium"],
    "factor viia": ["coagulation factor viia", "eptacog alfa"],
    "amylases": ["pancrelipase"],
    "endopeptidases": ["pancrelipase"],
    "thyroxine": ["levothyroxine"],
}

# Synonyms for OMOP outcomes and common MedDRA terms
EVENT_SYNONYMS = {
    "acute_liver_injury": [
        "hepatic failure", "liver failure", "liver injury", "hepatic injury",
        "hepatotoxicity", "hepatotoxic", "hepatitis", "hepatic necrosis",
        "jaundice", "cholestasis", "cholestatic", "fulminant hepatitis",
        "hepatocellular", "transaminases", "elevated liver enzymes",
        "liver damage", "hepatic dysfunction",
    ],
    "acute_myocardial_infarction": [
        "myocardial infarction", "heart attack", "coronary thrombosis",
        "acute coronary syndrome", "coronary artery occlusion",
        "myocardial ischemia", "myocardial ischaemia", "coronary vasospasm",
    ],
    "acute_kidney_injury": [
        "acute kidney injury", "acute renal failure", "renal failure",
        "kidney failure", "renal impairment", "renal insufficiency",
        "nephrotoxicity", "nephrotoxic", "interstitial nephritis",
        "acute tubular necrosis", "oliguria", "anuria",
    ],
    "upper_gi_bleeding": [
        "gastrointestinal bleeding", "gastrointestinal hemorrhage",
        "gastrointestinal haemorrhage", "gi bleeding", "gi hemorrhage",
        "gastric ulcer", "peptic ulcer", "duodenal ulcer", "gastric hemorrhage",
        "hematemesis", "haematemesis", "melena", "melaena", "ulceration",
    ],
}

# Spelling variants (British <-> American)
SPELLING_VARIANTS = [
    ("haemorrhage", "hemorrhage"),
    ("haematemesis", "hematemesis"),
    ("oedema", "edema"),
    ("anaemia", "anemia"),
    ("ischaemia", "ischemia"),
    ("diarrhoea", "diarrhea"),
    ("oesophageal", "esophageal"),
    ("leukopaenia", "leukopenia"),
]

_CACHE = None


def _load_cache():
    global _CACHE
    if _CACHE is None:
        if CACHE_FILE.exists():
            _CACHE = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        else:
            _CACHE = {}
    return _CACHE


def _save_cache():
    if _CACHE is not None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(_CACHE), encoding="utf-8")


def _fetch_label_sections(drug):
    """Fetch and cache the relevant FDA label sections for a drug."""
    key = drug.strip().lower()
    cache = _load_cache()
    if key in cache:
        return cache[key]

    names = [key] + DRUG_ALIASES.get(key, [])
    parts = [
        f'openfda.generic_name:"{n}" OR openfda.substance_name:"{n}"'
        for n in names
    ]
    search = "(" + " OR ".join(parts) + ")"
    params = {"search": search, "limit": 5}
    if API_KEY:
        params["api_key"] = API_KEY

    sections_text = {}
    for attempt in range(5):
        try:
            resp = requests.get(LABEL_API, params=params, timeout=30)
            if resp.status_code == 404:
                break
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(3 * (attempt + 1))
                continue
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if results:
                doc = max(results, key=lambda r: sum(len(" ".join(r.get(s, []))) for s in SECTIONS))
                for sec in SECTIONS:
                    val = doc.get(sec)
                    if isinstance(val, list):
                        sections_text[sec] = " ".join(val)
                    elif isinstance(val, str):
                        sections_text[sec] = val
            time.sleep(0.26 if API_KEY else 0.5)
            break
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))

    cache[key] = sections_text
    _save_cache()
    return sections_text


def _expand_terms(event):
    """Return a list of search terms (synonyms + spelling variants) for an event."""
    ev = event.strip().lower()
    if ev in EVENT_SYNONYMS:
        base_terms = list(EVENT_SYNONYMS[ev])
    else:
        base_terms = [ev.replace("_", " ")]

    expanded = set(base_terms)
    for term in list(expanded):
        for uk, us in SPELLING_VARIANTS:
            if uk in term:
                expanded.add(term.replace(uk, us))
            if us in term:
                expanded.add(term.replace(us, uk))
    return sorted(expanded, key=len, reverse=True)


def _term_pattern(term):
    """Build a regex matching the term with basic singular/plural flexibility."""
    words = term.split()
    regex_words = []
    for i, w in enumerate(words):
        esc = re.escape(w)
        if i == len(words) - 1:
            # Allow plural/singular on the last word (e.g., ulcer / ulcers, injury / injuries)
            if w.endswith("y") and len(w) > 3:
                esc = re.escape(w[:-1]) + r"(?:y|ies)"
            elif w.endswith("s") and len(w) > 3:
                esc = re.escape(w[:-1]) + r"s?"
            else:
                esc = esc + r"(?:s|es)?"
        regex_words.append(esc)
    return re.compile(r"\b" + r"\s+".join(regex_words) + r"\b", re.IGNORECASE)


def _extract_snippet(text, start, end, window=90):
    s = max(0, start - window)
    e = min(len(text), end + window)
    snippet = re.sub(r"\s+", " ", text[s:e]).strip()
    if s > 0:
        snippet = "..." + snippet
    if e < len(text):
        snippet = snippet + "..."
    return snippet


def novelty(drug, event):
    """
    Check if `event` is mentioned in the FDA label of `drug`.

    Returns:
        dict: {"on_label": bool, "section": str | None, "snippet": str | None}
    """
    sections = _fetch_label_sections(drug)
    if not sections:
        return {"on_label": False, "section": None, "snippet": None}

    terms = _expand_terms(event)
    patterns = [_term_pattern(t) for t in terms]

    for sec in SECTIONS:
        text = sections.get(sec, "")
        if not text:
            continue
        for pat in patterns:
            m = pat.search(text)
            if m:
                return {
                    "on_label": True,
                    "section": sec,
                    "snippet": _extract_snippet(text, m.start(), m.end()),
                }

    return {"on_label": False, "section": None, "snippet": None}


if __name__ == "__main__":
    # Quick sanity check
    for d, e in [
        ("levofloxacin", "tendon rupture"),
        ("atorvastatin", "headache"),
        ("acetaminophen", "acute_liver_injury"),
    ]:
        print(d, "->", e, ":", novelty(d, e))