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

# Synonyms for OMOP outcomes and common MedDRA terms (keys normalized: lowercase, spaces)
EVENT_SYNONYMS = {
    "acute liver injury": [
        "hepatic failure", "liver failure", "liver injury", "hepatic injury",
        "hepatotoxicity", "hepatotoxic", "hepatitis", "hepatic necrosis",
        "jaundice", "cholestasis", "cholestatic", "fulminant hepatitis",
        "hepatocellular", "transaminases", "elevated liver enzymes",
        "liver damage", "hepatic dysfunction",
    ],
    "acute myocardial infarction": [
        "myocardial infarction", "heart attack", "coronary thrombosis",
        "acute coronary syndrome", "coronary artery occlusion",
        "myocardial ischemia", "myocardial ischaemia", "coronary vasospasm",
    ],
    "acute kidney injury": [
        "acute kidney injury", "acute renal failure", "renal failure",
        "kidney failure", "nephrotoxicity", "nephrotoxic",
        "interstitial nephritis", "acute tubular necrosis",
        "oliguria", "anuria",
    ],
    "upper gi bleeding": [
        "gastrointestinal bleeding", "gastrointestinal hemorrhage",
        "gastrointestinal haemorrhage", "gi bleeding", "gi hemorrhage",
        "gastric ulcer", "peptic ulcer", "duodenal ulcer", "gastric hemorrhage",
        "hematemesis", "haematemesis", "melena", "melaena",
    ],
    "gastrointestinal haemorrhage": [
        "gastrointestinal haemorrhage", "gastrointestinal hemorrhage",
        "gastrointestinal bleeding", "gi bleeding", "gi hemorrhage",
    ],
    "gastrointestinal hemorrhage": [
        "gastrointestinal hemorrhage", "gastrointestinal haemorrhage",
        "gastrointestinal bleeding", "gi bleeding", "gi hemorrhage",
    ],
    "cardiac failure congestive": [
        "cardiac failure congestive", "congestive cardiac failure",
        "congestive heart failure", "heart failure",
    ],
    "oedema peripheral": [
        "oedema peripheral", "peripheral oedema", "peripheral edema",
    ],
    "edema peripheral": [
        "edema peripheral", "peripheral edema", "peripheral oedema",
    ],
    "abdominal pain upper": [
        "abdominal pain upper", "upper abdominal pain", "epigastric pain",
    ],
    "colitis ulcerative": [
        "colitis ulcerative", "ulcerative colitis", "inflammatory bowel disease",
    ],
    # Terms of the app's signals that the labels write with a broader or different word (Stage 5 fix)
    "crohn's disease": [
        "crohn's disease", "crohn disease", "inflammatory bowel disease",
    ],
    "unintended pregnancy": [
        "unintended pregnancy", "unplanned pregnancy", "contraindicated in pregnancy",
        "pregnancy prevention",
    ],
    "anger": [
        "anger", "aggression", "hostility",
    ],
    "type 2 diabetes mellitus": [
        "type 2 diabetes mellitus", "diabetes mellitus", "hyperglycemia", "hyperglycaemia",
    ],
    "fungal infection": [
        "fungal infection", "mycotic infection", "candidiasis", "yeast infection",
    ],
    "pyrexia": [
        "pyrexia", "fever",
    ],
    "cerebrovascular accident": [
        "cerebrovascular accident", "stroke", "ischemic stroke", "hemorrhagic stroke",
    ],
    "drug hypersensitivity": [
        "drug hypersensitivity", "hypersensitivity reaction", "hypersensitivity",
    ],
    "weight decreased": [
        "weight decreased", "weight decrease", "weight loss", "decreased weight",
    ],
    "weight increased": [
        "weight increased", "weight increase", "weight gain", "increased weight",
    ],
    "blood glucose increased": [
        "blood glucose increased", "increased blood glucose", "hyperglycemia", "hyperglycaemia",
    ],
    "blood glucose decreased": [
        "blood glucose decreased", "decreased blood glucose", "hypoglycemia", "hypoglycaemia",
    ],
    "blood pressure increased": [
        "blood pressure increased", "increased blood pressure", "hypertension",
    ],
    "blood triglycerides increased": [
        "blood triglycerides increased", "increased triglycerides", "hypertriglyceridemia",
    ],
    "haemoglobin decreased": [
        "haemoglobin decreased", "hemoglobin decreased", "decreased hemoglobin", "anemia", "anaemia",
    ],
    "hemoglobin decreased": [
        "hemoglobin decreased", "haemoglobin decreased", "decreased hemoglobin", "anemia", "anaemia",
    ],
    "international normalised ratio increased": [
        "international normalised ratio increased", "international normalized ratio increased",
        "increased inr", "inr increased", "prolonged inr",
    ],
    "libido decreased": [
        "libido decreased", "decreased libido", "loss of libido",
    ],
    "loss of libido": [
        "loss of libido", "decreased libido", "libido decreased",
    ],
    "lip dry": [
        "lip dry", "dry lip", "dry lips", "cheilitis",
    ],
    "mood altered": [
        "mood altered", "altered mood", "mood changes", "mood swings",
    ],
    "abortion induced": [
        "abortion induced", "induced abortion", "spontaneous abortion", "miscarriage",
    ],
    "suicidal ideation": [
        "suicidal ideation", "suicidal thoughts", "suicidality",
    ],
    "suicide attempt": [
        "suicide attempt", "suicidal behavior", "suicidal behaviour",
        "suicidal thoughts and behavior", "suicidal thoughts and behaviour",
    ],
    "completed suicide": [
        "completed suicide", "suicide",
    ],
    "pruritus": [
        "pruritus", "itching",
    ],
    "somnolence": [
        "somnolence", "drowsiness",
    ],
    "alopecia": [
        "alopecia", "hair loss",
    ],
    "arthralgia": [
        "arthralgia", "joint pain",
    ],
    "myalgia": [
        "myalgia", "muscle pain",
    ],
    "epistaxis": [
        "epistaxis", "nosebleed",
    ],
    "confusional state": [
        "confusional state", "confusion",
    ],
    "impaired gastric emptying": [
        "impaired gastric emptying", "delayed gastric emptying", "gastroparesis",
    ],
    "euglycaemic diabetic ketoacidosis": [
        "euglycaemic diabetic ketoacidosis", "euglycemic diabetic ketoacidosis",
        "diabetic ketoacidosis", "ketoacidosis",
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
    ("dyspnoea", "dyspnea"),
    ("hypoglycaemia", "hypoglycemia"),
    ("euglycaemic", "euglycemic"),
    ("haemoglobin", "hemoglobin"),
    ("hospitalisation", "hospitalization"),
    ("normalised", "normalized"),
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


def _section_text_len(doc):
    total = 0
    for sec in SECTIONS:
        val = doc.get(sec)
        if isinstance(val, list):
            total += sum(len(x) for x in val if isinstance(x, str))
        elif isinstance(val, str):
            total += len(val)
    return total


def _select_best_label(results, names):
    """Prefer single-ingredient labels (avoid combination products), then longest text."""
    names_set = {n.strip().lower() for n in names if n and n.strip()}

    def score(doc):
        text_len = _section_text_len(doc)
        has_text = 1 if text_len > 0 else 0
        openfda = doc.get("openfda") or {}
        substances = [
            s.strip().lower()
            for s in openfda.get("substance_name", [])
            if isinstance(s, str) and s.strip()
        ]
        generics = [
            g.strip().lower()
            for g in openfda.get("generic_name", [])
            if isinstance(g, str) and g.strip()
        ]
        single_sub = len(substances) == 1
        exact_generic = any(g in names_set for g in generics)
        is_single = 1 if (single_sub or exact_generic) else 0
        return (has_text, is_single, text_len)

    return max(results, key=score)


def _fetch_label_sections(drug):
    """Fetch and cache the relevant FDA label sections for a drug."""
    if not isinstance(drug, str) or not drug.strip():
        return {}

    key = drug.strip().lower()
    cache = _load_cache()
    if key in cache:
        return cache[key]

    names = [key] + DRUG_ALIASES.get(key, [])
    parts = [
        f'openfda.generic_name:"{n.replace(chr(34), "")}" OR openfda.substance_name:"{n.replace(chr(34), "")}"'
        for n in names
        if n.replace('"', "").strip()
    ]
    if not parts:
        return {}

    search = "(" + " OR ".join(parts) + ")"
    api_key = (os.environ.get("OPENFDA_API_KEY") or "").strip()
    params = {"search": search, "limit": 20}
    if api_key:
        params["api_key"] = api_key

    sections_text = {}
    should_cache = False
    for attempt in range(5):
        try:
            resp = requests.get(LABEL_API, params=params, timeout=30)
            if resp.status_code == 404:
                should_cache = True
                break
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(3 * (attempt + 1))
                continue
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if results:
                doc = _select_best_label(results, names)
                for sec in SECTIONS:
                    val = doc.get(sec)
                    if isinstance(val, list):
                        sections_text[sec] = " ".join(x for x in val if isinstance(x, str))
                    elif isinstance(val, str):
                        sections_text[sec] = val
            should_cache = True
            time.sleep(0.26 if api_key else 1.5)
            break
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))

    if should_cache:
        cache[key] = sections_text
        _save_cache()
    return sections_text


def _expand_terms(event):
    """Return a list of search terms (synonyms + spelling variants) for an event."""
    if not isinstance(event, str):
        return []
    ev = re.sub(r"\s+", " ", event.strip().lower().replace("_", " "))
    if not ev:
        return []

    if ev in EVENT_SYNONYMS:
        base_terms = list(EVENT_SYNONYMS[ev])
    else:
        base_terms = [ev]

    expanded = set(base_terms)
    for term in list(expanded):
        for uk, us in SPELLING_VARIANTS:
            if uk in term:
                expanded.add(term.replace(uk, us))
            if us in term:
                expanded.add(term.replace(us, uk))
    return sorted(expanded, key=len, reverse=True)


def _term_pattern(term):
    """Build a regex matching the term with plural, tense, and hyphen flexibility."""
    words = [w for w in re.split(r"[\s-]+", term.strip()) if w]
    if not words:
        return None
    regex_words = []
    for i, w in enumerate(words):
        esc = re.escape(w)
        if i == len(words) - 1:
            # Allow plural/singular/tense on the last word
            if w.endswith("is") and len(w) > 4:
                esc = re.escape(w[:-2]) + r"(?:is|es)"
            elif w.endswith("y") and len(w) > 3:
                esc = re.escape(w[:-1]) + r"(?:y|ies)"
            elif w.endswith("ed") and len(w) > 4 and not w.endswith("eed"):
                esc = re.escape(w[:-2]) + r"(?:ed|e|es|s)?"
            elif w.endswith("e") and len(w) > 3:
                esc = esc + r"(?:s|d)?"
            elif w.endswith("ss"):
                esc = esc + r"(?:es)?"
            elif w.endswith("s") and len(w) > 3:
                esc = re.escape(w[:-1]) + r"s?"
            else:
                esc = esc + r"(?:s|es)?"
        regex_words.append(esc)
    return re.compile(r"\b" + r"[\s-]+".join(regex_words) + r"\b", re.IGNORECASE)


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
        dict: {"on_label": bool | None, "section": str | None, "snippet": str | None}
    """
    if not isinstance(drug, str) or not isinstance(event, str):
        return {"on_label": False, "section": None, "snippet": None}
    if not drug.strip() or not event.strip():
        return {"on_label": False, "section": None, "snippet": None}

    terms = _expand_terms(event)
    patterns = [p for t in terms if (p := _term_pattern(t)) is not None]
    if not patterns:
        return {"on_label": False, "section": None, "snippet": None}

    sections = _fetch_label_sections(drug)
    if not sections:
        return {"on_label": None, "section": None, "snippet": None}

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