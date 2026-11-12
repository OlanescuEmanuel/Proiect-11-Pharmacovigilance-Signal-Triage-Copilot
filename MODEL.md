# MODEL.md — the AI model inside the Signal Triage Copilot

PPI Milestone 3 · *Real AI inside*. The hard-coded mock of Milestone 2 (`software-solution/mock_model.py`) is replaced by a
real model (`software-solution/real_model.py`) with **the same input and output**, so the UI did not change.

## Which model

**Logistic regression with L1 regularization** (scikit-learn, `C = 0.1`, solver `saga`, `random_state = 42`), preceded by
standardization (`StandardScaler`). It is the Stage 2 model of our MIRPR project (`software-solution/stage2/logistic_regression.ipynb`).

| | |
|---|---|
| **Task** | For one drug–adverse event pair, estimate the probability that it is a **real adverse drug reaction** (a real safety signal). |
| **Input** | Report counts of the pair in FDA FAERS: the 2×2 table (a, b, c, d), serious and fatal reports, monthly reports. |
| **Features** | 10 standard pharmacovigilance indicators computed from the input: number of cases, PRR, ROR, lower bound of ROR, Information Component (IC), χ², share of serious / fatal reports, 12-month trend, drug volume. The same code path as for the training data (verified identical on all 399 pairs). |
| **What it learned** | L1 kept **2 of the 10 features**: **IC** (how much more often the pair is reported than expected) and **χ²** (how certain the association is). The others were redundant (PRR, ROR ≈ IC) or uninformative (seriousness ≈ 100 % everywhere, trend). |
| **Output** | `score` (probability 0–1), `label` (High / Medium / Low), `base_score`, `factors` (contribution of each feature), `explanation` (text built from the factors), `recommendations` (rule-based by priority), `model` (version). |
| **Explanation** | `factors` are **exact Shapley values** (the method behind SHAP) of the probability, with the training average as reference: `base_score + Σ contributions = score`. |

### Training data

- **Labels:** the **OMOP reference set** (Ryan et al., 2013): drug–outcome pairs classified by experts as real adverse reactions or not, for 4 outcomes (acute liver injury, acute kidney injury, acute myocardial infarction, upper GI bleeding).
- **Training split:** the 120 training pairs of the Stage 2 sample (60 real, 60 not); hyperparameters chosen on 40 validation pairs.
- **Features:** computed from FAERS via the public openFDA API (data until June 2026).

### Priority bands

The model gives a probability; the app shows a priority. Thresholds chosen on the 40 validation pairs:

| Priority | Probability | On the validation pairs |
|---|---|---|
| **High** | ≥ 0.60 | 7 of 7 pairs were real signals |
| **Medium** | 0.45 – 0.60 | mixed (7 of 15 real) |
| **Low** | < 0.45 | 12 of 18 were not real signals (the low band is less clean) |

## Why this model

1. **Our data is a table of numbers**, not text or images: for tabular data with 120 examples, a small classical model is the right tool. FAERS public data has no case narratives, so a language model would have nothing to read.
2. **Explainable:** with 2 active features, every score can be explained exactly — required by our users (user story US5: *"I want to understand why a signal has a given score"*).
3. **Trained on expert decisions**, not a generic model: it learned from pairs that experts confirmed or rejected.
4. **Deterministic and testable:** the same input always gives the same output, so the test set gives reproducible results.
5. **Local and free:** no API key, no cost, no data sent anywhere (see below).
6. **Measured:** on the 40 Stage 2 test pairs it found **11 of 20 real signals** (classic threshold rule: 7 of 20), ROC-AUC 0.70 vs 0.53. Random forest and MLP were also compared in MIRPR Stage 2; the logistic regression was kept for the app because it is the most explainable, and on 40 test pairs the differences between the three are not conclusive.

## Licences

| Component | Licence |
|---|---|
| Model code and trained model | our team's code (this repository) |
| scikit-learn (library) | BSD 3-Clause |
| OMOP reference set (OHDSI `MethodEvaluation` R package) | Apache License 2.0 |
| FDA FAERS data via openFDA | public data, used under the openFDA terms: <https://open.fda.gov/terms/> and <https://open.fda.gov/license/> |

## Where it runs

- **Locally, inside the Streamlit app process**, on the CPU. No GPU, no server, no internet connection needed at prediction time.
- The model is **trained when the app starts** (about one second, from `data/omop_features.csv` and `data/splits.csv`) and kept in memory; a prediction takes milliseconds.
- The *Demo controls* in the sidebar can still simulate a slow or failing service, to show the waiting and error states of the UI.

## What data leaves the app

- **At prediction time: nothing.** The model runs in the app process; no external API is called.
- The **data collection scripts** (`fetch_faers.py`, `stage2/build_features.py`) send **search queries** to openFDA: drug names, MedDRA terms and the user's own API key. They send **no patient data**.
- **No real patient data is used anywhere:** FAERS is public and de-identified (no names, no case narratives). No free LLM API is used.

## Test set (`evals/`)

`evals/cases.json`: 11 cases (7 signals shown in the app + 4 OMOP test pairs, 2 of them deliberately hard), each with the input
counts and the expected output (accepted priorities, and whether the pair is a real adverse reaction). `evals/run_evals.py` runs the
mock and the model on them; results in `evals/results.md`.

| | Expected priority | Real signal recognized |
|---|---|---|
| Mock (hand-written) | 9 / 11 | 8 / 11 |
| **Real model** | **5 / 11** | **8 / 11** |

**How to read it:** the mock's priorities were written by hand with the same reasoning as the expectations, so they agree by
construction, and for pairs it does not know the mock always answers *Low* (it misses both unknown real signals). The real model
recognizes real signals as well as the mock (8 / 11) **from the data alone**, but it fails on **priority**: it was trained to answer
*"is this a real reaction?"*, not *"does it need attention now?"*.

## Known limitations

1. **Real ≠ urgent.** The model does not know whether a reaction is **already in the product label** or already investigated, so known reactions (atorvastatin → rhabdomyolysis, pioglitazone → bladder cancer) get *High*.
2. **χ² grows with volume.** Very frequently reported pairs get a high score even with weak disproportionality: metformin → nausea (30 000 reports, PRR 1.86) is ranked *High*.
3. **Few reports:** real reactions with almost no reports cannot be detected (frovatriptan → myocardial infarction, 2 reports).
4. **Confounding:** associations caused by the disease, not the drug, are flagged (prochlorperazine → kidney injury).
5. **Small training set** (120 pairs, 4 outcomes); thresholds chosen on 40 pairs.

## Next steps

- Add a feature **"already in the label"** (e.g. from SIDER / drug labels) and train on *priority*, not only on *real or not*.
- Replace raw χ² with **volume-independent** statistics (e.g. the lower bound of IC or EBGM).
- Retrain on all 399 OMOP pairs (MIRPR Stage 3) and compare again with random forest and MLP; the best MIRPR model can replace this one through the same `predict` function.
- Optionally, an LLM could rewrite the explanation text, using only the factors computed by the model.
