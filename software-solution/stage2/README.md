# Stage 2 — intelligent algorithm + small data

Goal: learn to recognize **real drug–adverse event signals** from the statistics of FAERS reports,
and compare with the classic, non-AI rule (Evans: ≥ 3 cases, PRR ≥ 2, χ² ≥ 4).

## Data pipeline (already run — the outputs are in `../../data/`)

| Step | Script | Output | What it does |
|---|---|---|---|
| 1 | `reference_set.py` | `reference_set.csv` | Downloads the **OMOP reference set**: 399 drug–outcome pairs labeled by experts (1 = real reaction, 0 = not). Defines the MedDRA terms of each outcome (`OUTCOME_TERMS`). |
| 2 | `build_features.py` | `omop_features.csv` | Asks openFDA, for each pair, the 2×2 table, serious / fatal reports and monthly reports; computes the **features**. Needs `OPENFDA_API_KEY`; raw counts are cached in `omop_counts.json`. |
| 3 | `make_splits.py` | `splits.csv` | Balanced sample of **200 pairs** (100 real + 100 not) → **120 train / 40 val / 40 test**, stratified by label and outcome, seed 42. |
| 4 | `evaluate.py` | — | Common loading + metrics + classic baselines (`python evaluate.py`). |

To rebuild everything: `python reference_set.py`, then `$env:OPENFDA_API_KEY = "<key>"; python build_features.py`, then `python make_splits.py`.

## Features (`evaluate.FEATURES`)

| Feature | Meaning |
|---|---|
| `log_a` | log(1 + reports with both the drug and the event) |
| `log_prr`, `log_ror`, `log_ror_lo` | log of PRR, ROR and the lower 95% bound of ROR |
| `ic` | Information Component (Bayesian, WHO) |
| `log_chi2` | log(1 + χ² with Yates correction) |
| `serious_pct`, `death_pct` | % of the pair's reports that are serious / fatal |
| `trend_12m` | change of the reports in the last 12 months vs the 12 before |
| `log_n_drug` | log(1 + reports with the drug) — how widely the drug is used |

All 2×2 cells get +0.5 (Haldane correction) because some pairs have 0 common reports.
The outcome (liver, kidney…) is **not** a feature on purpose: the share of real pairs differs a lot
between outcomes and a model would learn that shortcut instead of the statistics.

## How to train your model (one notebook per algorithm, in this folder)

```python
from evaluate import load_stage2, evaluate, baselines, compare

X_train, y_train, X_val, y_val, X_test, y_test = load_stage2()

# 1. train on train, 2. choose the hyperparameters on val, 3. only at the end evaluate on test
model.fit(X_train, y_train)
scores = model.predict_proba(X_test)[:, 1]
compare({"My model": evaluate(y_test, scores), **baselines("test")})
```

`load_split("stage2")` gives all the columns (drug, outcome, a, prr…) — useful to show examples
of pairs predicted correctly / wrongly.

## Metrics (`evaluate`)

precision, recall, F1 (decision: score ≥ 0.5), ROC-AUC, PR-AUC, Precision@10 (real signals among
the 10 highest scores), and the confusion matrix (tp, fp, fn, tn).

## Classic baselines on the Stage 2 test set (to beat)

| | precision | recall | F1 | ROC-AUC | PR-AUC | Precision@10 |
|---|---|---|---|---|---|---|
| Evans rule | 0.538 | 0.35 | 0.424 | 0.525 | 0.513 | 0.54 |
| ROR ranking | 0.533 | 0.40 | 0.457 | 0.652 | 0.731 | 0.8 |

The test set has only 40 pairs: one pair more or less changes recall by 0.05, so differences
between models must be read with care (Stage 3 uses all 399 pairs).

## Limitations

- The MedDRA terms of each outcome were chosen by us (an approximation of the OMOP definitions).
- FAERS reports are not deduplicated; the drug can be suspect or concomitant.
- `amylases` and `endopeptidases` were searched as `pancrelipase`.
- 11 of the 37 test drugs also appear in train (with another outcome).
