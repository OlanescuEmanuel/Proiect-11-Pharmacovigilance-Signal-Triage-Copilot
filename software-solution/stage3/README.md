# Stage 3 — the algorithms on the full dataset

Same problem and features as Stage 2 (`../stage2/README.md`), but on **all 399 OMOP pairs**, with
**95% confidence intervals** and an **external test** on a second reference set (EU-ADR).

## Data

| Set | Pairs (real) | Used for | Loader (`../stage2/evaluate.py`) |
|---|---|---|---|
| OMOP train | 239 (99) | training | `load_stage3()` |
| OMOP validation | 80 (33) | choosing hyperparameters / threshold | `load_stage3()` |
| OMOP test | 80 (33) | the final result, once | `load_stage3()` |
| **EU-ADR external test** | 86 (36), of which 54 (24) on 6 outcomes not in OMOP | checking that the model generalizes; never used for training or tuning | `load_euadr()`, `load_euadr(new_outcomes_only=True)` |

- Split: `split_stage3` in `data/splits.csv` (`make_splits.py`, 60/20/20 stratified by label × outcome, seed 42).
- EU-ADR (Coloma et al., 2013): `reference_set.py` → `data/euadr_reference_set.csv`;
  `python build_features.py euadr` → `data/euadr_features.csv`. The 7 pairs also in OMOP are left out of the test.
  FAERS data until 2026-09 (OMOP features: until 2026-06).

## How to evaluate your model (notebook in this folder)

```python
import sys; sys.path.insert(0, "../stage2")
from evaluate import (load_stage3, load_split, load_euadr, load_euadr_pairs, evaluate_ci,
                      baselines_ci, baselines_euadr_ci, compare_ci, compare_two)

X_train, y_train, X_val, y_val, X_test, y_test = load_stage3()
# ... choose hyperparameters on val, then:
scores = model.predict_proba(X_test)[:, 1]
compare_ci({"My model": evaluate_ci(y_test, scores), **baselines_ci("test", "stage3")})

test_pairs = load_split("stage3").query("split_stage3 == 'test'")
compare_two(y_test, scores, test_pairs["log_ror"])        # is the difference vs ROR real?

X_ext, y_ext = load_euadr()                               # external test, same trained model
compare_ci({"My model": evaluate_ci(y_ext, model.predict_proba(X_ext)[:, 1]), **baselines_euadr_ci()})
```

`compare_ci` shows `value [low-high]` (bootstrap, 1000 resamples). `compare_two` returns the difference
between two models on the same resampled pairs; if its interval contains 0, the difference is not clear.

## Classic baselines (to beat)

| ROC-AUC [95% CI] | OMOP test (80) | EU-ADR (86) | EU-ADR, new outcomes (54) |
|---|---|---|---|
| Evans rule | 0.748 [0.65–0.84] | 0.789 [0.70–0.87] | 0.771 [0.64–0.89] |
| ROR ranking | 0.772 [0.66–0.88] | 0.844 [0.76–0.92] | 0.844 [0.73–0.93] |

## Final results (`comparison.ipynb`)

| ROC-AUC [95% CI] | OMOP test (80) | EU-ADR (86) | EU-ADR, new outcomes (54) |
|---|---|---|---|
| Logistic Regression (L1, C=0.1) | 0.811 [0.71–0.91] | 0.843 [0.75–0.92] | 0.850 [0.73–0.94] |
| Random Forest (200 trees, depth 3) | 0.820 [0.72–0.91] | 0.858 [0.77–0.93] | 0.851 [0.74–0.94] |
| MLP ((32,), alpha=0.01) | 0.801 [0.70–0.89] | 0.812 [0.71–0.90] | 0.821 [0.70–0.93] |

Paired bootstrap (`compare_two`): no clear difference between the three models on any test set; only
Random Forest is clearly above the ROR ranking on the OMOP test (+0.048 [0.003, 0.101]); on EU-ADR the models
are at the level of the ROR ranking.

## Notebooks

| Notebook | Author |
|---|---|
| `logistic_regression.ipynb` | Emanuel Olănescu |
| `random_forest.ipynb` (+ EDA) | Yanira Herman |
| `mlp.ipynb` | Otniel-Viorel Iacob |
| `comparison.ipynb` — the final comparison of the three models (OMOP test, EU-ADR, paired tests) and the comparison with the literature | Otniel-Viorel Iacob |
