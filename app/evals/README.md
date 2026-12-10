# evals — test set for the AI priority model

| File | Content |
|---|---|
| `cases.json` | The test cases: input (FAERS report counts of one drug–event pair) + expected output (accepted priorities, real adverse reaction or not) + why. |
| `run_evals.py` | Runs every case through the **mock** (`mock_model.py`) and the **real model** (`real_model.py`), with the same calls as the app. |
| `results.md` / `results.json` | The results of the last run. |

Run from the app folder:

```
cd app
python evals/run_evals.py
```

## The cases

- **7 signals shown in the app** (semaglutide, montelukast, levofloxacin, atorvastatin ×2, pioglitazone, metformin).
- **4 pairs from the OMOP test split**, with expert labels: 2 easy (caspofungin, disulfiram) and 2 deliberately **hard**
  (frovatriptan: real but only 2 reports; prochlorperazine: not real, but explained by the disease).

Each case passes two checks:
- **priority** — the predicted priority is one of the expected ones;
- **real signal** — the prediction calls the pair a signal (High or Medium) exactly when it is a real adverse reaction.

## Status: draft

The expected priorities were written by the team from public information (drug labels, FDA warnings, the OMOP labels).
They should be **reviewed with the challenge owner**, who can judge what "needs attention now" means in practice.
To add a case, copy one entry in `cases.json`, change the input counts and the expected output, and run the script again.
