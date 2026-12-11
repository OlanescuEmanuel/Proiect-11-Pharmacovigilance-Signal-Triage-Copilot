# app — the Signal Triage Copilot application

Streamlit MVP / walking skeleton for the **Pharmacovigilance Signal Triage Copilot**
(MIRPR Stage 1 – basic flow; PPI Milestone 2 – walking skeleton).

## Run

```bash
cd app
pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501.

## Flow

1. **Data sources** – what FAERS is, how many reports exist, data quality: drug names as reported vs. active ingredient (e.g. `LIPITOR` → `atorvastatin`) and how duplicates will be shown (mocked).
2. **Signal triage** – the list of drug–event pairs sorted by priority (AI suggestion, or the expert's choice), with the classic indicators (PRR, ROR, IC, Evans rule). Select a row → open its Signal Packet.
3. **Signal Packet** – 1. description and context, 2. AI assessment (score, explanation, factor contributions, sources, 👍/👎 feedback) + the expert's own priority with undo, 3. monthly evolution, 4. statistics with 95% CIs and patient sex, 5. representative cases, 6. recommended next steps, JSON export.
4. **Model comparison** – two tabs. **Stage 3**: the three models (Logistic Regression, Random Forest, MLP) retrained on the full dataset (239 train pairs) and compared with the classic baselines (Evans rule, ROR ranking) on the OMOP test (80 pairs) and on the EU-ADR external test (86 pairs / 54 on new outcomes): metrics with 95% confidence intervals, paired tests between all methods, ROC curves, confusion matrix and the prediction of every test pair. **Stage 2**: the first results, on the small balanced sample (40 test pairs): metrics table, bar chart, ROC curves, confusion matrix and the prediction of every test pair (optionally only the mistakes).

## AI states

The AI call (`real_model.predict`, see `../doc/ppi/MODEL.md`) can be slow or fail, like any model service. The UI shows:

- **waiting** – a status box "Analyzing … (i/n)" while the model runs;
- **result** – score, explanation and factors, with the "AI suggestion · may be wrong" badge;
- **error** – what failed, what still works (all statistics), and a **Retry** button.

To demo them: sidebar → *Demo controls (mock AI)* → raise the simulated response time (waiting) or turn on *Simulate AI failure* (error), then press **Regenerate** / **Re-run AI scoring**.

## Files

| File | Role |
|---|---|
| `app.py` | Streamlit interface (the 4 pages above) |
| `model_comparison.py` | Retrains the final Stage 2 models (same hyperparameters and seed as the notebooks in `stage2/`) and evaluates them on the test split for page 4 |
| `model_comparison_stage3.py` | The same for the final Stage 3 models (`stage3/`), on the OMOP test and on EU-ADR; run as a script it recomputes `data/stage3_results.json` (bootstrap confidence intervals and paired tests, a few minutes), which the app only reads |
| `fetch_faers.py` | Downloads real data from the openFDA FAERS API into `data/signals_faers.json`: the 20 most reported events of 30 drugs + demo pairs, ~600 signals (~3,000 requests, cached) |
| `signal_stats.py` | Standard pharmacovigilance statistics: PRR, ROR (+95% CI), IC, χ², Evans criterion, 12-month trend |
| `real_model.py` | **The AI model used by the app** (PPI Milestone 3): the Stage 4 logistic regression without the volume features (MIRPR Stage 5), trained on OMOP, running locally; score, priority, exact Shapley factor contributions and explanation. Details in `../doc/ppi/MODEL.md` |
| `mock_model.py` | The **hard-coded** AI of Milestone 2, same interface; kept for comparison in `evals/` |

## What is real and what is hard-coded

- **Real:** all report counts, statistics, time series, demographics and example cases (openFDA FAERS, fetched on the date shown in the sidebar).
- **AI (real model, since PPI Milestone 3):** the priority score, the factor contributions and the explanation text come from `real_model.py`. The recommended next steps are rule-based (by priority).
- **Mocked:** only the duplicate-reports table on page 1 (deduplication is not implemented yet).

To refresh the data: `python fetch_faers.py --refresh` (set `OPENFDA_API_KEY`; to monitor other drugs, edit `MONITORED_DRUGS`).

## Known limitations (to address in the next stages)

- Drug matching uses the FDA-normalized `openfda.generic_name`; reports that openFDA could not map are missed (RxNorm normalization planned).
- No deduplication yet – the counts are per report, as returned by openFDA.
- The drug can be suspect *or* concomitant in a report (no filter on `drugcharacterization`).
- Expert priorities and feedback are kept in memory only (lost on page reload) – no database yet.
