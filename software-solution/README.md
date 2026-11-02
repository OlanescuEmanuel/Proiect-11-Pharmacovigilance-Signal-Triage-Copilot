# software-solution

Streamlit MVP / walking skeleton for the **Pharmacovigilance Signal Triage Copilot**
(MIRPR Stage 1 – basic flow; PPI Milestone 2 – walking skeleton).

## Run

```bash
cd software-solution
pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501.

## Flow

1. **Data sources** – what FAERS is, how many reports exist, data quality: drug names as reported vs. active ingredient (e.g. `LIPITOR` → `atorvastatin`) and how duplicates will be shown (mocked).
2. **Signal triage** – the list of drug–event pairs sorted by priority (AI suggestion, or the expert's choice), with the classic indicators (PRR, ROR, IC, Evans rule). Select a row → open its Signal Packet.
3. **Signal Packet** – 1. description and context, 2. AI assessment (score, explanation, factor contributions, sources, 👍/👎 feedback) + the expert's own priority with undo, 3. monthly evolution, 4. statistics with 95% CIs and patient sex, 5. representative cases, 6. recommended next steps, JSON export.
4. **Model comparison** – the three Stage 2 models (Logistic Regression, Random Forest, MLP) retrained with their final hyperparameters and compared with the classic baselines (Evans rule, ROR ranking) on the 40 test pairs: metrics table, bar chart, ROC curves, confusion matrix and the prediction of every test pair (optionally only the mistakes).

## AI states

The AI call (`mock_model.predict`) can take time and can fail, like a real model service. The UI shows:

- **waiting** – a status box "Analyzing … (i/n)" while the model runs;
- **result** – score, explanation and factors, with the "AI suggestion · may be wrong" badge;
- **error** – what failed, what still works (all statistics), and a **Retry** button.

To demo them: sidebar → *Demo controls (mock AI)* → raise the simulated response time (waiting) or turn on *Simulate AI failure* (error), then press **Regenerate** / **Re-run AI scoring**.

## Files

| File | Role |
|---|---|
| `app.py` | Streamlit interface (the 4 pages above) |
| `model_comparison.py` | Retrains the final Stage 2 models (same hyperparameters and seed as the notebooks in `stage2/`) and evaluates them on the test split for page 4 |
| `fetch_faers.py` | Downloads real data from the openFDA FAERS API into `../data/signals_faers.json` (~50 requests) |
| `signal_stats.py` | Standard pharmacovigilance statistics: PRR, ROR (+95% CI), IC, χ², Evans criterion, 12-month trend |
| `mock_model.py` | **Hard-coded** AI prediction (score, factors, explanation), with simulated latency and failures (`AIServiceError`). Same interface as the future real model – it will be replaced in Stage 5 |

## What is real and what is hard-coded (Stage 1)

- **Real:** all report counts, statistics, time series, demographics and example cases (openFDA FAERS, fetched on the date shown in the sidebar).
- **Hard-coded:** the AI priority score, the factor contributions and the explanation text, as required for Stage 1. From Stage 2 on, `mock_model.predict()` will be backed by a trained model.

To refresh the data: `python fetch_faers.py` (to monitor other pairs, edit `CANDIDATE_SIGNALS`).

## Known limitations (to address in the next stages)

- Drug matching uses the FDA-normalized `openfda.generic_name`; reports that openFDA could not map are missed (RxNorm normalization planned).
- No deduplication yet – the counts are per report, as returned by openFDA.
- The drug can be suspect *or* concomitant in a report (no filter on `drugcharacterization`).
- Expert priorities and feedback are kept in memory only (lost on page reload) – no database yet.
