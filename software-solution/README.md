# software-solution

Streamlit MVP for the **Pharmacovigilance Signal Triage Copilot** (Stage 1 – basic flow).

## Run

```bash
cd software-solution
pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501.

## Flow

1. **Data sources** – what FAERS is, how many reports exist, why drug names need normalization (raw names like `LIPITOR` vs. ingredient `atorvastatin`).
2. **Signal triage** – the list of drug–event pairs sorted by the AI priority score, with the classic indicators (PRR, ROR, IC, Evans rule) next to it. Select a row → open its Signal Packet.
3. **Signal Packet** – AI score and explanation (factor contributions), monthly evolution of the reports, statistics with 95% CIs, patient sex, representative cases, recommended next steps, JSON export.

## Files

| File | Role |
|---|---|
| `app.py` | Streamlit interface (the 3 pages above) |
| `fetch_faers.py` | Downloads real data from the openFDA FAERS API into `../data/signals_faers.json` (~50 requests) |
| `signal_stats.py` | Standard pharmacovigilance statistics: PRR, ROR (+95% CI), IC, χ², Evans criterion, 12-month trend |
| `mock_model.py` | **Hard-coded** AI prediction (score, factors, explanation). Same interface as the future real model – it will be replaced in Stage 5 |

## What is real and what is hard-coded (Stage 1)

- **Real:** all report counts, statistics, time series, demographics and example cases (openFDA FAERS, fetched on the date shown in the sidebar).
- **Hard-coded:** the AI priority score, the factor contributions and the explanation text, as required for Stage 1. From Stage 2 on, `mock_model.predict()` will be backed by a trained model.

To refresh the data: `python fetch_faers.py` (to monitor other pairs, edit `CANDIDATE_SIGNALS`).

## Known limitations (to address in the next stages)

- Drug matching uses the FDA-normalized `openfda.generic_name`; reports that openFDA could not map are missed (RxNorm normalization planned).
- No deduplication yet – the counts are per report, as returned by openFDA.
- The drug can be suspect *or* concomitant in a report (no filter on `drugcharacterization`).
