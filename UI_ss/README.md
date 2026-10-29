# UI screenshots — Milestone 2 (Walking skeleton)

The app runs end to end with a **mocked AI** (`software-solution/mock_model.py`):
`predict(signal, stats)` already has the real input (drug–event pair + computed indicators)
and output format (score, label, factor contributions, explanation, recommendations),
returns hard-coded answers and can simulate **latency** and **failures**.
Data: real openFDA FAERS counts saved in `data/signals_faers.json`, loaded in memory (no database).

Run: `cd software-solution` → `python -m streamlit run app.py`

## Screenshots

| File | Screen | How to reproduce |
|---|---|---|
| `01_triage_list.png` | Prioritized signal list (AI result) | Page *2. Signal triage* |
| `02_packet_ai_result.png` | Signal Packet — AI score, explanation, factors, feedback | Page *3. Signal Packet*, section 2 |
| `03_ai_waiting.png` | AI waiting state ("Analyzing…") | Sidebar → *Demo controls* → response time 10 s, then **Regenerate** |
| `04_ai_error.png` | AI error state with Retry | Sidebar → *Demo controls* → *Simulate AI failure*, then **Regenerate** |
| `05_expert_override.png` | Expert changes the priority (human has the last word) | Signal Packet → *Your assessment* → choose priority → *Save my priority* |
| `06_data_quality.png` | Data quality: name normalization + (mocked) duplicates | Page *1. Data sources* |

## User stories covered (SPECS.md)

| User story | Where in the UI | State |
|---|---|---|
| US1 Clean data | Data sources → *Data quality* | name normalization shown on real reports; deduplication **mocked** |
| US2 Standard metrics | Triage list columns; Signal Packet section 4 | real (PRR, ROR with 95% CI, IC, χ²) |
| US3 Prioritized list | Signal triage | AI score mocked; list, filters, ordering real |
| US4 Signal Packet | Signal Packet sections 1–6 + JSON export | all 6 sections; AI parts mocked |
| US5 Explainability | Signal Packet section 2 (factor chart) | mocked SHAP-like contributions |

## Check against the 5 rules for AI features

| Rule | How the UI applies it |
|---|---|
| 1. Say what it can and can't do | "AI suggestion · may be wrong" badge next to every AI output; sidebar *What the AI can and can't do* |
| 2. Show that it's working | `Analyzing … (3/7)` status box while the model runs; then "complete" / "failed" |
| 3. Let the user fix it | *Regenerate*; expert sets the final priority with a reason; *Undo my change*; list shows *Set by: Expert ✎* |
| 4. Explain why | Explanation text with the real figures, factor contribution chart, *Sources* line |
| 5. Ask for feedback | 👍 / 👎 under each explanation, optional "What was wrong?" comment |

## Check against Nielsen's 10 usability heuristics

| # | Heuristic | Result | Notes / fix applied |
|---|---|---|---|
| 1 | Visibility of system status | ✅ | AI status box with progress, "generated at" time, current page in the sidebar |
| 2 | Match between system and the real world | ✅ | PV terminology the expert already uses (PRR, ROR, MedDRA, Evans rule) |
| 3 | User control and freedom | ✅ | Back to list, Regenerate, Undo for priority changes, filters |
| 4 | Consistency and standards | ✅ | Same priority colors and AI badge on every page |
| 5 | Error prevention | ⚠️ | Priority change needs an explicit *Save*; no confirmation dialog, but every change can be undone |
| 6 | Recognition rather than recall | ✅ | Signals chosen by name; AI suggestion shown next to the expert's priority |
| 7 | Flexibility and efficiency of use | ⚠️ | Filters and row selection; no bulk actions or shortcuts yet |
| 8 | Aesthetic and minimalist design | ⚠️ | Signal Packet is long (6 required sections) — numbered sections to make it scannable |
| 9 | Help users recognize, diagnose and recover from errors | ✅ | Error says what failed, what still works (statistics) and how to recover (Retry) |
| 10 | Help and documentation | ✅ | *How to read the indicators*, tooltips on controls, *What the AI can and can't do* |

Fixed after the check: AI disclaimer moved next to each result (rule 1), waiting/error states added (rule 2, H1, H9),
expert override + undo (rule 3, H3), feedback (rule 5), normalization examples listed first (US1).

Known limitations: priorities and feedback are kept in memory and are lost when the page is reloaded (no database yet);
opening a packet takes two steps (select row, then button).
