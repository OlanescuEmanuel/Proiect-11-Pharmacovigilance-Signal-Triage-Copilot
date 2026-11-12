# What we take from the Nagarro meeting — realistic MVP plan

The meeting covered much more than we can build in one semester. This file keeps **what we will do for the MVP** (in order of
priority), and parks the rest as **future development** so we do not forget it. Based on the meeting of 6 November 2026 and on what
our app already does.

Legend: ✅ already in the app · 🔧 to build · 📝 only document

## MUST — the MVP (by the final demo)

| # | What | Why (Nagarro) | Status / how |
|---|---|---|---|
| 1 | **Weighted priority score** = weights × components (each 0–1): **evidence** (our ML model), **seriousness** (% serious / fatal), **trend** (% change vs an earlier period), **novelty** (event not on the label) | "prioritization, adjustable by the expert"; new signals first | 🔧 we already have evidence (`real_model.py`), seriousness and trend (`signal_stats.py`); missing: novelty and the weighted sum |
| 2 | **Novelty: is the event on the drug's label?** | known risks add little value | 🔧 for the MVP: search the openFDA drug label `adverse_reactions` text for the event's MedDRA term, and show it as a flag; report how reliable it is (text matching is fuzzy) |
| 3 | **Weight sliders** in the app; the list re-ranks live | the expert adjusts the priority | 🔧 Streamlit sliders on the triage page |
| 4 | **"Why prioritized"**: how much each component contributed | explainability | ✅ partly (Shapley factors of the ML model); 🔧 add the contribution of each formula component |
| 5 | **Editable Signal Packet with signed expert comment** (name + date), exported as **PDF or Markdown + JSON** | the most important output for the expert | ✅ JSON export and expert override exist; 🔧 comment + signature in the packet, a readable export |
| 6 | **"Unknown" shown, never hidden** in the breakdowns | transparency about missing data | ✅ sex has "Unknown"; 🔧 same for age groups |

**Default weights:** proposed by us and justified from the EMA **GVP Module IX** prioritization criteria; validated with Nagarro.

## SHOULD — if there is time

| # | What | How |
|---|---|---|
| 7 | Seriousness **breakdown** (death, life-threatening, hospitalization, disability, congenital anomaly, other) | extra openFDA counts — FAERS has one field per category |
| 8 | **Age-group** breakdown and reporter **country** | openFDA `count` on age / country fields |
| 9 | Trend chart with the **baseline period marked** and **% change vs baseline** at the top of the detail | from the monthly counts we already download |
| 10 | More signals / **choose a drug** in the app | run `fetch_faers.py` for more pairs |
| 11 | At least **one literature link-out** (PubMed search for the drug + event) | a link, no integration needed |

## FUTURE DEVELOPMENT — goes on the final "future development" slide

- Duplicate detection (probabilistic matching; flag, never remove)
- Exposure / denominator (e.g. prescription counts) — for now a stated limitation
- PRR / ROR per period (trend of disproportionality)
- Patterns in specific groups (age, sex, country) as a score component
- Literature databases (PubMed, Embase), news context, social media, EHRs, manufacturing / supply chain
- Second-opinion workflow (send the packet to a colleague)

## Stated limitations (say them, do not hide them)

- FAERS has **no denominator** and **no case narratives** (public data).
- The novelty flag from label text is **approximate**.
- The ML component is trained on OMOP (known reactions): it measures the strength of the evidence, not urgency.

## Open questions for the team (and PPI)

1. Final app: our Streamlit app or the PPI app? (MIRPR Stage 5 allows integrating into the PPI app.)
2. Default weights and time windows for the trend (e.g. last 12 months vs the 12 before).
3. Who at Nagarro can test the app before the final demo?
