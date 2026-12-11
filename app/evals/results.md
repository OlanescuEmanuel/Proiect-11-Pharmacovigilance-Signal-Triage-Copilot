# Evaluation results — mock vs real model

Test set: `cases.json` (11 cases, status: DRAFT - to be reviewed by the team and, ideally, the challenge owner). **Priority** passes when the predicted priority is one of the expected ones. **Real signal** passes when the prediction calls the pair a signal (High or Medium) exactly when it is a real adverse reaction (✔ / ✘).

| Case | Expected priority | Real signal? | Mock | Model | Model's main reason |
|---|---|---|---|---|---|
| semaglutide → pancreatitis | High | yes | ✅ High (0.87) ✔ | ✅ High (0.70) ✔ | Disproportionality (PRR = 6.37) |
| montelukast → suicidal_ideation | High | yes | ✅ High (0.91) ✔ | ✅ High (0.67) ✔ | Disproportionality (PRR = 4.04) |
| levofloxacin → tendon_rupture | High / Medium | yes | ✅ High (0.82) ✔ | ✅ High (0.89) ✔ | Disproportionality (PRR = 25.16) |
| atorvastatin → rhabdomyolysis | Medium | yes | ✅ Medium (0.68) ✔ | ❌ High (0.68) ✔ | Disproportionality (PRR = 6.35) |
| pioglitazone → bladder_cancer | Medium | yes | ✅ Medium (0.55) ✔ | ❌ High (0.96) ✔ | Disproportionality (PRR = 77.47) |
| metformin → nausea | Low | yes | ✅ Low (0.12) ✘ | ❌ Medium (0.42) ✔ | Disproportionality (PRR = 1.86) |
| atorvastatin → headache | Low | no | ✅ Low (0.08) ✔ | ❌ Medium (0.33) ✘ | Disproportionality (PRR = 1.24) |
| caspofungin → acute_liver_injury | High / Medium | yes | ❌ Low (0.30) ✘ | ✅ High (0.79) ✔ | Disproportionality (PRR = 8.57) |
| disulfiram → upper_gi_bleeding | Low | no | ✅ Low (0.30) ✔ | ✅ Low (0.23) ✔ | Disproportionality (PRR = 0.66) |
| frovatriptan → acute_myocardial_infarction | High / Medium | yes | ❌ Low (0.30) ✘ | ❌ Low (0.11) ✘ | Disproportionality (PRR = 0.24) |
| prochlorperazine → acute_kidney_injury | Low | no | ✅ Low (0.30) ✔ | ❌ Medium (0.47) ✘ | Disproportionality (PRR = 2.19) |

**mock: priority 9 / 11 · real signal 8 / 11.**

**model: priority 5 / 11 · real signal 8 / 11.**

## Why each case expects this

- **semaglutide → pancreatitis** — Serious event, fast-growing use (+56% reports in 12 months): needs attention now.
- **montelukast → suicidal_ideation** — Serious neuropsychiatric event in a drug widely used in children (FDA boxed warning, 2020).
- **levofloxacin → tendon_rupture** — Very strong, serious and real, but a known class effect already in a boxed warning.
- **atorvastatin → rhabdomyolysis** — Serious and real, but already known and in the label: monitor, not urgent.
- **pioglitazone → bladder_cancer** — Real and already investigated; reports inflated by litigation (stimulated reporting).
- **metformin → nausea** — Very common, mild and expected effect, in the label: no action needed.
- **atorvastatin → headache** — Background noise: common in the population, weak disproportionality (PRR 1.4).
- **caspofungin → acute_liver_injury** — OMOP positive control; strongly over-reported (PRR 8.6).
- **disulfiram → upper_gi_bleeding** — OMOP negative control; only 3 reports, reported less than average.
- **frovatriptan → acute_myocardial_infarction** — OMOP positive control (triptans can cause coronary spasm). HARD: only 2 reports in FAERS.
- **prochlorperazine → acute_kidney_injury** — OMOP negative control. HARD: PRR 2.2 explained by the disease (vomiting -> dehydration), not the drug.
