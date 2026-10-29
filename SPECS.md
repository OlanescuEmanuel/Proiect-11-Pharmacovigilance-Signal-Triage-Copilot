# Pharmacovigilance Signal Triage Copilot

> Milestone 1 · Designing Innovative Products (PPI) · UBB

---

## 1. Team and challenge

| Role | Name |
|---|---|
| Member | Herman Yanira |
| Member | Olanescu Emanuel |
| Member | Morosan Alexandra |

**Challenge:** Pharmacovigilance Signal Triage Copilot
**Board:** GitHub Projects (To do · Doing · Done)

---

## 2. The problem

After a drug is approved, new adverse reactions often appear only once it is used widely, in diverse populations and real clinical practice. Adverse event reports (from physicians, pharmacists, patients) are collected continuously, but:

- **the volume is very large** and keeps growing (e.g. FDA FAERS receives over a million reports per year);
- **the data is messy**: missing fields, the same drug written in many ways (brand name vs. active substance, typos), the same reaction described differently;
- **there are duplicate cases** (the same case reported by both patient and physician, or submitted several times);
- **key fields are typed by hand**: drug names are free text written by the reporter (brand names, doses and forms mixed in one field), and fields are often empty or wrong. The case narratives themselves are **not** included in the public FAERS data (they are removed for privacy); reactions are already coded as MedDRA terms.

As a result, pharmacovigilance experts spend a lot of time cleaning data and compiling documentation, and real signals may be detected late.

**The question the product answers:**
*"Which drug–event signals need immediate attention, and why?"*

---

## 3. The user

**Primary user:** the pharmacovigilance / drug safety expert (safety physician, signal management specialist) at a pharmaceutical company or a regulatory authority (e.g. ANMDMR, EMA).

- What they do today: periodically run disproportionality analyses, read cases manually, write signal assessment reports.
- What hurts: too many false signals, time lost on messy data and duplicates, documentation compiled by hand.
- What they need: a short, ordered and **justified** list, not a black box. The final decision stays with them.

**Secondary user:** the data analyst on the pharmacovigilance team, who maintains the data sources and thresholds.

---

## 4. Innovation hypothesis

> **We believe that** an assistant which automatically cleans reports, computes standard disproportionality metrics, and combines them with severity, time trend and similarity to previously confirmed signals into an **explainable priority score**
> **for** pharmacovigilance experts
> **will reduce** triage time and rank relevant signals higher than an ordering based on a single statistical metric (e.g. ROR).
>
> **We will know we are right when:** on historical data, signals later confirmed by authorities rank higher in our list than in the baseline ranking, and an expert finds the explanations useful.

**Why now:** the data is public (openFDA / FAERS), the statistical methods are standard, and AI models make it cheap to normalize messy fields, combine many indicators into one score and generate readable reports. The hard part is no longer building, but choosing what matters and verifying it.

---

## 5. User stories

### US1 — Clean data
**As a** pharmacovigilance expert, **I want** drug and reaction names to be normalized and duplicates removed, **so that** the statistics are not artificially inflated.

**Done when:**
- on a sample of 500 reports, at least 95% of drug names are correctly mapped to their active substance (checked manually);
- on a set of 100 manually labeled report pairs (duplicate / not duplicate), duplicate detection reaches precision ≥ 0.90 and recall ≥ 0.80.

### US2 — Standard statistical metrics
**As a** pharmacovigilance expert, **I want** to see the standard metrics for each drug–event pair (case count, PRR, ROR with 95% confidence interval), **so that** I can compare signals with the methods I already use.

**Done when:**
- metrics are computed for all pairs with at least 3 cases;
- for 10 test pairs, the values match an independent reference calculation (e.g. in a spreadsheet) to two decimal places;
- the automated tests for the calculation pass in CI.

### US3 — Prioritized list
**As a** pharmacovigilance expert, **I want** a list of signals ordered by a priority score, **so that** I start with the ones that matter most.

**Done when:**
- the score combines at least: disproportionality, severity (death, hospitalization), time trend, and similarity to confirmed signals;
- on historical data from an earlier period, at least half of the later-confirmed signals (e.g. from EMA PRAC lists) appear in the top 50;
- our ranking places confirmed signals higher, on average, than the baseline ranking based on ROR alone.

### US4 — Signal Packet
**As a** pharmacovigilance expert, **I want** an automatically generated *Signal Packet* for each signal, **so that** I don't compile the assessment documentation by hand.

**Done when:**
- the packet contains all 6 sections: description and context, time trend (chart), statistical metrics, 3–5 representative cases, reasons for prioritization, recommendations for further investigation;
- every number in the generated text can be traced back to the source data (zero invented figures in a sample of 10 manually checked packets);
- a packet is generated in under one minute.

### US5 — Explainability
**As a** pharmacovigilance expert, **I want** to understand why a signal has a given score, **so that** I can trust the recommendation or challenge it.

**Done when:**
- each score shows the top 3 contributing factors and the direction of their effect (e.g. using SHAP);
- an expert (the challenge owner or a collaborator) reviews 10 randomly chosen explanations and finds at least 7 of them useful.

---

## 6. Out of scope (this semester)

- Regulatory decisions: the system **suggests**, the expert **decides**.
- Establishing causality for individual cases.
- Integration with companies' production systems (Argus, EudraVigilance, etc.).
- Processing real personal patient data: we only work with public, anonymized data.

---

## 7. Data and assumptions

- **Main source:** FDA FAERS via openFDA (public, free).
- **Terminology:** FAERS reactions are already coded as MedDRA Preferred Terms; drugs can be normalized using RxNorm.
- **Ground truth for confirmed signals:** public lists of signals assessed by PRAC (EMA) or FDA drug safety communications.

---

## 8. Questions for the challenge owner

1. Which data source matters most to you: FAERS, EudraVigilance, or internal data?
2. What does triage look like today, and how long does assessing one signal take?
3. What makes a signal "relevant" for you: which criteria do you use in practice?
4. Is there a history of investigated signals (confirmed / refuted) we could use for training and evaluation?
5. What format should the Signal Packet have to be directly useful in your documentation?
6. Who can review the generated explanations and packets during the semester?
