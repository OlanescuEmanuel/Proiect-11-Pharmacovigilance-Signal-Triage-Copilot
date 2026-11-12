# Meeting minutes — challenge owners (Nagarro)

**Project:** Pharmacovigilance Signal Triage Copilot (Project 11) · Team 29
**Date:** 6 November 2026
**Type:** joint meeting of the teams working on Project 11 with the challenge owners from Nagarro

**Participants**
- Nagarro (challenge owners): Navnath Bodke, Mohammed Nizamuddin, Cristiana Bogateanu
- Team 29: Alexandra-Florentina Morosan, Otniel-Viorel Iacob, Olanescu Emanuel, Yanira Herman
- Other teams working on Project 11

## The 3 most important aspects discussed

1. **The goal is prioritization, not causality — and new signals matter most.**
   The tool sorts drug–event signals for the pharmacovigilance expert; the expert decides. Signals that are **new or not yet on the
   drug's label** should rank higher: risks that have been known for years add little value. The priority should be a **weighted score
   the expert can adjust**, combining seriousness, growth of reports compared with an earlier period, novelty (not on the label),
   patterns in specific patient groups, and disproportionality (PRR / ROR).

2. **What the expert needs to see: ranked list → signal detail → editable Signal Packet.**
   The detail of a signal should start with what the expert looks for first: number of reports, PRR / ROR with confidence interval and
   the increase compared with the baseline period, then charts over time and breakdowns by age, sex, country and seriousness. The Signal
   Packet must be **editable and exportable** (PDF, ideally also a structured format such as JSON), with the expert's **signed comment**
   (name and date) and a "why it was prioritized" section.

3. **Be transparent about the data, and keep the MVP focused.**
   Missing data must be **shown, not hidden** (e.g. an "unknown" category in every breakdown), and possible duplicate reports must be
   **flagged, never removed**. FAERS has no denominator (we do not know how many people took a drug), so this is a stated limitation.
   For the MVP, about 30–40 % of the full vision is enough: the **priority formula** and the **editable export** matter most;
   literature links, other data sources and news context are future development.

## Consequences for our project

- Our current model (trained on OMOP) answers *"is this a known adverse reaction?"*; it should become **one component** of the
  priority score (strength of the evidence), next to seriousness, trend and novelty — which also explains the weak priority results
  of our Milestone 3 tests (`evals/results.md`).
- Plan for the MVP: `documentation/meetings/2026-11-06_follow-up_MVP_plan.md`.
