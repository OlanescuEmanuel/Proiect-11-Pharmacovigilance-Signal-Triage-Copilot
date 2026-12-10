# Proiect 11 — Pharmacovigilance Signal Triage Copilot

**Echipa 29 (MIRPR):** Iacob Otniel-Viorel, Herman Yanira, Olănescu Emanuel — studenți la Facultatea de Matematică și
Informatică, Universitatea Babeș-Bolyai, Cluj-Napoca. La PPI, echipa include și Morosan Alexandra-Florentina.

**Challenge owner:** Nagarro

## Abstract grafic

![Abstract grafic](doc/figures/graphical_abstract.png)

**Problema:** după aprobarea unui medicament, reacțiile adverse noi apar abia în utilizarea pe scară largă. Rapoartele
ajung în baze uriașe (FDA FAERS primește peste un milion pe an), iar experții în farmacovigilență nu le pot analiza pe
toate. **Soluția:** aplicația calculează, pentru fiecare pereche medicament–reacție, indicatorii statistici standard
(PRR, ROR, IC, χ², trend) și un **model AI** antrenat pe perechi cu răspuns cunoscut (OMOP) estimează tăria dovezii.
Semnalele sunt ordonate după prioritate, iar fiecare scor este **explicat** (SHAP) într-un *Signal Packet*. Decizia
finală rămâne a expertului.

## Structura repository-ului

| Folder | Conținut |
|---|---|
| [`app/`](app/) | aplicația Streamlit (`app.py`), modelul AI integrat (`real_model.py`), statisticile (`signal_stats.py`), descărcarea datelor din openFDA (`fetch_faers.py`), experimentele pe etape (`stage2/`, `stage3/`, `stage4/`), datele (`data/`) și testele modelului (`evals/`) |
| [`doc/`](doc/) | raportul tehnic (`MIRPR.pdf` + sursa LaTeX `main.tex`), figurile, minutele întâlnirilor cu ownerii (`meetings/`) și documentele PPI (`ppi/`) |

**Rulare:**

```bash
cd app
pip install -r requirements.txt
python -m streamlit run app.py
```

## 1. Flow-ul de bază și funcționalitățile aplicației

Aplicația va funcționa ca un asistent inteligent (Copilot) cu o interfață simplă (Dashboard) adresată experților în siguranța medicamentelor.

- **Conectarea surselor de date:** Utilizatorul poate vizualiza un set de date încărcat (ex. extrase din baza openFDA FAERS).
- **Lista de semnale prioritizată:** Aplicația afișează o listă de asocieri „Medicament - Reacție Adversă” (semnale), ordonate descrescător în funcție de un **Scor de Prioritate AI**.
- **Signal Packet (Detaliere):** La un click pe un semnal, se deschide un ecran detaliat care conține evoluția temporală a raportărilor (grafice), statistici, exemple de cazuri și **explicația generată de AI** pentru acel scor (ex. „Acest semnal necesită atenție imediată datorită unei creșteri de 300% a raportărilor în ultimele două luni pentru grupul demografic X”).
- **Stadiul actual:** scorul și explicația sunt calculate de un **model AI real** (regresie logistică antrenată pe setul de referință OMOP, rulată local, cu contribuții SHAP exacte), pe date reale descărcate din openFDA FAERS. Modelul ales în Etapa 4 (16 trăsături) urmează să fie integrat în Etapa 5, împreună cu noutatea semnalului (reacția este sau nu în prospect) și scorul de prioritate ponderat cerut de owneri.

### Arhitectura Soluției

```mermaid
flowchart LR
    A[Date Brute openFDA FAERS] --> B[Pipeline Curățare & Deduplicare]
    B --> C[Normalizare Medicamente RxNorm & Codificare MedDRA]
    C --> D[Calcul Statistici Disproporționalitate: PRR, ROR, IC, Trend]
    D --> E[Model AI / ML Triage]
    E --> F[Scor Prioritate: 0 - 1 & Explicabilitate XAI]
    F --> G[Dashboard Interactiv & Signal Packet]
```

---

## 2. Descrierea problemei rezolvate cu AI

**Descrierea plastică:**
Experții în farmacovigilență trebuie, practic, să găsească „un ac într-un car de fân de dimensiunea unui munte”. În mod normal, ei sunt bombardați de milioane de rapoarte medicale aglomerate, care conțin texte dezordonate, date duplicate, sau nume de medicamente scrise în zeci de feluri. În loc să investigheze clinic o reacție adversă potențial mortală, ei pierd enorm de mult timp „făcând curățenie” prin tabele. AI-ul nostru preia rolul unui super-asistent care citește tot, sortează, elimină zgomotul și le pune pe birou doar dosarele urgente, zicând: „Atenție la acest medicament, iată de ce!”.

**Descrierea formală:**
Problema formulată este una de **clasificare și ranking (Information Retrieval)** combinată cu Procesarea Limbajului Natural (NLP).

- **De ce e important:** Reduce timpul de triaj manual, permițând experților să valideze clinic mai rapid problemele reale de siguranță, salvând astfel pacienții de efecte adverse severe.
- **Cine sunt utilizatorii:** Experții în farmacovigilență din cadrul companiilor farmaceutice, analiștii de date medicale și autoritățile de reglementare (ex: FDA, EMA, ANMDMR).
- **Date de intrare:** Perechea medicament–reacție adversă, descrisă prin următoarele caracteristici: PRR, ROR, IC (Information Component), număr de cazuri, procent de cazuri grave, trend în timp. Numele medicamentelor provin din rapoarte FAERS și necesită normalizare (ex. „LIPITOR" → atorvastatin); reacțiile sunt deja codificate în MedDRA. Datele publice FAERS nu conțin descrieri textuale libere din cauza confidențialității.
- **Date de ieșire:** Un scor de prioritate între 0 și 1 pentru fiecare semnal, însoțit de metadate structurate (Signal Packet) și explicație XAI.
- **Măsurarea performanței AI:** Se vor utiliza metrici specifice de Machine Learning:
  - **Recall (Sensibilitatea):** Cea mai importantă metrică; este vital să nu ratăm un efect advers real (False Negatives trebuie minimizate).
  - **Precision și F1-Score:** Pentru a măsura acuratețea semnalelor marcate ca urgente și a nu copleși experții cu alarme false.
  - **AUC-ROC:** Pentru performanța generală de clasificare și separare a semnalelor relevante de cele nerelevante.
  - **Precision@k:** Câte dintre primele k semnale returnate sunt reale (relevant pentru ranking).
- **Baseline:** Regula Evans (PRR ≥ 2, χ² ≥ 4, minim 3 cazuri).

---

## 3. Related work & useful tools and technologies

În dezvoltarea proiectului ne raportăm la următoarele 6 lucrări și soluții din domeniu, care abordează detecția reacțiilor adverse (ADR) prin Machine Learning și procesarea limbajului natural:

**1. Machine Learning Models for Predicting Serious Adverse Event Reports in GLP-1 Receptor Agonists Using FAERS 2015-2025 (ISPOR Poster, 2026)**

- **Date folosite:** Date structurate extrase din sistemul FAERS (2015-2025), cu focus specific pe medicamentele agoniste ale receptorilor GLP-1.
- **Algoritmi AI:** Logistic Regression și Random Forest.
- **Performanțe obținute:** Modelele au atins o performanță generală foarte bună, obținând un scor **ROC-AUC de 0.876 (Logistic Regression) și 0.916 (Random Forest)**.
- **Tehnologii & Git:** Python (Scikit-Learn). **Nu** se oferă cod public / Git pentru această lucrare.
- **Link:** [ISPOR 2026 Poster (pagina oficială)](https://www.ispor.org/heor-resources/presentations-database/presentation-cti/ispor-2026/poster-session-5-3/machine-learning-models-for-predicting-serious-adverse-event-reports-in-glp-1-receptor-agonists-using-faers-2015-2025)

**2. Predicting adverse drug reactions using machine learning on FAERS data (Scientific Reports, 2024)**

- **Date folosite:** Seturi de date din openFDA FAERS vizând 30 de reacții adverse medicamentoase (ADR) distincte.
- **Algoritmi AI:** Ansamblu de modele clasice (Random Forest) combinate cu Deep Learning (rețele neurale dense - DNN).
- **Performanțe obținute:** Clasificatoarele au atins un scor **AUC pentru Random Forest = 0.681** și pentru **Deep Learning = 0.700** în testele de validare.
- **Tehnologii & Git:** Dezvoltat în Python (TensorFlow, Pandas). Lucrarea nu menționează un repository GitHub public.
- **Link:** https://www.nature.com/articles/s41598-024-74505-2

**3. Use of proportional reporting ratios (PRRs) for signal generation from spontaneous adverse drug reaction reports (Pharmacoepidemiology and Drug Safety, 2001)**

- **Date folosite:** UK Yellow Card database; 15 medicamente nou-introduse pe piață cu cele mai multe raportări ADR.
- **Algoritmi AI:** Metoda statistică PRR (Proportional Reporting Ratio) — nu ML, ci baseline-ul statistic al proiectului.
- **Performanțe obținute:** A identificat **481 de semnale** care îndeplinesc criteriile minime (≥3 cazuri, PRR ≥ 2, χ² ≥ 4) în perioada 1996–1998. Dintre acestea, 70% erau reacții adverse cunoscute, 13% erau evenimente legate de boala de bază, iar 17% erau semnale care necesitau evaluare suplimentară .
- **Tehnologii & Git:** Metodă statistică clasică. Nu se aplică Git.
- **Link:** https://doi.org/10.1002/pds.677

**4. Modeling Polypharmacy Side Effects with Graph Convolutional Networks (Decagon / Bioinformatics, 2018)**

- **Date folosite:** SIDER (Side Effect Resource), RxNorm, DrugCentral și baze de date cu interacțiuni proteice (PPI).
- **Algoritmi AI:** Graph Convolutional Networks (GCN) – o rețea care privește medicamentele și reacțiile ca noduri într-un graf bidimensional.
- **Performanțe obținute:** Modelul Decagon a atins un **ROC-AUC de 0.87** și un **AUPRC (Area Under Precision-Recall Curve) de 0.83**.
- **Tehnologii & Git:** PyTorch Geometric. Codul este open-source pe **GitHub** (oferit de Stanford University SNAP).
- **Link:** [Decagon Paper](https://academic.oup.com/bioinformatics/article/34/13/i457/5045770)

**5. A Bayesian neural network method for adverse drug reaction signal generation (European Journal of Clinical Pharmacology, 1998)**

- **Date folosite:** Baza de date a Uppsala Monitoring Centre (OMS), cu aproximativ 2 milioane de rapoarte ADR din 47 de țări.
- **Algoritmi AI:** BCPNN (Bayesian Confidence Propagation Neural Network) — metoda OMS de detectare a semnalelor.
- **Performanțe obținute:** La un update trimestrial, 1004 combinații medicament-ADR au atins nivelul de încredere de 97.5%. Dintre acestea, 307 erau ADR potențial grave, iar 53 erau legate de medicamente noi. 12 dintre acestea din urmă nu apăreau în sursele de referință standard.
- **Tehnologii & Git:** Metodă Bayesiană cu rețele neurale. Nu se aplică Git.
- **Link:** https://pubmed.ncbi.nlm.nih.gov/9696956/

**6. Replication of the OMOP Experiment in Europe: Evaluating Methods for Risk Identification in Electronic Health Record Databases (Drug Safety, 2013)**

- **Date folosite:** OMOP reference set — perechi medicament–reacție confirmate sau infirmate, utilizate pentru evaluarea metodelor de identificare a riscurilor.
- **Algoritmi AI:** Evaluare comparativă a metodelor statistice pentru risk identification (nu un singur algoritm ML).
- **Performanțe obținute:** Lucrarea replică experimentul OMOP în baze de date europene și evaluează performanța metodelor de identificare a riscurilor. Setul de referință OMOP este utilizat pe scară largă ca ground truth pentru etichetarea semnalelor în studii de farmacovigilență.
- **Tehnologii & Git:** Metodologie de evaluare epidemiologică. Nu se aplică Git.
- **Link:** https://doi.org/10.1007/s40264-013-0109-8
