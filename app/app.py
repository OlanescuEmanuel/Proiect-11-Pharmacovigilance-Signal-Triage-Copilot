"""
Pharmacovigilance Signal Triage Copilot - walking skeleton (MVP).

Flow:  1. Data sources  ->  2. Signal triage (prioritized list)  ->  3. Signal Packet (details)

The statistics are computed from real openFDA FAERS data (data/signals_faers.json).
The AI priority score comes from a real model (real_model.py): the logistic regression chosen in
MIRPR Stage 4, trained on the OMOP reference set and running locally. The app handles every AI
state: waiting, result and error ("Demo controls" in the sidebar can simulate a slow or failing
service).

Run:  python -m streamlit run app.py
"""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import priority
import real_model as ai_model
import signal_stats

DATA_FILE = Path(__file__).resolve().parent / "data" / "signals_faers.json"
PAGES = ["1. Data sources", "2. Signal triage", "3. Signal Packet", "4. Model comparison"]
PRIORITIES = ["High", "Medium", "Low"]
PRIORITY_RANK = {"High": 0, "Medium": 1, "Low": 2, "Unavailable": 3}
PRIORITY_COLORS = {"High": "#d64545", "Medium": "#e0a030", "Low": "#4a9a5c", "Unavailable": "#888888"}
AI_DISCLAIMER = "AI suggestion · may be wrong"

st.set_page_config(page_title="PV Signal Triage Copilot", page_icon="💊", layout="wide")


@st.cache_data
def load_data():
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    rows = [{"signal": s, "stats": signal_stats.compute_all(s)} for s in data["signals"]]
    return data, rows


def title(signal):
    return f"{signal['drug'].capitalize()} — {signal['event'].capitalize()}"


data, rows = load_data()
by_id = {r["signal"]["id"]: r for r in rows}
DRUGS = sorted({r["signal"]["drug"] for r in rows})
END_MONTH = max((m for r in rows for m in r["signal"]["monthly"]), default=None)  # for the 12-month trend
all_ids = list(by_id)

st.session_state.setdefault("page", PAGES[0])
st.session_state.setdefault("selected_signal", all_ids[0])
st.session_state.setdefault("ai_results", {})   # signal id -> {"ok", "prediction" | "error", "at"}
st.session_state.setdefault("overrides", {})    # signal id -> {"label", "note"} set by the expert
st.session_state.setdefault("history", {})      # signal id -> previous overrides (for undo)
st.session_state.setdefault("feedback", {})     # signal id -> {"useful": bool, "comment": str}
for _k, _w in priority.DEFAULT_WEIGHTS.items():   # weights of the weighted priority (sidebar sliders)
    st.session_state.setdefault(f"weight_{_k}", _w)
ai_results = st.session_state.ai_results
overrides = st.session_state.overrides


# ---------------------------------------------------------------- AI calls (waiting / result / error)
def run_ai(ids, label):
    """Calls the AI model for the given signals and shows the waiting state while it runs."""
    latency = st.session_state.get("latency", 1.0)
    failures = 0
    with st.status(label, expanded=True) as status:
        progress = st.progress(0.0)
        for i, sid in enumerate(ids, 1):
            r = by_id[sid]
            progress.progress(i / len(ids), text=f"Scoring {title(r['signal'])} ({i}/{len(ids)})…")
            try:
                prediction = ai_model.predict(r["signal"], r["stats"], latency_s=latency / len(ids),
                                              fail=st.session_state.get("simulate_failure", False),
                                              end_month=END_MONTH)
                ai_results[sid] = {"ok": True, "prediction": prediction, "at": datetime.now()}
            except ai_model.AIServiceError as error:
                ai_results[sid] = {"ok": False, "error": str(error), "at": datetime.now()}
                failures += 1
        if failures:
            status.update(label=f"AI analysis failed for {failures} of {len(ids)} signal(s)",
                          state="error", expanded=False)
        else:
            status.update(label=f"AI analysis complete ({len(ids)} signal(s))", state="complete",
                          expanded=False)


def ensure_ai(ids, label="Analyzing signals with the AI model…"):
    missing = [sid for sid in ids if sid not in ai_results]
    if missing:
        run_ai(missing, label)


def ai_prediction(sid):
    result = ai_results.get(sid)
    return result["prediction"] if result and result["ok"] else None


def final_priority(sid):
    """The expert's priority if they changed it, otherwise the AI suggestion."""
    if sid in overrides:
        return overrides[sid]["label"], "Expert"
    prediction = ai_prediction(sid)
    return (prediction["label"], "AI") if prediction else ("Unavailable", "—")


# ---------------------------------------------------------------- weighted priority (priority.py)
@st.cache_data(show_spinner=False)
def novelty_of(drug, event):
    """Is the event in the drug's FDA label? None when the novelty module or the label is not available."""
    return priority.lookup_novelty(drug, event)


def current_weights():
    return {k: st.session_state[f"weight_{k}"] for k in priority.COMPONENTS}


def reset_weights():
    for k, w in priority.DEFAULT_WEIGHTS.items():
        st.session_state[f"weight_{k}"] = w


def weighted_priority(sid):
    """Components (0-1) and the weighted score of one signal, with the expert's current weights."""
    r = by_id[sid]
    novelty_result = novelty_of(r["signal"]["drug"], r["signal"]["event"])
    comps = priority.components(r["signal"], r["stats"], ai_prediction(sid), END_MONTH, novelty_result)
    return comps, priority.weighted_score(comps, current_weights()), novelty_result


def novelty_text(novelty_result):
    on_label = novelty_result.get("on_label") if novelty_result else None
    return {True: "on label", False: "🆕 new", None: "unknown"}[on_label]


def open_packet(sid):
    st.session_state.selected_signal = sid
    st.session_state.page = PAGES[2]


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("💊 PV Signal Triage Copilot")
    st.radio("Navigation", PAGES, key="page")
    st.divider()
    st.caption(f"Data: openFDA FAERS, fetched {data['fetched_at'][:10]}")
    st.caption(f"AI model: {ai_model.MODEL_VERSION}")
    with st.expander("ℹ️ What the AI can and can't do", expanded=False):
        st.markdown(
            "**It can:** rank drug–event pairs by how likely they are to need attention, "
            "and show which factors raised or lowered the score.  \n"
            "**It can't:** prove that a drug caused a reaction, read case narratives "
            "(not available in public FAERS) or take regulatory decisions.  \n"
            "**You decide:** every score is a suggestion; you can change the priority of any signal.  \n"
            "**Now:** a logistic regression trained on 239 expert-labelled pairs (OMOP), running locally; it uses "
            "4 statistics that do not depend on how much a drug is used: PRR, IC, the 12-month trend and "
            "the share of patients under 40."
        )
    with st.expander("⚖️ Weighted priority (your weights)", expanded=False):
        st.caption("How much each component counts in the **weighted priority** of the triage list. "
                   "The weights are rescaled to sum to 100%.")
        for k in priority.COMPONENTS:
            st.slider(priority.COMPONENT_NAMES[k], 0.0, 1.0, step=0.05, key=f"weight_{k}",
                      help=priority.COMPONENT_HELP[k])
        total = sum(current_weights().values())
        if total:
            st.caption(" · ".join(f"{priority.COMPONENT_NAMES[k].split(' (')[0]} {w / total:.0%}"
                                  for k, w in current_weights().items()))
        else:
            st.warning("All weights are 0: the weighted priority is not computed.")
        st.button("Reset to the defaults (EMA GVP IX)", on_click=reset_weights,
                  help="AI evidence 40%, seriousness, trend and novelty 20% each: evidence first (signal "
                       "validation), then the three prioritisation criteria of EMA GVP Module IX, equally.")
    with st.expander("🧪 Demo controls (simulate a slow / failing service)", expanded=False):
        st.slider("Simulated AI response time (s)", 0.0, 10.0, 1.0, 0.5, key="latency",
                  help="Increase it to see the waiting state.")
        st.toggle("Simulate AI failure", key="simulate_failure",
                  help="The next AI call fails, to show the error state. Then press Retry.")
        st.button("Clear AI results", on_click=lambda: ai_results.clear(),
                  help="Forget all AI results; they are recomputed on the next page view.")


# ---------------------------------------------------------------- page 1
BRAND_NAMES = {
    "atorvastatin": {"LIPITOR", "TORVAST", "SORTIS", "CADUET"},
    "levofloxacin": {"LEVAQUIN", "TAVANIC", "CRAVIT"},
    "semaglutide": {"OZEMPIC", "WEGOVY", "RYBELSUS"},
    "montelukast": {"SINGULAIR"},
    "pioglitazone": {"ACTOS", "ACTOPLUS MET", "DUETACT", "COMPETACT"},
    "metformin": {"GLUCOPHAGE", "JANUMET", "GLUCOVANCE", "SYNJARDY", "XIGDUO"},
}

# Mocked: deduplication is not implemented yet (user story US1). In-memory example only.
MOCK_DUPLICATES = [
    {"Group": "D-1", "Reports": "DEMO-1001, DEMO-1002", "Matched on": "same age, sex, country, event date and drugs",
     "Similarity": 0.97, "Decision": "Duplicate"},
    {"Group": "D-2", "Reports": "DEMO-1003, DEMO-1004", "Matched on": "follow-up version of the same case",
     "Similarity": 0.99, "Decision": "Duplicate"},
    {"Group": "D-3", "Reports": "DEMO-1005, DEMO-1006", "Matched on": "same drugs and event, different age",
     "Similarity": 0.62, "Decision": "Needs review"},
]


def normalize_name(raw, drug):
    """Simple matching of a raw drug name to the monitored ingredient (RxNorm is planned)."""
    name = (raw or "").upper()
    if name in BRAND_NAMES.get(drug, set()):
        return drug, "brand name"
    if drug.upper() == name:
        return drug, "exact"
    if drug.upper() in name:
        return drug, "name + dose / form"
    return "—", "not matched"


def page_data_sources():
    st.header("Data sources")
    st.write(
        "The copilot analyses spontaneous adverse event reports from the **FDA Adverse Event "
        "Reporting System (FAERS)**, accessed through the public **openFDA** API. Each report "
        "contains the drugs taken by the patient (as written by the reporter), the reactions "
        "(coded as MedDRA Preferred Terms), demographics and seriousness criteria."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reports in FAERS", f"{data['total_reports']:,}")
    c2.metric("Candidate signals monitored", len(rows))
    c3.metric("Reports for these signals", f"{sum(r['stats']['cases'] for r in rows):,}")
    c4.metric("Pass the classic PRR rule", sum(r["stats"]["evans_signal"] for r in rows))

    st.subheader("Data quality")
    st.markdown("**Drug names as reported → active ingredient**")
    st.caption("The same ingredient appears under brand names, doses, forms or typos. "
               "Normalization examples are listed first. Matching is simple for now (RxNorm is planned).")
    names = {}
    for r in rows:
        drug = r["signal"]["drug"]
        for case in r["signal"]["examples"]:
            for raw in dict.fromkeys(filter(None, case["drugs_as_reported"])):
                ingredient, how = normalize_name(raw, drug)
                if raw not in names or names[raw]["Normalized ingredient"] == "—":
                    names[raw] = {"Raw name in report": raw, "Normalized ingredient": ingredient,
                                  "How": how, "Example report": case["report_id"]}
    order = {"brand name": 0, "name + dose / form": 1, "exact": 2, "not matched": 3}
    table = sorted(names.values(), key=lambda n: order[n["How"]])
    matched = sum(n["How"] != "not matched" for n in table)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch", height=280)
    st.caption(f"{matched} of {len(table)} distinct names in the example cases were mapped to a "
               "monitored ingredient; the others are co-medications.")

    st.markdown("**Duplicate reports**")
    st.badge("Mock data", icon="🧪", color="orange")
    st.caption("Deduplication is not implemented yet: the counts in this app are per report. "
               "The table shows how detected duplicates will be presented (example data, not real reports).")
    st.dataframe(pd.DataFrame(MOCK_DUPLICATES), hide_index=True, width="stretch",
                 column_config={"Similarity": st.column_config.ProgressColumn(
                     "Similarity", min_value=0, max_value=1, format="%.2f")})

    st.subheader("Pipeline")
    st.markdown(
        "1. **Collect** reports from openFDA FAERS  \n"
        "2. **Normalize** drug names (RxNorm) and reactions (MedDRA), **deduplicate** cases  \n"
        "3. **Compute** disproportionality indicators (PRR, ROR, IC, χ²) and temporal trends  \n"
        "4. **AI model** (logistic regression trained on OMOP) estimates the strength of the evidence, "
        "explained with SHAP  \n"
        "5. **Signal Packet** is generated for the safety expert"
    )
    st.button("Go to the signal triage list →", type="primary",
              on_click=lambda: st.session_state.update(page=PAGES[1]))


# ---------------------------------------------------------------- page 2
def page_triage():
    st.header("Signal triage — which drug-event pairs need attention now, and why?")
    if st.button("🔄 Re-run AI scoring", help="Ask the AI model again for all signals."):
        run_ai(all_ids, "Re-analyzing all signals with the AI model…")
    ensure_ai(all_ids)

    failed = [sid for sid in all_ids if not ai_results[sid]["ok"]]
    if failed:
        st.error(f"The AI model could not score {len(failed)} of {len(all_ids)} signals "
                 f"({ai_results[failed[0]]['error']}). Their priority is shown as *Unavailable* and they are "
                 "ordered by the classic PRR. All statistics are still available.", icon="⚠️")
        st.button("Retry AI scoring", type="primary", key="retry_list",
                  on_click=lambda: [ai_results.pop(sid) for sid in failed])
    st.badge(AI_DISCLAIMER, icon="🤖", color="blue")
    st.caption("Priorities are AI suggestions. You can change the priority of any signal in its Signal Packet.")

    # overview: how many signals in each priority band
    counts = Counter(final_priority(sid)[0] for sid in all_ids)
    m0, m1, m2, m3 = st.columns(4)
    m0.metric("Signals analysed", f"{len(all_ids):,}", f"{len(DRUGS)} drugs", delta_color="off")
    m1.metric("🔴 High priority", counts["High"])
    m2.metric("🟠 Medium priority", counts["Medium"])
    m3.metric("🟢 Low priority", counts["Low"])

    f0, f1, f2, f3, f4 = st.columns([1.8, 2, 2, 2, 1.5])
    sort_by = f0.radio("Order by", ["AI priority band", "Weighted priority"], key="sort_by",
                       help="Weighted priority: AI evidence, seriousness, trend and novelty, with the weights "
                            "of the sidebar (⚖️ Weighted priority).")
    drugs = f1.multiselect("Drug", DRUGS, format_func=str.capitalize, placeholder="All drugs")
    search = f2.text_input("Adverse event contains", placeholder="e.g. kidney, rupture…").strip().upper()
    options = PRIORITIES + (["Unavailable"] if failed else [])
    levels = f3.multiselect("Priority", options, default=options)
    min_score = f4.slider("Minimum AI score", 0.0, 1.0, 0.0, 0.05,
                          help="Signals without an AI score are always shown.")

    visible = []
    for sid in all_ids:
        r, prediction = by_id[sid], ai_prediction(sid)
        label, source = final_priority(sid)
        signal = r["signal"]
        if (label in levels and (prediction is None or prediction["score"] >= min_score)
                and (not drugs or signal["drug"] in drugs) and search in signal["event"]):
            visible.append((sid, r, prediction, label, source, weighted_priority(sid)))
    if sort_by == "Weighted priority":
        visible.sort(key=lambda v: (v[5][1]["score"] is None, -(v[5][1]["score"] or 0), -v[1]["stats"]["prr"]))
    else:
        visible.sort(key=lambda v: (PRIORITY_RANK[v[3]], -(v[2]["score"] if v[2] else 0), -v[1]["stats"]["prr"]))

    if not visible:
        st.info("No signal matches the filters.")
        return
    table = pd.DataFrame([{
        "Priority": label,
        "Set by": "Expert ✎" if source == "Expert" else source,
        "AI score": prediction["score"] if prediction else None,
        "Weighted priority": weighted[1]["score"],
        "Drug": r["signal"]["drug"].capitalize(),
        "Adverse event": r["signal"]["event"].capitalize(),
        "Cases": r["stats"]["cases"],
        "PRR": round(r["stats"]["prr"], 2),
        "ROR": round(r["stats"]["ror"], 2),
        "IC": round(r["stats"]["ic"], 2),
        "Serious %": round(r["stats"]["serious_pct"], 1),
        "Countries": r["signal"].get("n_countries"),
        "Trend 12m": (f"{r['stats']['trend_12m']:+.0%}" if r["stats"]["trend_12m"] is not None else "n/a"),
        "In FDA label": novelty_text(weighted[2]),
        "Classic rule": "signal" if r["stats"]["evans_signal"] else "—",
    } for _, r, prediction, label, source, weighted in visible])

    st.caption(f"Showing {len(visible):,} of {len(all_ids):,} signals, most important first. "
               "Select a row to open its Signal Packet.")
    event = st.dataframe(
        table.style.map(lambda v: f"color: {PRIORITY_COLORS[v]}; font-weight: bold", subset=["Priority"]),
        hide_index=True, width="stretch", height=min(38 + 35 * len(table), 560),
        on_select="rerun", selection_mode="single-row",
        column_config={"AI score": st.column_config.ProgressColumn(
            "AI score", min_value=0, max_value=1, format="%.2f"),
            "Weighted priority": st.column_config.ProgressColumn(
                "Weighted priority", min_value=0, max_value=1, format="%.2f",
                help="AI evidence, seriousness, trend and novelty, weighted with the sidebar sliders.")},
    )
    if event.selection.rows:
        sid, r = visible[event.selection.rows[0]][:2]
        st.button(f"Open Signal Packet: {title(r['signal'])} →", type="primary",
                  on_click=open_packet, args=(sid,))

    with st.expander("How to read the indicators"):
        st.markdown(
            "- **PRR / ROR** — how many times more often the event is reported with this drug "
            "than with all other drugs (> 2 is usually considered a signal).  \n"
            "- **IC** — Information Component (Bayesian, used by WHO-UMC); > 0 means over-reporting.  \n"
            "- **Classic rule** — Evans criterion: PRR ≥ 2, χ² ≥ 4, at least 3 cases. "
            "This is the non-AI baseline the model must beat.  \n"
            "- **AI score** — estimated probability that the signal is clinically relevant and "
            "needs attention, from a logistic regression trained on 239 expert-labelled pairs (OMOP).  \n"
            "- **Set by** — *AI* if the priority is the AI suggestion, *Expert ✎* if you changed it.  \n"
            "- **Weighted priority** — your ranking: a weighted average of AI evidence, seriousness, "
            "12-month trend and novelty (each 0–1), with the weights of the sidebar. A component that cannot "
            "be computed is left out and the other weights are rescaled. The Signal Packet shows the breakdown.  \n"
            "- **In FDA label** — whether the event is already in the drug's FDA label (*new* = not listed)."
        )


# ---------------------------------------------------------------- page 3
def save_feedback(sid):
    value = st.session_state.get(f"feedback_widget_{sid}")
    if value is not None:
        st.session_state.feedback[sid] = {"useful": value == 1, "comment": ""}


def save_override(sid, label, note):
    st.session_state.history.setdefault(sid, []).append(overrides.get(sid))
    overrides[sid] = {"label": label, "note": note}


def undo_override(sid):
    history = st.session_state.history.get(sid)
    previous = history.pop() if history else None
    if previous:
        overrides[sid] = previous
    else:
        overrides.pop(sid, None)


def description(signal, stats):
    """Description and context of the signal - every number comes from the data."""
    months = sorted(signal["monthly"])
    period = f"between {months[0]} and {months[-1]}" if months else ""
    return (
        f"**{signal['drug'].capitalize()}** and the adverse event **{signal['event'].lower()}** appear together in "
        f"**{stats['cases']:,}** FAERS reports received {period} "
        f"({stats['serious_pct']:.0f}% serious, {signal['deaths']:,} with a fatal outcome). "
        f"The event is reported **{stats['prr']:.1f} times** more often with {signal['drug']} than with all "
        f"other drugs (PRR). Classic rule (Evans): **{'signal' if stats['evans_signal'] else 'no signal'}**."
    )


def page_packet():
    options = all_ids
    signal_id = st.selectbox("Signal", options, index=options.index(st.session_state.selected_signal),
                             format_func=lambda i: title(by_id[i]["signal"]))
    st.session_state.selected_signal = signal_id
    signal, stats = by_id[signal_id]["signal"], by_id[signal_id]["stats"]

    st.button("← Back to the triage list", on_click=lambda: st.session_state.update(page=PAGES[1]))
    st.header(f"Signal Packet: {title(signal)}")

    # 1. description and context
    st.subheader("1. Description and context")
    st.markdown(description(signal, stats))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cases (FAERS)", f"{stats['cases']:,}")
    c2.metric("PRR [95% CI]", f"{stats['prr']:.2f}", f"{stats['prr_lo']:.2f} – {stats['prr_hi']:.2f}",
              delta_color="off")
    c3.metric("Reports last 12 months", stats["reports_last_12m"],
              f"{stats['trend_12m']:+.0%} vs previous 12m" if stats["trend_12m"] is not None else None,
              delta_color="inverse")
    c4.metric("Classic rule (Evans)", "signal" if stats["evans_signal"] else "no signal")

    # 2. AI assessment: waiting / result / error
    st.subheader("2. Why this priority? (AI assessment)")
    with st.container(border=True):
        failed_before = signal_id in ai_results and not ai_results[signal_id]["ok"]
        if st.button("Retry" if failed_before else "🔄 Regenerate", key=f"regen_{signal_id}",
                     type="primary" if failed_before else "secondary",
                     help="Ask the AI model again for this signal."):
            run_ai([signal_id], f"Re-analyzing {title(signal)}…")
        ensure_ai([signal_id], f"Analyzing {title(signal)} with the AI model…")
        result = ai_results[signal_id]

        if not result["ok"]:
            st.error(f"The AI assessment is not available: {result['error']} "
                     "The statistics, chart and cases below are not affected. Press **Retry** to try again.",
                     icon="⚠️")
        else:
            prediction = result["prediction"]
            label, source = final_priority(signal_id)
            m1, m2 = st.columns(2)
            m1.metric("AI priority score", f"{prediction['score']:.2f}", prediction["label"],
                      delta_color="inverse" if prediction["label"] != "Low" else "normal")
            m2.metric("Final priority", label, "set by you" if source == "Expert" else "AI suggestion",
                      delta_color="off")
            st.badge(f"{AI_DISCLAIMER} · {prediction['model']} · generated {result['at']:%H:%M:%S}",
                     icon="🤖", color="blue")
            st.info(prediction["explanation"])
            if prediction["factors"]:
                factors = pd.DataFrame(prediction["factors"], columns=["Factor", "Contribution"])
                factors["Label"] = factors["Contribution"].map(lambda v: f"{v:+.2f}")
                base = alt.Chart(factors).encode(
                    y=alt.Y("Factor:N", sort=list(factors["Factor"]), title=None,
                            axis=alt.Axis(labelLimit=420, labelFontSize=13)),
                    x=alt.X("Contribution:Q", title=f"Contribution to the score (SHAP) — starts from "
                                                    f"{prediction['base_score']:.2f}, the score of an average pair",
                            axis=alt.Axis(format="+.2f")),
                )
                bars = base.mark_bar(size=22, cornerRadius=3).encode(
                    color=alt.condition("datum.Contribution > 0", alt.value("#d64545"), alt.value("#4a9a5c")),
                    tooltip=["Factor", alt.Tooltip("Contribution:Q", format="+.3f")],
                )
                labels_up = base.mark_text(align="left", dx=5, fontSize=12, fontWeight="bold").encode(
                    text="Label:N").transform_filter("datum.Contribution >= 0")
                labels_down = base.mark_text(align="right", dx=-5, fontSize=12, fontWeight="bold").encode(
                    text="Label:N").transform_filter("datum.Contribution < 0")
                rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#888").encode(x="x:Q")
                chart = (bars + labels_up + labels_down + rule).properties(height=max(140, 48 * len(factors)))
                st.altair_chart(chart, use_container_width=True)
                st.caption(f"{prediction['base_score']:.2f} (average pair) + the bars = "
                           f"{prediction['score']:.2f}. Each factor compares this signal with the average training "
                           "pair (avg): red factors raised the score, green factors lowered it. 0 = no effect.")
            st.caption(f"Sources: {stats['cases']:,} openFDA FAERS reports (fetched {data['fetched_at'][:10]}); "
                       "PRR, ROR, IC and trend computed from these reports; see sections 3 and 4.")

            st.markdown("**Was this explanation useful?**")
            st.feedback("thumbs", key=f"feedback_widget_{signal_id}", on_change=save_feedback, args=(signal_id,))
            given = st.session_state.feedback.get(signal_id)
            if given:
                if not given["useful"]:
                    given["comment"] = st.text_input("What was wrong? (optional)", value=given["comment"],
                                                     key=f"feedback_comment_{signal_id}")
                st.caption(f"Feedback recorded: {'👍 useful' if given['useful'] else '👎 not useful'}. Thank you.")

    # weighted priority: why this signal is where it is in the expert's ranking
    with st.container(border=True):
        st.markdown("**Weighted priority — why is it ranked here?**")
        comps, weighted, novelty_result = weighted_priority(signal_id)
        if weighted["score"] is None:
            st.warning("No weighted component is available (all weights 0 or no data).")
        else:
            rank_text = None
            if all(sid in ai_results for sid in all_ids):     # rank only against a fully scored list
                ranking = priority.rank([(sid, weighted_priority(sid)[0]) for sid in all_ids], current_weights())
                position = [sid for sid, _ in ranking].index(signal_id) + 1
                rank_text = f"rank {position} of {len(all_ids)}"
            w1, w2 = st.columns([1, 3])
            w1.metric("Weighted priority", f"{weighted['score']:.2f}", rank_text, delta_color="off")
            total = sum(current_weights()[k] for k in weighted["used"])
            parts = pd.DataFrame([{
                "Component": priority.COMPONENT_NAMES[k],
                "Value (0–1)": comps[k],
                "Weight": current_weights()[k] / total,
                "Contribution": weighted["contributions"][k],
            } for k in weighted["used"]])
            bars = alt.Chart(parts).mark_bar(size=22, cornerRadius=3, color="#2b6cb0").encode(
                y=alt.Y("Component:N", sort=list(parts["Component"]), title=None,
                        axis=alt.Axis(labelLimit=300, labelFontSize=13)),
                x=alt.X("Contribution:Q", title="Contribution to the weighted priority (weight × value)",
                        scale=alt.Scale(domain=[0, 1])),
                tooltip=["Component", alt.Tooltip("Value (0–1):Q", format=".2f"),
                         alt.Tooltip("Weight:Q", format=".0%"), alt.Tooltip("Contribution:Q", format=".3f")])
            text = bars.mark_text(align="left", dx=5, fontSize=12, fontWeight="bold", color="#444").encode(
                text=alt.Text("Contribution:Q", format=".2f"))
            w2.altair_chart((bars + text).properties(height=max(120, 40 * len(parts))), use_container_width=True)
            st.dataframe(parts.style.format({"Value (0–1)": "{:.2f}", "Weight": "{:.0%}", "Contribution": "{:.3f}"}),
                         hide_index=True, width="stretch")
            st.caption("The contributions add up to the weighted priority. Change the weights in the sidebar "
                       "(⚖️ Weighted priority); the AI band above does not change.")
        if weighted["missing"]:
            st.info("Not available, left out (the other weights are rescaled): "
                    + ", ".join(priority.COMPONENT_NAMES[k] for k in weighted["missing"]) + ".")
        if novelty_result and novelty_result.get("on_label"):
            st.caption(f"In the FDA label ({novelty_result.get('section') or 'label'}): "
                       f"“…{novelty_result.get('snippet') or ''}…”")
        elif novelty_result and novelty_result.get("on_label") is False:
            st.caption("🆕 Not found in the drug's FDA label (boxed warning, warnings, adverse reactions).")

    # expert decision: the human has the last word
    with st.container(border=True):
        st.markdown("**Your assessment** — the AI suggests, you decide.")
        current, source = final_priority(signal_id)
        if source == "Expert":
            ai_label = ai_prediction(signal_id)["label"] if ai_prediction(signal_id) else "unavailable"
            note = overrides[signal_id]["note"]
            st.success(f"You set the priority to **{current}** (AI suggestion: {ai_label})."
                       + (f" Note: {note}" if note else ""))
            st.button("↩ Undo my change", key=f"undo_{signal_id}", on_click=undo_override, args=(signal_id,))
        with st.form(key=f"override_{signal_id}"):
            new_label = st.radio("Priority", PRIORITIES, horizontal=True,
                                 index=PRIORITIES.index(current) if current in PRIORITIES else 1)
            new_note = st.text_area("Reason (optional)", placeholder="e.g. already assessed by PRAC in 2024")
            if st.form_submit_button("Save my priority"):
                save_override(signal_id, new_label, new_note)
                st.rerun()

    # 3. temporal evolution
    st.subheader("3. Temporal evolution of the reports")
    monthly = pd.DataFrame(list(signal["monthly"].items()), columns=["Month", "Reports"])
    monthly["Month"] = pd.to_datetime(monthly["Month"])
    line = alt.Chart(monthly).mark_area(line=True, opacity=0.3).encode(
        x=alt.X("Month:T", title=None), y=alt.Y("Reports:Q", title="Reports per month"),
        tooltip=[alt.Tooltip("Month:T", format="%Y-%m"), "Reports:Q"],
    ).properties(height=260)
    st.altair_chart(line, use_container_width=True)

    # 4. statistics + demographics
    left, right = st.columns([3, 2])
    with left:
        st.subheader("4. Statistical indicators")
        st.dataframe(pd.DataFrame([
            ["Cases with drug and event (a)", f"{signal['a']:,}"],
            ["Drug, other events (b)", f"{signal['b']:,}"],
            ["Event, other drugs (c)", f"{signal['c']:,}"],
            ["Other drugs, other events (d)", f"{signal['d']:,}"],
            ["PRR [95% CI]", f"{stats['prr']:.2f} [{stats['prr_lo']:.2f} – {stats['prr_hi']:.2f}]"],
            ["ROR [95% CI]", f"{stats['ror']:.2f} [{stats['ror_lo']:.2f} – {stats['ror_hi']:.2f}]"],
            ["Information Component (IC)", f"{stats['ic']:.2f}"],
            ["χ² (Yates)", f"{stats['chi2']:,.1f}"],
            ["Classic rule (PRR≥2, χ²≥4, n≥3)", "signal" if stats["evans_signal"] else "no signal"],
            ["Serious reports", f"{stats['serious_pct']:.1f}%"],
            ["Reports with death outcome", f"{stats['death_pct']:.1f}%"],
            ["Countries reporting the pair", f"{signal['n_countries']}" if "n_countries" in signal else "n/a"],
            ["Patients under 40 (of known age)",
             f"{100 * signal['age_under40'] / signal['age_known']:.0f}% of {signal['age_known']:,}"
             if signal.get("age_known") else "unknown"],
        ], columns=["Indicator", "Value"]), hide_index=True, width="stretch")
    with right:
        st.subheader("Patient sex")
        sex = pd.DataFrame(list(signal["sex"].items()), columns=["Sex", "Reports"])
        pie = alt.Chart(sex).mark_arc(innerRadius=50).encode(
            theta="Reports:Q", color=alt.Color("Sex:N", legend=alt.Legend(orient="bottom")),
            tooltip=["Sex", "Reports"],
        ).properties(height=260)
        st.altair_chart(pie, use_container_width=True)

    # 5. example cases
    st.subheader("5. Representative cases (most recent)")
    cases = pd.DataFrame([{
        "Report ID": c["report_id"],
        "Received": datetime.strptime(c["received"], "%Y%m%d").date() if c["received"] else None,
        "Country": c["country"],
        "Sex": c["sex"],
        "Age": f"{c['age']} {_age_unit(c['age_unit'])}" if c["age"] else "?",
        "Serious": "yes" if c["serious"] else "no",
        "Death": "yes" if c["death"] else "no",
        "Drugs (as reported)": ", ".join(dict.fromkeys(filter(None, c["drugs_as_reported"]))),
        "Reactions": ", ".join(c["reactions"]),
    } for c in signal["examples"]])
    st.dataframe(cases, hide_index=True, width="stretch")

    # 6. recommendations
    st.subheader("6. Recommended next steps")
    prediction = ai_prediction(signal_id)
    if prediction:
        for rec in prediction["recommendations"]:
            st.markdown(f"- {rec}")
        st.caption(AI_DISCLAIMER)
    else:
        st.warning("Recommendations are generated by the AI model and are not available right now.")

    comps, weighted, novelty_result = weighted_priority(signal_id)
    st.download_button("⬇ Download Signal Packet (JSON)", file_name=f"signal_packet_{signal_id}.json",
                       mime="application/json",
                       data=json.dumps({"signal": f"{signal['drug']} - {signal['event']}",
                                        "description": description(signal, stats).replace("**", ""),
                                        "ai_prediction": prediction,
                                        "weighted_priority": {**weighted, "components": comps,
                                                              "weights": current_weights(),
                                                              "novelty": novelty_result},
                                        "expert_priority": overrides.get(signal_id),
                                        "feedback": st.session_state.feedback.get(signal_id),
                                        "statistics": stats,
                                        "monthly_reports": signal["monthly"],
                                        "example_cases": signal["examples"]}, indent=2, default=str))


def _age_unit(code):
    return {"800": "decades", "801": "years", "802": "months", "803": "weeks",
            "804": "days", "805": "hours"}.get(code, "")


# ---------------------------------------------------------------- page 4
@st.cache_resource(show_spinner="Training the Stage 2 models on the train split…")
def comparison_results():
    import model_comparison
    return model_comparison.run()


def comparison_stage2():
    import model_comparison

    st.subheader("Stage 2 — small data: 200 OMOP pairs, 40 test pairs")
    st.caption("Each model is retrained with the hyperparameters chosen on the validation split in its "
               "notebook (`stage2/`), then evaluated on the same **40 test pairs** of the OMOP reference set "
               "(20 real signals, 20 not). The classic baselines are computed on the same pairs.")
    metrics, scores, test_pairs = comparison_results()
    models = list(model_comparison.MODELS)

    best = metrics.loc[models, "roc_auc"].idxmax()
    gain = metrics.loc[best, "roc_auc"] - metrics.loc[model_comparison.BASELINES, "roc_auc"].max()
    c1, c2, c3 = st.columns(3)
    c1.metric("Best model (ROC-AUC)", best.split(" (")[0], f"{gain:+.3f} vs best baseline")
    c2.metric("Its F1 / recall", f"{metrics.loc[best, 'f1']:.2f} / {metrics.loc[best, 'recall']:.2f}")
    c3.metric("Real signals in its top 10", f"{int(metrics.loc[best, 'precision@10'] * 10)} / 10")

    st.subheader("1. Metrics on the test set")
    shown = metrics.rename(columns={"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1"})
    numeric = ["precision", "recall", "F1", "ROC-AUC", "PR-AUC", "precision@10"]
    st.dataframe(shown.style.format({c: "{:.3f}" for c in numeric}, subset=numeric)
                 .highlight_max(subset=numeric, color="#2e7d3240"),
                 width="stretch")
    st.caption("Precision, recall and F1 use the decision *score ≥ 0.5* (Evans: its own yes/no rule; "
               "ROR: ROR ≥ 2). ROC-AUC, PR-AUC and precision@10 only use the ranking. "
               "With 40 pairs, one pair more or less changes recall by 0.05 — read small differences with care.")

    long = shown[["F1", "ROC-AUC", "PR-AUC", "precision@10"]].reset_index(names="model").melt(
        "model", var_name="metric", value_name="value")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("model:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", sort=list(shown.index), legend=alt.Legend(orient="bottom", columns=2)),
        column=alt.Column("metric:N", title=None),
        tooltip=["model", "metric", alt.Tooltip("value:Q", format=".3f")],
    ).properties(width=150, height=220))

    left, right = st.columns(2)
    with left:
        st.subheader("2. ROC curves")
        roc = model_comparison.roc_points(test_pairs["label"], scores)
        diagonal = alt.Chart(pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1]})).mark_line(
            strokeDash=[4, 4], color="gray").encode(x="FPR", y="TPR")
        st.altair_chart(diagonal + alt.Chart(roc).mark_line(interpolate="step-after").encode(
            x=alt.X("FPR:Q", title="False alarm rate (FPR)"),
            y=alt.Y("TPR:Q", title="Real signals found (recall)"),
            color=alt.Color("model:N", sort=list(shown.index), legend=alt.Legend(orient="bottom", columns=1)),
        ).properties(height=340), use_container_width=True)
    with right:
        st.subheader("3. Confusion matrix")
        chosen = st.selectbox("Model", list(shown.index), index=list(shown.index).index(best), key="s2_model")
        m = metrics.loc[chosen]
        st.dataframe(pd.DataFrame([[int(m.tp), int(m.fn)], [int(m.fp), int(m.tn)]],
                                  index=["Real signal (1)", "Not a signal (0)"],
                                  columns=["Predicted: signal", "Predicted: not"]), width="stretch")
        st.markdown(f"- **{int(m.tp)}** real signals found, **{int(m.fn)}** missed  \n"
                    f"- **{int(m.fp)}** false alarms, **{int(m.tn)}** correctly rejected")

    st.subheader("4. Predictions per test pair")
    table = test_pairs[["drug", "outcome", "label", "a", "prr", "ror"]].copy()
    for name in models:
        table[name.split(" (")[0]] = scores[name]
    decided = model_comparison.decision(chosen, test_pairs, scores[chosen])
    table[f"Result ({chosen.split(' (')[0]})"] = np.select(
        [(table.label == 1) & (decided == 1), (table.label == 0) & (decided == 0), table.label == 1],
        ["✅ signal found", "✅ correctly rejected", "❌ signal missed"], "❌ false alarm")
    only_errors = st.toggle("Show only the mistakes of the selected model", key="only_errors")
    if only_errors:
        table = table[table.iloc[:, -1].str.startswith("❌")]
    st.dataframe(table.round(3), width="stretch", hide_index=True)
    st.caption("`label` = OMOP expert label (1 = real reaction). Model columns = predicted probability "
               "that the pair is a real signal.")


@st.cache_resource(show_spinner="Training the Stage 3 models on the train split…")
def comparison_results_stage3():
    import model_comparison_stage3
    return model_comparison_stage3.run(), model_comparison_stage3.load_precomputed()


def comparison_stage3():
    import model_comparison
    import model_comparison_stage3 as stage3

    st.subheader("Stage 3 — full data: 399 OMOP pairs, 80 test pairs + EU-ADR external test")
    st.caption("Each model is retrained with the hyperparameters chosen on the validation split in its notebook "
               "(`stage3/`) on the **239 train pairs**, then evaluated on the same test pairs as the classic baselines. "
               "The data keeps the natural share of real signals (41%), the decision threshold is the team's common "
               f"**{stage3.THRESHOLD}**, and every metric has a **95% confidence interval** (bootstrap, 1000 resamples). "
               "**EU-ADR** is a second reference set, never used for training: 86 pairs, 54 of them on 6 outcomes "
               "the models never saw.")
    results, precomputed = comparison_results_stage3()
    if precomputed is None:
        st.error("`data/stage3_results.json` is missing — run `python model_comparison_stage3.py` "
                 "(a few minutes) to compute the confidence intervals and the paired tests.")
        return

    labels = stage3.TEST_SETS
    key = st.radio("Test set", list(labels), format_func=labels.get, horizontal=True, key="s3_set")
    pairs, scores = results[key]
    stats, paired = precomputed[key]["metrics"], precomputed[key]["paired"]
    models, methods = list(stage3.MODELS), list(scores)
    short = lambda name: name.split(" (")[0]

    def test(a, b):
        return paired.get(f"{a} vs {b}")

    best = max(models, key=lambda m: stats[m]["roc_auc"][0])
    value, low, high = stats[best]["roc_auc"]
    vs_ror = test(best, stage3.BASELINES[1])
    between = [test(a, b) for i, a in enumerate(models) for b in models[i + 1:]]
    c1, c2, c3 = st.columns(3)
    c1.metric("Highest ROC-AUC", short(best), f"{value:.3f}  [{low:.2f}–{high:.2f}]", delta_color="off")
    c2.metric(f"Is {short(best)} clearly above the ROR ranking?", "Yes" if vs_ror["clear_difference"] else "No",
              f"{vs_ror['difference']:+.3f}  [{vs_ror['ci_low']:+.3f}, {vs_ror['ci_high']:+.3f}]", delta_color="off")
    c3.metric("Do the three models differ from each other?",
              "Yes" if any(t["clear_difference"] for t in between) else "No",
              "largest gap {:.3f}".format(max(abs(t["difference"]) for t in between)), delta_color="off")

    st.subheader("1. Metrics with 95% confidence intervals")
    columns = {"precision": "precision", "recall": "recall", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
               "precision@10": "precision@10"}
    table = pd.DataFrame({name: {columns[m]: "{:.3f}  [{:.2f}–{:.2f}]".format(*stats[name][m]) for m in columns}
                          for name in methods}).T
    best_cells = pd.DataFrame("", index=table.index, columns=table.columns)
    for m, column in columns.items():
        best_cells.loc[max(methods, key=lambda name: stats[name][m][0]), column] = "background-color: #2e7d3240"
    st.dataframe(table.style.apply(lambda _: best_cells, axis=None), width="stretch")
    st.caption(f"Precision, recall and F1 use the decision *score ≥ {stage3.THRESHOLD}* (Evans: its own yes/no rule; "
               "ROR: ROR ≥ 2). ROC-AUC, PR-AUC and precision@10 only use the ranking. Green = highest value, "
               "but **the intervals overlap**: read the paired tests below before calling a winner.")

    auc = pd.DataFrame([{"test set": labels[k], "method": short(name), "ROC-AUC": v[0], "low": v[1], "high": v[2]}
                        for k in labels for name, m in precomputed[k]["metrics"].items() for v in [m["roc_auc"]]])
    order = [short(name) for name in methods]
    base = alt.Chart(auc).encode(
        y=alt.Y("method:N", sort=order, title=None),
        color=alt.Color("method:N", sort=order, legend=None))
    whiskers = base.mark_rule(strokeWidth=2).encode(
        x=alt.X("low:Q", title="ROC-AUC (95% confidence interval)", scale=alt.Scale(domain=[0.5, 1.0])), x2="high:Q")
    points = base.mark_point(filled=True, size=90).encode(
        x="ROC-AUC:Q", tooltip=["test set", "method", alt.Tooltip("ROC-AUC:Q", format=".3f"),
                                alt.Tooltip("low:Q", format=".2f"), alt.Tooltip("high:Q", format=".2f")])
    st.altair_chart(alt.layer(whiskers, points).properties(width=300, height=150).facet(
        column=alt.Column("test set:N", sort=list(labels.values()), title=None)))

    st.subheader("2. Are the differences real? (paired bootstrap on ROC-AUC)")
    tests = pd.DataFrame([{
        "comparison": f"{short(t['a'])}  −  {short(t['b'])}", "difference": t["difference"],
        "95% interval": f"[{t['ci_low']:+.3f}, {t['ci_high']:+.3f}]",
        "first is better in": f"{t['a_better_share']:.0%} of resamples",
        "clear difference": "✅ yes" if t["clear_difference"] else "— no",
    } for t in paired.values()])
    st.dataframe(tests.style.format({"difference": "{:+.3f}"}), width="stretch", hide_index=True)
    st.caption("Both methods are evaluated on the same resampled pairs, 1000 times. If the interval of the "
               "difference contains 0, the difference is **not statistically clear** — with 54–86 test pairs "
               "only differences of about 0.05–0.10 can be detected.")

    left, right = st.columns(2)
    with left:
        st.subheader("3. ROC curves")
        roc = model_comparison.roc_points(pairs["label"], scores)
        diagonal = alt.Chart(pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1]})).mark_line(
            strokeDash=[4, 4], color="gray").encode(x="FPR", y="TPR")
        st.altair_chart(diagonal + alt.Chart(roc).mark_line(interpolate="step-after").encode(
            x=alt.X("FPR:Q", title="False alarm rate (FPR)"),
            y=alt.Y("TPR:Q", title="Real signals found (recall)"),
            color=alt.Color("model:N", sort=methods, legend=alt.Legend(orient="bottom", columns=1)),
        ).properties(height=340), use_container_width=True)
    with right:
        st.subheader("4. Confusion matrix")
        chosen = st.selectbox("Model", methods, index=methods.index(best), key="s3_model")
        m = stage3.confusion(chosen, pairs, scores[chosen])
        st.dataframe(pd.DataFrame([[m["tp"], m["fn"]], [m["fp"], m["tn"]]],
                                  index=["Real signal (1)", "Not a signal (0)"],
                                  columns=["Predicted: signal", "Predicted: not"]), width="stretch")
        st.markdown(f"- **{m['tp']}** real signals found, **{m['fn']}** missed  \n"
                    f"- **{m['fp']}** false alarms, **{m['tn']}** correctly rejected")

    st.subheader("5. Predictions per test pair")
    per_pair = pairs[["drug", "outcome", "label", "a", "prr", "ror"]].copy()
    for name in models:
        per_pair[short(name)] = scores[name]
    decided = stage3.decision(chosen, pairs, scores[chosen])
    per_pair[f"Result ({short(chosen)})"] = np.select(
        [(per_pair.label == 1) & (decided == 1), (per_pair.label == 0) & (decided == 0), per_pair.label == 1],
        ["✅ signal found", "✅ correctly rejected", "❌ signal missed"], "❌ false alarm")
    if st.toggle("Show only the mistakes of the selected model", key="s3_only_errors"):
        per_pair = per_pair[per_pair.iloc[:, -1].str.startswith("❌")]
    st.dataframe(per_pair.round(3), width="stretch", hide_index=True)
    st.caption("`label` = expert label of the reference set (1 = real reaction). Model columns = predicted "
               "probability that the pair is a real signal.")


def comparison_stage4():
    import model_comparison
    import model_comparison_stage4 as stage4

    st.subheader("Stage 4 — final comparison: 7 models, 16 features, 166 test pairs")
    st.caption("The final model of every team member (`stage4/` notebooks) is retrained on the **239 train pairs** "
               "with the 16 Stage 4 features and evaluated on the OMOP test split, the EU-ADR external test and "
               "both together (**166 pairs never used for training or tuning**). Threshold "
               f"**{stage4.THRESHOLD}**, 95% confidence intervals and paired tests by bootstrap (1000 resamples). "
               "The model of the app is chosen with a rule fixed in advance: **the simplest model is kept unless a "
               "more complex one is significantly better** on ROC-AUC on the 166 pairs. "
               "In Stage 5 the app uses this logistic regression **without the 4 volume features** (reports, "
               "countries, χ², reports of the drug): −0.010 ROC-AUC on the 166 pairs, 95% CI [−0.054, +0.036], "
               "so the same quality, and it no longer confuses a widely used drug with a real signal.")
    results = stage4.load_precomputed()
    if results is None:
        st.error("`data/stage4_results.json` is missing — run `python model_comparison_stage4.py` "
                 "(a few minutes) to compute it.")
        return

    labels = stage4.TEST_SETS
    key = st.radio("Test set", list(labels), format_func=labels.get, horizontal=True, key="s4_set")
    part = results[key]
    stats, paired, models = part["metrics"], part["paired"], results["models"]
    methods = list(stats)
    chosen = results["chosen"]

    def test(a, b):
        t = paired.get(f"{a} vs {b}")
        if t is None:                         # stored the other way round: flip it
            t = paired[f"{b} vs {a}"]
            t = {**t, "a": a, "b": b, "difference": -t["difference"], "ci_low": -t["ci_high"],
                 "ci_high": -t["ci_low"], "a_better_share": 1 - t["a_better_share"]}
        return t

    best = max(models, key=lambda m: stats[m]["roc_auc"][0])
    vs_ror = test(chosen, stage4.BASELINES[1])
    c1, c2, c3 = st.columns(3)
    c1.metric("Model chosen for the app", chosen, "{:.3f}  [{:.2f}–{:.2f}] ROC-AUC".format(*stats[chosen]["roc_auc"]),
              delta_color="off")
    if best == chosen:
        c2.metric("Highest ROC-AUC", best, "the chosen model", delta_color="off")
    else:
        gap = test(best, chosen)
        c2.metric(f"Highest ROC-AUC: {best}", "significant" if gap["clear_difference"] else "not significant",
                  f"{gap['difference']:+.3f}  [{gap['ci_low']:+.3f}, {gap['ci_high']:+.3f}] vs {chosen}",
                  delta_color="off")
    c3.metric(f"{chosen} vs ROR ranking", "Yes" if vs_ror["clear_difference"] else "No",
              f"{vs_ror['difference']:+.3f}  [{vs_ror['ci_low']:+.3f}, {vs_ror['ci_high']:+.3f}]", delta_color="off")

    st.subheader("1. Performance — metrics with 95% confidence intervals")
    columns = {"precision": "precision", "recall": "recall", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
               "precision@10": "precision@10"}
    table = pd.DataFrame({name: {columns[m]: "{:.3f}  [{:.2f}–{:.2f}]".format(*stats[name][m]) for m in columns}
                          for name in methods}).T
    best_cells = pd.DataFrame("", index=table.index, columns=table.columns)
    for m, column in columns.items():
        best_cells.loc[max(methods, key=lambda name: stats[name][m][0]), column] = "background-color: #2e7d3240"
    st.dataframe(table.style.apply(lambda _: best_cells, axis=None), width="stretch")
    st.caption(f"Precision, recall and F1 at score ≥ {stage4.THRESHOLD} (Evans: its own rule; ROR: ROR ≥ 2). "
               "Green = highest value; the intervals overlap, so read the paired tests below.")

    auc = pd.DataFrame([{"method": name, "ROC-AUC": v[0], "low": v[1], "high": v[2],
                         "kind": "baseline" if name in stage4.BASELINES else
                         ("chosen" if name == chosen else "model")}
                        for name, m in stats.items() for v in [m["roc_auc"]]])
    base = alt.Chart(auc).encode(y=alt.Y("method:N", sort=methods, title=None, axis=alt.Axis(labelLimit=300)),
                                 color=alt.Color("kind:N", scale=alt.Scale(domain=["chosen", "model", "baseline"],
                                                 range=["#d64545", "#2b6cb0", "#999999"]), title=None))
    whiskers = base.mark_rule(strokeWidth=2).encode(
        x=alt.X("low:Q", title="ROC-AUC (95% confidence interval)", scale=alt.Scale(domain=[0.5, 1.0])), x2="high:Q")
    points = base.mark_point(filled=True, size=90).encode(
        x="ROC-AUC:Q", tooltip=["method", alt.Tooltip("ROC-AUC:Q", format=".3f"),
                                alt.Tooltip("low:Q", format=".2f"), alt.Tooltip("high:Q", format=".2f")])
    st.altair_chart(alt.layer(whiskers, points).properties(height=300), use_container_width=True)

    st.subheader("2. Are the differences real? (paired bootstrap on ROC-AUC)")
    against = st.selectbox("Compare every method with", methods, index=methods.index(chosen), key="s4_against")
    tests = pd.DataFrame([{
        "method": name, "difference vs " + against: t["difference"],
        "95% interval": f"[{t['ci_low']:+.3f}, {t['ci_high']:+.3f}]",
        "better in": f"{t['a_better_share']:.0%} of resamples",
        "clear difference": "✅ yes" if t["clear_difference"] else "— no",
    } for name in methods if name != against for t in [test(name, against)]])
    st.dataframe(tests.style.format({"difference vs " + against: "{:+.3f}"}), width="stretch", hide_index=True)
    st.caption("If the interval contains 0 the difference is not statistically clear. On the 166 pairs no team "
               "model is significantly better than another; all are significantly better than the Evans rule.")

    st.subheader("3. Size, speed and explainability")
    cost = pd.DataFrame(results["cost"]).T.loc[models]
    cost = cost.rename(columns={"author": "author", "size_kb": "size (KB)", "train_ms": "training (ms)",
                                "used_features": "features used", "shap": "SHAP explanation"})
    st.dataframe(cost[["author", "size (KB)", "training (ms)", "features used", "SHAP explanation"]].style.format(
        {"size (KB)": "{:,.1f}", "training (ms)": "{:,.0f}"}), width="stretch")
    st.caption("Measured on this computer when the results file was written. Fewer features = fewer openFDA queries "
               "per pair; an exact SHAP explanation is what the Signal Packet shows.")

    left, right = st.columns(2)
    scores = {name: np.asarray(v) for name, v in part["scores"].items()}
    pairs = pd.DataFrame(part["table"]).assign(evans_signal=scores[stage4.BASELINES[0]].astype(int))
    with left:
        st.subheader("4. ROC curves")
        shown = st.multiselect("Methods", methods, default=list(dict.fromkeys([chosen, best] + stage4.BASELINES)),
                               key="s4_roc")
        roc = model_comparison.roc_points(pairs["label"], {n: scores[n] for n in shown})
        diagonal = alt.Chart(pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1]})).mark_line(
            strokeDash=[4, 4], color="gray").encode(x="FPR", y="TPR")
        st.altair_chart(diagonal + alt.Chart(roc).mark_line(interpolate="step-after").encode(
            x=alt.X("FPR:Q", title="False alarm rate (FPR)"),
            y=alt.Y("TPR:Q", title="Real signals found (recall)"),
            color=alt.Color("model:N", sort=shown, legend=alt.Legend(orient="bottom", columns=1)),
        ).properties(height=340), use_container_width=True)
    with right:
        st.subheader("5. Confusion matrix")
        picked = st.selectbox("Model", methods, index=methods.index(chosen), key="s4_model")
        decided = stage4.decision(picked, pairs, scores[picked])
        y = pairs["label"].to_numpy()
        tp, fn = int(((y == 1) & (decided == 1)).sum()), int(((y == 1) & (decided == 0)).sum())
        fp, tn = int(((y == 0) & (decided == 1)).sum()), int(((y == 0) & (decided == 0)).sum())
        st.dataframe(pd.DataFrame([[tp, fn], [fp, tn]], index=["Real signal (1)", "Not a signal (0)"],
                                  columns=["Predicted: signal", "Predicted: not"]), width="stretch")
        st.markdown(f"- **{tp}** real signals found, **{fn}** missed  \n"
                    f"- **{fp}** false alarms, **{tn}** correctly rejected")


def page_model_comparison():
    st.header("Model comparison — which model finds real signals best?")
    tab4, tab3, tab2 = st.tabs(["Stage 4 — final comparison, model of the app",
                                "Stage 3 — full dataset, confidence intervals, EU-ADR",
                                "Stage 2 — small data (first results)"])
    with tab4:
        comparison_stage4()
    with tab3:
        comparison_stage3()
    with tab2:
        comparison_stage2()


{PAGES[0]: page_data_sources, PAGES[1]: page_triage, PAGES[2]: page_packet,
 PAGES[3]: page_model_comparison}[st.session_state.page]()
