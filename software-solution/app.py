"""
Pharmacovigilance Signal Triage Copilot - Stage 1 MVP (basic flow).

Flow:  1. Data sources  ->  2. Signal triage (prioritized list)  ->  3. Signal Packet (details)

The statistics are computed from real openFDA FAERS data (data/signals_faers.json).
The AI priority score and explanation are hard-coded for now (see mock_model.py).

Run:  python -m streamlit run app.py
"""

import json
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import mock_model
import signal_stats

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "signals_faers.json"
PAGES = ["1. Data sources", "2. Signal triage", "3. Signal Packet"]
PRIORITY_COLORS = {"High": "#d64545", "Medium": "#e0a030", "Low": "#4a9a5c"}

st.set_page_config(page_title="PV Signal Triage Copilot", page_icon="💊", layout="wide")


@st.cache_data
def load_signals():
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    rows = []
    for signal in data["signals"]:
        stats = signal_stats.compute_all(signal)
        prediction = mock_model.predict(signal, stats)
        rows.append({"signal": signal, "stats": stats, "prediction": prediction})
    rows.sort(key=lambda r: r["prediction"]["score"], reverse=True)
    return data, rows


def title(signal):
    return f"{signal['drug'].capitalize()} — {signal['event'].capitalize()}"


def open_packet(signal_id):
    st.session_state.selected_signal = signal_id
    st.session_state.page = PAGES[2]


# ---------------------------------------------------------------- sidebar
data, rows = load_signals()
by_id = {r["signal"]["id"]: r for r in rows}
st.session_state.setdefault("page", PAGES[0])
st.session_state.setdefault("selected_signal", rows[0]["signal"]["id"])

with st.sidebar:
    st.title("💊 PV Signal Triage Copilot")
    st.radio("Navigation", PAGES, key="page")
    st.divider()
    st.caption(f"Data: openFDA FAERS, fetched {data['fetched_at'][:10]}")
    st.caption(f"AI model: {rows[0]['prediction']['model']}")
    st.warning("MVP: the AI scores and explanations are hard-coded. "
               "The statistics are computed from real FAERS data.", icon="⚠️")


# ---------------------------------------------------------------- page 1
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

    st.subheader("Why the data needs cleaning: drug names as reported")
    st.write(
        "The same active ingredient appears under brand names, salts, typos or combinations. "
        "The copilot groups them using the FDA-normalized generic name (later: RxNorm)."
    )
    names = []
    for r in rows:
        for case in r["signal"]["examples"]:
            for raw in dict.fromkeys(case["drugs_as_reported"]):
                names.append({"Raw name in report": raw, "Report ID": case["report_id"],
                              "Normalized ingredient (if matched)": r["signal"]["drug"]
                              if r["signal"]["drug"].upper() in (raw or "").upper()
                              or raw in _brand_names(r["signal"]["drug"]) else "—"})
    st.dataframe(pd.DataFrame(names).drop_duplicates("Raw name in report").head(25),
                 hide_index=True, width="stretch")

    st.subheader("Pipeline")
    st.markdown(
        "1. **Collect** reports from openFDA FAERS  \n"
        "2. **Normalize** drug names (RxNorm) and reactions (MedDRA), **deduplicate** cases  \n"
        "3. **Compute** disproportionality indicators (PRR, ROR, IC, χ²) and temporal trends  \n"
        "4. **AI model** estimates the priority score + explanation (hard-coded in this MVP)  \n"
        "5. **Signal Packet** is generated for the safety expert"
    )
    st.button("Go to the signal triage list →", on_click=lambda: st.session_state.update(page=PAGES[1]))


BRAND_NAMES = {
    "atorvastatin": {"LIPITOR", "TORVAST", "SORTIS", "CADUET"},
    "levofloxacin": {"LEVAQUIN", "TAVANIC", "CRAVIT"},
    "semaglutide": {"OZEMPIC", "WEGOVY", "RYBELSUS"},
    "montelukast": {"SINGULAIR"},
    "pioglitazone": {"ACTOS", "ACTOPLUS MET", "DUETACT", "COMPETACT"},
    "metformin": {"GLUCOPHAGE", "JANUMET", "GLUCOVANCE", "SYNJARDY", "XIGDUO"},
}


def _brand_names(drug):
    return BRAND_NAMES.get(drug, set())


# ---------------------------------------------------------------- page 2
def page_triage():
    st.header("Signal triage — which drug-event pairs need attention now, and why?")
    col1, col2 = st.columns([2, 1])
    levels = col1.multiselect("Priority", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    min_score = col2.slider("Minimum AI score", 0.0, 1.0, 0.0, 0.05)

    visible = [r for r in rows if r["prediction"]["label"] in levels
               and r["prediction"]["score"] >= min_score]
    table = pd.DataFrame([{
        "Priority": r["prediction"]["label"],
        "AI score": r["prediction"]["score"],
        "Drug": r["signal"]["drug"].capitalize(),
        "Adverse event": r["signal"]["event"].capitalize(),
        "Cases": r["stats"]["cases"],
        "PRR": round(r["stats"]["prr"], 2),
        "ROR": round(r["stats"]["ror"], 2),
        "IC": round(r["stats"]["ic"], 2),
        "Serious %": round(r["stats"]["serious_pct"], 1),
        "Trend 12m": (f"{r['stats']['trend_12m']:+.0%}" if r["stats"]["trend_12m"] is not None else "n/a"),
        "Classic rule": "signal" if r["stats"]["evans_signal"] else "—",
    } for r in visible])

    if table.empty:
        st.info("No signal matches the filters.")
        return

    st.caption("Select a row to open its Signal Packet. Sorted by AI priority score.")
    event = st.dataframe(
        table.style.map(lambda v: f"color: {PRIORITY_COLORS[v]}; font-weight: bold", subset=["Priority"]),
        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        column_config={"AI score": st.column_config.ProgressColumn(
            "AI score", min_value=0, max_value=1, format="%.2f")},
    )
    if event.selection.rows:
        selected = visible[event.selection.rows[0]]
        st.button(f"Open Signal Packet: {title(selected['signal'])} →", type="primary",
                  on_click=open_packet, args=(selected["signal"]["id"],))

    with st.expander("How to read the indicators"):
        st.markdown(
            "- **PRR / ROR** — how many times more often the event is reported with this drug "
            "than with all other drugs (> 2 is usually considered a signal).  \n"
            "- **IC** — Information Component (Bayesian, used by WHO-UMC); > 0 means over-reporting.  \n"
            "- **Classic rule** — Evans criterion: PRR ≥ 2, χ² ≥ 4, at least 3 cases. "
            "This is the non-AI baseline the model must beat.  \n"
            "- **AI score** — estimated probability that the signal is clinically relevant and "
            "needs attention (hard-coded in the MVP)."
        )


# ---------------------------------------------------------------- page 3
def page_packet():
    options = [r["signal"]["id"] for r in rows]
    signal_id = st.selectbox("Signal", options, index=options.index(st.session_state.selected_signal),
                             format_func=lambda i: title(by_id[i]["signal"]))
    st.session_state.selected_signal = signal_id
    r = by_id[signal_id]
    signal, stats, pred = r["signal"], r["stats"], r["prediction"]

    st.header(f"Signal Packet: {title(signal)}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AI priority score", f"{pred['score']:.2f}", pred["label"],
              delta_color="inverse" if pred["label"] != "Low" else "normal")
    c2.metric("Cases (FAERS)", f"{stats['cases']:,}")
    c3.metric("PRR [95% CI]", f"{stats['prr']:.2f}", f"{stats['prr_lo']:.2f} – {stats['prr_hi']:.2f}",
              delta_color="off")
    c4.metric("Reports last 12 months", stats["reports_last_12m"],
              f"{stats['trend_12m']:+.0%} vs previous 12m" if stats["trend_12m"] is not None else None,
              delta_color="inverse")

    # 1. explanation
    st.subheader("Why this priority? (AI explanation)")
    st.info(pred["explanation"])
    if pred["factors"]:
        factors = pd.DataFrame(pred["factors"], columns=["Factor", "Contribution"])
        chart = alt.Chart(factors).mark_bar().encode(
            x=alt.X("Contribution:Q", title=f"Contribution to the score (base = {pred['base_score']:.2f})"),
            y=alt.Y("Factor:N", sort="-x", title=None),
            color=alt.condition("datum.Contribution > 0", alt.value("#d64545"), alt.value("#4a9a5c")),
            tooltip=["Factor", alt.Tooltip("Contribution:Q", format="+.2f")],
        ).properties(height=40 * len(factors) + 20)
        st.altair_chart(chart, use_container_width=True)

    # 2. temporal evolution
    st.subheader("Temporal evolution of the reports")
    monthly = pd.DataFrame(list(signal["monthly"].items()), columns=["Month", "Reports"])
    monthly["Month"] = pd.to_datetime(monthly["Month"])
    line = alt.Chart(monthly).mark_area(line=True, opacity=0.3).encode(
        x=alt.X("Month:T", title=None), y=alt.Y("Reports:Q", title="Reports per month"),
        tooltip=[alt.Tooltip("Month:T", format="%Y-%m"), "Reports:Q"],
    ).properties(height=260)
    st.altair_chart(line, use_container_width=True)

    # 3. statistics + demographics
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Statistical indicators")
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
        ], columns=["Indicator", "Value"]), hide_index=True, width="stretch")
    with right:
        st.subheader("Patient sex")
        sex = pd.DataFrame(list(signal["sex"].items()), columns=["Sex", "Reports"])
        pie = alt.Chart(sex).mark_arc(innerRadius=50).encode(
            theta="Reports:Q", color=alt.Color("Sex:N", legend=alt.Legend(orient="bottom")),
            tooltip=["Sex", "Reports"],
        ).properties(height=260)
        st.altair_chart(pie, use_container_width=True)

    # 4. example cases
    st.subheader("Representative cases (most recent)")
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

    # 5. recommendations
    st.subheader("Recommended next steps")
    for rec in pred["recommendations"]:
        st.markdown(f"- {rec}")

    st.download_button("⬇ Download Signal Packet (JSON)", file_name=f"signal_packet_{signal_id}.json",
                       mime="application/json",
                       data=json.dumps({"signal": f"{signal['drug']} - {signal['event']}",
                                        "prediction": pred, "statistics": stats,
                                        "monthly_reports": signal["monthly"],
                                        "example_cases": signal["examples"]}, indent=2, default=str))


def _age_unit(code):
    return {"800": "decades", "801": "years", "802": "months", "803": "weeks",
            "804": "days", "805": "hours"}.get(code, "")


{PAGES[0]: page_data_sources, PAGES[1]: page_triage, PAGES[2]: page_packet}[st.session_state.page]()
