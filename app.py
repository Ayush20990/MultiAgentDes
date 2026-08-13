"""DecisionVerse Streamlit dashboard.

Run with:  streamlit run app.py

The dashboard is a thin view over :func:`decisionverse.graph.run_decision` - all
scoring happens in the engine, so what is shown here is exactly what the CLI and
the JSON export contain.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SRC = Path(__file__).parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from decisionverse.agents import AGENT_COUNT, agent_roster  # noqa: E402
from decisionverse.config import get_settings  # noqa: E402
from decisionverse.graph import run_decision  # noqa: E402
from decisionverse.llm import get_llm  # noqa: E402
from decisionverse.scenarios import MODULE_LABELS, MODULES, SCENARIOS  # noqa: E402
from decisionverse.utils import money  # noqa: E402

st.set_page_config(page_title="DecisionVerse", page_icon="🧭", layout="wide")

# One accent per evaluation module, reused everywhere so a colour always means
# the same thing across charts.
MODULE_COLORS = {
    "financial": "#2E7D9A",
    "risk": "#C25B4E",
    "strategic": "#7B6CA6",
    "feasibility": "#5C8A5C",
}
RANK_COLORS = ["#2E7D9A", "#8FA9B8", "#B8BDC2", "#CBD0D4"]
PLOT_TEMPLATE = "plotly_white"


# --------------------------------------------------------------------------- #
# Sidebar - configuration
# --------------------------------------------------------------------------- #
def sidebar() -> dict:
    st.sidebar.title("🧭 DecisionVerse")
    st.sidebar.caption(f"{AGENT_COUNT} agents · 4 evaluation modules · 5-year projections")

    settings = get_settings()
    llm = get_llm()
    if llm.available:
        st.sidebar.success(f"Live mode — {settings.model}")
    else:
        st.sidebar.info(
            "Offline mode — every score below is still computed by the decision "
            "engine. Set `GROQ_API_KEY` in `.env` to enable LLM narration."
        )

    st.sidebar.divider()
    scenario_id = st.sidebar.selectbox(
        "Decision scenario",
        options=list(SCENARIOS.keys()),
        format_func=lambda sid: SCENARIOS[sid].title,
    )
    scenario = SCENARIOS[scenario_id]
    st.sidebar.caption(scenario.domain)

    st.sidebar.divider()
    st.sidebar.subheader("Evaluation weights")
    st.sidebar.caption("What matters most to you. Weights are normalised to 100%.")
    weights = {}
    for module in MODULES:
        weights[module] = st.sidebar.slider(
            MODULE_LABELS[module],
            0.0,
            1.0,
            float(scenario.module_weights.get(module, 0.25)),
            0.05,
            key=f"w_{scenario_id}_{module}",
        )
    total = sum(weights.values()) or 1.0
    st.sidebar.caption(
        " · ".join(f"{MODULE_LABELS[m].split()[0]} {weights[m] / total:.0%}" for m in MODULES)
    )

    st.sidebar.divider()
    st.sidebar.subheader("Financial assumptions")
    horizon = st.sidebar.slider("Projection horizon (years)", 3, 10, scenario.horizon_years)
    discount = st.sidebar.slider(
        "Discount rate", 0.0, 0.25, float(scenario.discount_rate), 0.01, format="%.2f"
    )

    run = st.sidebar.button("Run decision analysis", type="primary", use_container_width=True)

    with st.sidebar.expander("Agent roster"):
        for idx, agent in enumerate(agent_roster(), start=1):
            st.markdown(f"**{idx}. {agent['name']}** — {agent['role']}")

    return {
        "scenario": scenario,
        "weights": weights,
        "horizon": horizon,
        "discount": discount,
        "run": run,
    }


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def chart_ranking(report) -> go.Figure:
    """Stacked bars: each option's composite split by module contribution."""
    fig = go.Figure()
    options = [s["option_name"] for s in report.scores][::-1]
    for module in MODULES:
        values = []
        for score in report.scores[::-1]:
            contrib = next((c for c in score["contributions"] if c["module"] == module), None)
            values.append(contrib["contribution"] if contrib else 0.0)
        fig.add_bar(
            y=options,
            x=values,
            name=MODULE_LABELS[module],
            orientation="h",
            marker_color=MODULE_COLORS[module],
            hovertemplate="%{fullData.name}: %{x:.1f} pts<extra></extra>",
        )
    fig.update_layout(
        barmode="stack",
        template=PLOT_TEMPLATE,
        height=90 + 60 * len(options),
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Composite score (0-100)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def chart_radar(report) -> go.Figure:
    """Module profile per option — shows shape, not just total."""
    fig = go.Figure()
    labels = [MODULE_LABELS[m] for m in MODULES]
    for idx, score in enumerate(report.scores):
        values = []
        for module in MODULES:
            contrib = next((c for c in score["contributions"] if c["module"] == module), None)
            values.append(contrib["module_score"] if contrib else 0.0)
        fig.add_trace(
            go.Scatterpolar(
                r=values + values[:1],
                theta=labels + labels[:1],
                name=score["option_name"],
                fill="toself",
                opacity=0.45,
                line_color=RANK_COLORS[idx % len(RANK_COLORS)],
            )
        )
    fig.update_layout(
        template=PLOT_TEMPLATE,
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        height=420,
        margin=dict(l=40, r=40, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, x=0),
    )
    return fig


def chart_cashflow(report) -> go.Figure:
    """Cumulative discounted cash flow — the timeline simulation."""
    fig = go.Figure()
    for idx, score in enumerate(report.scores):
        proj = report.projections.get(score["option_id"])
        if not proj:
            continue
        rows = proj["rows"]
        fig.add_trace(
            go.Scatter(
                x=[r["year"] for r in rows],
                y=[r["cumulative_discounted"] for r in rows],
                name=score["option_name"],
                mode="lines+markers",
                line=dict(color=RANK_COLORS[idx % len(RANK_COLORS)], width=3 if idx == 0 else 2),
                hovertemplate="Year %{x}: %{y:,.0f}<extra>%{fullData.name}</extra>",
            )
        )
    fig.add_hline(y=0, line_dash="dot", line_color="#9aa0a6", annotation_text="break-even")
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=400,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Year",
        yaxis_title="Cumulative discounted cash flow",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def chart_attribution(report) -> go.Figure:
    """Waterfall of how the winner's composite score was assembled."""
    winner = report.winner
    contribs = winner["contributions"]
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["relative"] * len(contribs) + ["total"],
            x=[MODULE_LABELS[c["module"]] for c in contribs] + ["Composite"],
            y=[c["contribution"] for c in contribs] + [0],
            text=[f"{c['contribution']:.1f}" for c in contribs] + [f"{winner['composite']:.1f}"],
            textposition="outside",
            connector=dict(line=dict(color="#c8ccd0")),
            increasing=dict(marker_color="#2E7D9A"),
            totals=dict(marker_color="#4A4A4A"),
        )
    )
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Points contributed",
        showlegend=False,
    )
    return fig


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def render_verdict(report) -> None:
    winner = report.winner
    ranking = report.ranking
    explanation = report.explanation

    st.subheader("Recommendation")
    cols = st.columns([3, 1, 1, 1])
    cols[0].metric("Recommended option", winner["option_name"])
    cols[1].metric("Composite score", f"{winner['composite']:.1f}/100")
    cols[2].metric("Margin over #2", f"{ranking.get('margin', 0):.1f} pts")
    cols[3].metric("Confidence", ranking.get("confidence_label", "-"))

    if explanation.get("headline"):
        st.info(explanation["headline"])

    if ranking.get("confidence_label") == "Too close to call":
        st.warning(
            "The top two options are within 3 points. The model is not distinguishing "
            "them meaningfully — decide on factors outside this analysis."
        )

    left, right = st.columns(2)
    with left:
        st.markdown("**Why this option**")
        for item in explanation.get("rationale", []):
            st.markdown(f"- {item}")
    with right:
        st.markdown("**The case against**")
        for item in explanation.get("counter_case", []):
            st.markdown(f"- {item}")

    left, right = st.columns(2)
    with left:
        st.markdown("**First 30 days**")
        for item in explanation.get("first_actions", []):
            st.markdown(f"- {item}")
    with right:
        st.markdown("**Revisit this decision if**")
        for item in explanation.get("watch_conditions", []):
            st.markdown(f"- {item}")

    if explanation.get("margin_explanation"):
        st.caption(explanation["margin_explanation"])


def render_scoring(report) -> None:
    st.subheader("Transparent scoring")
    st.caption(
        "Every composite score is a weighted sum of four module scores. "
        "Hover any segment to see the points it contributed."
    )
    st.plotly_chart(chart_ranking(report), use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Module profile by option**")
        st.plotly_chart(chart_radar(report), use_container_width=True)
    with right:
        st.markdown("**How the winner's score was built**")
        st.plotly_chart(chart_attribution(report), use_container_width=True)

    st.markdown("**Score table**")
    rows = []
    for score in report.scores:
        row = {"Rank": score["rank"], "Option": score["option_name"]}
        for c in score["contributions"]:
            row[MODULE_LABELS[c["module"]]] = round(c["module_score"], 1)
        row["Composite"] = round(score["composite"], 1)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_drivers(report) -> None:
    st.subheader("Score drivers")
    st.caption("The individual measurements behind each module score.")
    option_names = {s["option_id"]: s["option_name"] for s in report.scores}
    selected = st.selectbox(
        "Option", list(option_names), format_func=lambda oid: option_names[oid], key="driver_opt"
    )

    for module in MODULES:
        result = (report.modules.get(module) or {}).get(selected)
        if not result:
            continue
        with st.expander(
            f"{MODULE_LABELS[module]} — {result['score']:.1f}/100 · {result['headline']}",
            expanded=(module == "financial"),
        ):
            drivers = pd.DataFrame(
                [
                    {
                        "Driver": d["label"],
                        "Measurement": d["raw_value"],
                        "Weight": f"{d['weight']:.0%}",
                        "Points": round(d["points"], 1),
                        "Note": d.get("note", ""),
                    }
                    for d in result["drivers"]
                ]
            )
            st.dataframe(drivers, use_container_width=True, hide_index=True)


def render_timeline(report) -> None:
    st.subheader("Future timeline simulation")
    st.caption(
        f"Cash flows over {report.state.get('horizon_years', 5)} years, discounted at "
        f"{report.state.get('discount_rate', 0.1):.0%}. The crossing point is payback."
    )
    st.plotly_chart(chart_cashflow(report), use_container_width=True)

    summary = []
    for score in report.scores:
        proj = report.projections.get(score["option_id"], {})
        summary.append(
            {
                "Option": score["option_name"],
                "NPV": money(proj.get("npv", 0)),
                "NPV range (±15% benefits)": f"{money(proj.get('npv_low', 0))} – {money(proj.get('npv_high', 0))}",
                "IRR": f"{proj['irr']:.1%}" if proj.get("irr") is not None else "n/a",
                "Payback": (
                    f"{proj['payback_years']:.1f} yrs"
                    if proj.get("payback_years") is not None
                    else "beyond horizon"
                ),
                "ROI": f"{proj.get('roi', 0):.0%}",
                "Total invested": money(proj.get("total_investment", 0)),
            }
        )
    st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

    with st.expander("Year-by-year detail"):
        option_names = {s["option_id"]: s["option_name"] for s in report.scores}
        pick = st.selectbox(
            "Option", list(option_names), format_func=lambda oid: option_names[oid], key="proj_opt"
        )
        proj = report.projections.get(pick, {})
        st.dataframe(
            pd.DataFrame(proj.get("rows", [])).rename(
                columns={
                    "year": "Year",
                    "benefit": "Benefit",
                    "cost": "Cost",
                    "net_cash_flow": "Net cash flow",
                    "discount_factor": "Discount factor",
                    "discounted_cash_flow": "Discounted",
                    "cumulative_cash_flow": "Cumulative",
                    "cumulative_discounted": "Cumulative discounted",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_sensitivity(report) -> None:
    st.subheader("Sensitivity to your priorities")
    st.caption(
        "Each module's weight is pushed to zero and then doubled. If the recommendation "
        "changes, the answer depends on your weighting rather than on the evidence."
    )
    sensitivity = report.ranking.get("sensitivity", {})
    for module in MODULES:
        verdict = sensitivity.get(module)
        if not verdict:
            continue
        if "holds" in verdict:
            st.success(f"**{MODULE_LABELS[module]}** — {verdict}")
        else:
            st.warning(f"**{MODULE_LABELS[module]}** — {verdict}")


def render_evidence(report) -> None:
    st.subheader("Evidence and assumptions")
    framing = report.state.get("framing", {})
    if framing.get("decision_statement"):
        st.markdown(f"**Decision framed as:** {framing['decision_statement']}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Success criteria**")
        for item in framing.get("success_criteria", []):
            st.markdown(f"- {item}")
        st.markdown("**Key unknowns**")
        for item in framing.get("key_unknowns", []):
            st.markdown(f"- {item}")
    with right:
        st.markdown("**Assumptions this analysis rests on**")
        for item in report.state.get("assumptions", []):
            st.markdown(f"- {item}")

    st.markdown("**Per-option evidence brief**")
    for option_id, brief in (report.state.get("research") or {}).items():
        with st.expander(brief.get("option_name", option_id)):
            cols = st.columns(3)
            for col, key, title in zip(
                cols, ("supporting", "opposing", "verify"), ("Supports", "Against", "Verify")
            ):
                col.markdown(f"**{title}**")
                for item in brief.get(key, []):
                    col.markdown(f"- {item}")
            st.caption(f"Source: {brief.get('source', 'unknown')}")


def render_trace(report) -> None:
    st.subheader("Agent execution trace")
    st.caption(
        f"{AGENT_COUNT} agents · {report.duration_ms} ms total · mode: {report.mode}. "
        "Agents 3-6 execute in parallel."
    )
    trace = pd.DataFrame(
        [
            {
                "#": idx,
                "Agent": entry["agent"],
                "Role": entry.get("role", ""),
                "Outcome": entry["summary"],
                "Detail": entry.get("detail", ""),
                "LLM": "yes" if entry.get("used_llm") else "no",
                "ms": entry["duration_ms"],
            }
            for idx, entry in enumerate(report.trace, start=1)
        ]
    )
    st.dataframe(trace, use_container_width=True, hide_index=True)

    usage = report.llm_usage or {}
    if usage.get("calls"):
        st.caption(
            f"LLM calls: {usage['calls']} ({usage['successful']} ok, {usage['failed']} failed) · "
            f"{usage['total_latency_ms']} ms"
        )

    if report.errors:
        st.error("Agent errors (analysis continued with deterministic fallbacks):")
        for err in report.errors:
            st.code(err)

    st.download_button(
        "Download full report (JSON)",
        data=json.dumps(report.to_dict(), indent=2),
        file_name=f"decisionverse_{report.scenario_id}.json",
        mime="application/json",
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    config = sidebar()
    scenario = config["scenario"]

    st.title(scenario.title)
    st.markdown(f"### {scenario.question}")
    st.caption(scenario.context)

    cols = st.columns(len(scenario.options))
    for col, option in zip(cols, scenario.options):
        col.markdown(f"**{option.name}**")
        col.caption(option.summary)

    if config["run"]:
        with st.status("Running the 8-agent pipeline…", expanded=True) as status:
            st.write("Framing the decision and assembling evidence…")
            report = run_decision(
                scenario,
                weights=config["weights"],
                horizon_years=config["horizon"],
                discount_rate=config["discount"],
            )
            st.write("Evaluation modules complete. Scoring and explaining…")
            status.update(label=f"Analysis complete in {report.duration_ms} ms", state="complete")
        st.session_state["report"] = report

    report = st.session_state.get("report")
    if report is None:
        st.divider()
        st.info("Set your weights in the sidebar, then run the analysis.")
        return

    if report.scenario_id != scenario.id:
        st.warning("Showing results from a previous scenario. Re-run for the current one.")

    st.divider()
    tabs = st.tabs(
        [
            "Recommendation",
            "Scoring",
            "Drivers",
            "5-year timeline",
            "Sensitivity",
            "Evidence",
            "Agent trace",
        ]
    )
    with tabs[0]:
        render_verdict(report)
    with tabs[1]:
        render_scoring(report)
    with tabs[2]:
        render_drivers(report)
    with tabs[3]:
        render_timeline(report)
    with tabs[4]:
        render_sensitivity(report)
    with tabs[5]:
        render_evidence(report)
    with tabs[6]:
        render_trace(report)


if __name__ == "__main__":
    main()
