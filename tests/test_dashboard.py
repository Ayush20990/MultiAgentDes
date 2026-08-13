"""Tests for the Streamlit dashboard.

``AppTest`` actually executes ``app.py`` in-process, so these catch runtime
errors in the rendering path that an import check would miss.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from decisionverse.config import Settings
from decisionverse.graph import run_decision
from decisionverse.llm import LLMClient

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def report():
    llm = LLMClient(settings=Settings(groq_api_key=None, offline_forced=True))
    return run_decision("cloud_migration", llm=llm)


# --------------------------------------------------------------------------- #
# Chart builders
# --------------------------------------------------------------------------- #
def test_charts_build_without_error(report):
    import app as dashboard

    assert len(dashboard.chart_ranking(report).data) == 4  # one trace per module
    assert len(dashboard.chart_radar(report).data) == len(report.scores)
    assert len(dashboard.chart_cashflow(report).data) == len(report.scores)
    assert dashboard.chart_attribution(report).data  # waterfall present


def test_cashflow_chart_plots_the_full_horizon(report):
    import app as dashboard

    for trace in dashboard.chart_cashflow(report).data:
        assert list(trace.x) == list(range(6))  # year 0 through 5


def test_ranking_chart_segments_match_contributions(report):
    import app as dashboard

    fig = dashboard.chart_ranking(report)
    # Bars are drawn bottom-up, so the last y entry is the top-ranked option.
    plotted_total = sum(trace.x[-1] for trace in fig.data)
    assert plotted_total == pytest.approx(report.winner["composite"], abs=0.05)


# --------------------------------------------------------------------------- #
# Full app execution
# --------------------------------------------------------------------------- #
def test_app_runs_and_shows_the_landing_state():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value  # scenario title rendered
    assert any("Run decision analysis" in b.label for b in at.sidebar.button)
    assert any("run the analysis" in i.value for i in at.info)


def test_app_runs_a_full_analysis_and_renders_every_tab():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=180).run()
    at.sidebar.button[0].click().run()

    assert not at.exception, at.exception
    report = at.session_state["report"]
    assert report.winner is not None
    assert report.errors == []

    # The verdict metrics and the recommendation headline made it to the page.
    labels = {m.label for m in at.metric}
    assert {"Recommended option", "Composite score", "Confidence"} <= labels
    assert at.tabs  # tab set constructed
    assert len(at.dataframe) >= 3  # score table, financial summary, agent trace


def test_app_respects_sidebar_weight_changes():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=180).run()
    for slider in at.sidebar.slider:
        if slider.label == "Risk Exposure":
            slider.set_value(1.0)
        elif slider.label in ("Financial Viability", "Strategic Alignment", "Execution Feasibility"):
            slider.set_value(0.0)
    at.sidebar.button[0].click().run()

    assert not at.exception
    weights = at.session_state["report"].ranking["weights"]
    assert weights["risk"] == pytest.approx(1.0)
