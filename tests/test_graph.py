"""Tests for the agent layer and LangGraph orchestration.

These run entirely offline: the LLM client is forced unavailable so the tests
exercise the deterministic fallbacks and never touch the network.
"""

from __future__ import annotations

import json

import pytest

from decisionverse.agents import AGENT_CLASSES, AGENT_COUNT, PARALLEL_AGENTS, agent_roster
from decisionverse.config import Settings
from decisionverse.graph import build_graph, run_decision, stream_decision
from decisionverse.llm import LLMClient
from decisionverse.scenarios import MODULES, SCENARIOS, get_scenario
from decisionverse.serialisation import scenario_from_dict


@pytest.fixture
def offline_llm() -> LLMClient:
    """A client that is guaranteed never to make a network call."""
    return LLMClient(settings=Settings(groq_api_key=None, offline_forced=True))


@pytest.fixture
def report(offline_llm):
    return run_decision("cloud_migration", llm=offline_llm)


# --------------------------------------------------------------------------- #
# Wiring
# --------------------------------------------------------------------------- #
def test_system_has_eight_agents():
    assert AGENT_COUNT == 8
    assert len(AGENT_CLASSES) == 8
    assert len({cls.name for cls in AGENT_CLASSES}) == 8
    assert all(cls.role for cls in AGENT_CLASSES)
    assert len(agent_roster()) == 8


def test_graph_compiles_with_every_agent_as_a_node(offline_llm):
    nodes = set(build_graph(offline_llm).get_graph().nodes)
    for cls in AGENT_CLASSES:
        assert cls.name in nodes


def test_offline_client_reports_unavailable(offline_llm):
    assert offline_llm.available is False
    assert offline_llm.complete("s", "u", agent="test") == ""


# --------------------------------------------------------------------------- #
# End-to-end runs
# --------------------------------------------------------------------------- #
def test_full_run_produces_a_complete_report(report):
    assert report.errors == []
    assert len(report.trace) == AGENT_COUNT
    assert {t["agent"] for t in report.trace} == {cls.name for cls in AGENT_CLASSES}

    assert set(report.modules) == set(MODULES)
    assert report.winner is not None
    assert report.winner["rank"] == 1
    assert 0 <= report.winner["composite"] <= 100

    explanation = report.explanation
    for key in ("headline", "rationale", "counter_case", "first_actions", "watch_conditions"):
        assert explanation.get(key), f"explanation missing '{key}'"
    assert explanation["source"] == "deterministic"


def test_every_scenario_runs_clean(offline_llm):
    for scenario_id in SCENARIOS:
        result = run_decision(scenario_id, llm=offline_llm)
        assert result.errors == [], f"{scenario_id}: {result.errors}"
        assert len(result.scores) == len(SCENARIOS[scenario_id].options)
        assert result.explanation.get("headline")


def test_projections_cover_all_options(report):
    scenario = get_scenario("cloud_migration")
    assert set(report.projections) == {o.id for o in scenario.options}
    for proj in report.projections.values():
        assert len(proj["rows"]) == scenario.horizon_years + 1


def test_report_is_json_serialisable(report):
    payload = json.dumps(report.to_dict())
    assert json.loads(payload)["scenario_id"] == "cloud_migration"


def test_horizon_and_discount_overrides_reach_the_engine(offline_llm):
    result = run_decision("build_vs_buy", horizon_years=8, discount_rate=0.20, llm=offline_llm)
    for proj in result.projections.values():
        assert len(proj["rows"]) == 9
        assert proj["discount_rate"] == 0.20


def test_custom_weights_change_the_recommendation(offline_llm):
    risk_first = run_decision(
        "product_launch",
        weights={"financial": 0.05, "risk": 0.85, "strategic": 0.05, "feasibility": 0.05},
        llm=offline_llm,
    )
    money_first = run_decision(
        "product_launch",
        weights={"financial": 0.85, "risk": 0.05, "strategic": 0.05, "feasibility": 0.05},
        llm=offline_llm,
    )
    safest = max(risk_first.modules["risk"].values(), key=lambda r: r["score"])["option_id"]
    assert risk_first.winner["option_id"] == safest
    # The two weightings should not both be driven by the same module.
    assert risk_first.ranking["weights"] != money_first.ranking["weights"]


# --------------------------------------------------------------------------- #
# Parallelism and streaming
# --------------------------------------------------------------------------- #
def test_evaluation_agents_fan_out_from_research_and_into_scoring(offline_llm):
    """The four module agents must sit on parallel branches, not in a chain."""
    edges = {
        (edge.source, edge.target)
        for edge in build_graph(offline_llm).get_graph().edges
    }
    for node in PARALLEL_AGENTS:
        assert ("research", node) in edges, f"{node} does not fan out from research"
        assert (node, "scoring") in edges, f"{node} does not fan in to scoring"
    # No edges between the parallel agents themselves - that would serialise them.
    assert not [(a, b) for a in PARALLEL_AGENTS for b in PARALLEL_AGENTS if (a, b) in edges]


def test_evaluation_agents_execute_between_research_and_scoring(offline_llm):
    """All four modules complete after research and before any scoring happens."""
    from decisionverse.state import initial_state

    graph = build_graph(offline_llm)
    state = initial_state(get_scenario("pricing_model").to_dict())
    order = [node for chunk in graph.stream(state, stream_mode="updates") for node in chunk]

    research_at = order.index("research")
    scoring_at = order.index("scoring")
    for node in PARALLEL_AGENTS:
        assert research_at < order.index(node) < scoring_at


def test_stream_decision_yields_every_agent(offline_llm):
    seen = [node for node, _ in stream_decision("hiring_strategy", llm=offline_llm)]
    assert set(seen) == {cls.name for cls in AGENT_CLASSES}
    assert seen[0] == "intake"
    assert seen[-1] == "explainer"


# --------------------------------------------------------------------------- #
# Agent-level behaviour
# --------------------------------------------------------------------------- #
def test_agent_failure_is_contained_and_logged(offline_llm):
    """A raising agent must not abort the run - it records an error and moves on."""
    from decisionverse.agents.research import ResearchAgent
    from decisionverse.state import initial_state

    class BrokenResearch(ResearchAgent):
        def process(self, state):
            raise RuntimeError("upstream source unavailable")

    agent = BrokenResearch(offline_llm)
    update = agent(initial_state(get_scenario("career_switch").to_dict()))

    assert update["errors"] == ["research: upstream source unavailable"]
    assert update["trace"][0]["summary"] == "research failed"
    assert "research" not in update  # no partial data written


def test_scoring_agent_requires_module_results(offline_llm):
    from decisionverse.agents.synthesis import ScoringAgent
    from decisionverse.state import initial_state

    update = ScoringAgent(offline_llm)(initial_state(get_scenario("career_switch").to_dict()))
    assert update["errors"] and "No evaluation modules" in update["errors"][0]


def test_serialisation_round_trip_preserves_the_scenario():
    original = get_scenario("market_expansion")
    restored = scenario_from_dict(original.to_dict())

    assert restored.id == original.id
    assert restored.discount_rate == original.discount_rate
    assert [o.id for o in restored.options] == [o.id for o in original.options]
    for before, after in zip(original.options, restored.options):
        assert after.financials.initial_cost == before.financials.initial_cost
        assert [r.exposure for r in after.risks] == [r.exposure for r in before.risks]
        assert after.strategic == before.strategic


def test_intake_normalises_supplied_weights(offline_llm):
    result = run_decision(
        "career_switch",
        weights={"financial": 2, "risk": 2, "strategic": 2, "feasibility": 2},
        llm=offline_llm,
    )
    weights = result.ranking["weights"]
    assert sum(weights.values()) == pytest.approx(1.0)
    assert all(w == pytest.approx(0.25) for w in weights.values())


def test_trace_reports_offline_mode(report):
    assert all(entry["used_llm"] is False for entry in report.trace)
    assert "offline" in report.mode
    assert report.llm_usage["calls"] == 0
