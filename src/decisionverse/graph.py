"""LangGraph orchestration of the eight agents.

Topology::

    START -> intake -> research -+-> financial ---+
                                 +-> risk --------+
                                 +-> strategy ----+-> scoring -> explainer -> END
                                 +-> feasibility -+

The four evaluation agents fan out from research and fan back in at scoring.
They write to the same ``modules`` channel in one superstep, which is why that
channel carries a merge reducer (see :mod:`decisionverse.state`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from langgraph.graph import END, START, StateGraph

from decisionverse.agents import (
    ExplainerAgent,
    FeasibilityAgent,
    FinancialAgent,
    IntakeAgent,
    ResearchAgent,
    RiskAgent,
    ScoringAgent,
    StrategyAgent,
)
from decisionverse.llm import LLMClient, get_llm
from decisionverse.scenarios import Scenario, get_scenario
from decisionverse.state import DecisionState, initial_state


def build_graph(llm: LLMClient | None = None, checkpointer: Any | None = None):
    """Compile the decision graph.

    Passing a shared ``llm`` keeps call statistics in one place across all agents.
    """
    llm = llm or get_llm()
    graph = StateGraph(DecisionState)

    graph.add_node("intake", IntakeAgent(llm))
    graph.add_node("research", ResearchAgent(llm))
    graph.add_node("financial", FinancialAgent(llm))
    graph.add_node("risk", RiskAgent(llm))
    graph.add_node("strategy", StrategyAgent(llm))
    graph.add_node("feasibility", FeasibilityAgent(llm))
    graph.add_node("scoring", ScoringAgent(llm))
    graph.add_node("explainer", ExplainerAgent(llm))

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "research")

    # Fan out: all four evaluation modules execute in the same superstep.
    for node in ("financial", "risk", "strategy", "feasibility"):
        graph.add_edge("research", node)
        graph.add_edge(node, "scoring")

    graph.add_edge("scoring", "explainer")
    graph.add_edge("explainer", END)

    return graph.compile(checkpointer=checkpointer)


@dataclass
class DecisionReport:
    """Everything a run produced, ready for the dashboard, CLI or JSON export."""

    scenario_id: str
    scenario_title: str
    question: str
    state: DecisionState
    duration_ms: int
    mode: str
    llm_usage: dict = field(default_factory=dict)

    # -- convenience accessors ---------------------------------------------
    @property
    def ranking(self) -> dict:
        return self.state.get("ranking") or {}

    @property
    def scores(self) -> list[dict]:
        return self.ranking.get("scores", [])

    @property
    def winner(self) -> dict | None:
        return self.scores[0] if self.scores else None

    @property
    def explanation(self) -> dict:
        return self.state.get("explanation") or {}

    @property
    def projections(self) -> dict:
        return self.state.get("projections") or {}

    @property
    def modules(self) -> dict:
        return self.state.get("modules") or {}

    @property
    def trace(self) -> list[dict]:
        return self.state.get("trace") or []

    @property
    def errors(self) -> list[str]:
        return self.state.get("errors") or []

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "scenario_title": self.scenario_title,
            "question": self.question,
            "duration_ms": self.duration_ms,
            "mode": self.mode,
            "llm_usage": self.llm_usage,
            "framing": self.state.get("framing", {}),
            "assumptions": self.state.get("assumptions", []),
            "research": self.state.get("research", {}),
            "modules": self.modules,
            "projections": self.projections,
            "ranking": self.ranking,
            "explanation": self.explanation,
            "trace": self.trace,
            "errors": self.errors,
        }


def run_decision(
    scenario: Scenario | str,
    weights: dict[str, float] | None = None,
    horizon_years: int | None = None,
    discount_rate: float | None = None,
    llm: LLMClient | None = None,
) -> DecisionReport:
    """Run the full eight-agent pipeline over one scenario.

    ``scenario`` may be a :class:`Scenario` or a registered scenario id.
    """
    if isinstance(scenario, str):
        scenario = get_scenario(scenario)

    llm = llm or get_llm()
    app = build_graph(llm)

    state = initial_state(
        scenario.to_dict(),
        weights=weights,
        horizon_years=horizon_years,
        discount_rate=discount_rate,
    )

    started = time.perf_counter()
    final: DecisionState = app.invoke(state)
    duration = int((time.perf_counter() - started) * 1000)

    return DecisionReport(
        scenario_id=scenario.id,
        scenario_title=scenario.title,
        question=scenario.question,
        state=final,
        duration_ms=duration,
        mode=llm.status,
        llm_usage=llm.usage_summary(),
    )


def stream_decision(
    scenario: Scenario | str,
    weights: dict[str, float] | None = None,
    horizon_years: int | None = None,
    discount_rate: float | None = None,
    llm: LLMClient | None = None,
):
    """Yield ``(node_name, update)`` as each agent finishes.

    Used by the dashboard to show live agent progress instead of a spinner.
    """
    if isinstance(scenario, str):
        scenario = get_scenario(scenario)
    llm = llm or get_llm()
    app = build_graph(llm)
    state = initial_state(
        scenario.to_dict(),
        weights=weights,
        horizon_years=horizon_years,
        discount_rate=discount_rate,
    )
    for chunk in app.stream(state, stream_mode="updates"):
        for node, update in chunk.items():
            yield node, update
