"""Agents 3-6 - the four evaluation modules.

These run in parallel as a fan-out in the graph. Each wraps one engine module,
writes its results into the shared ``modules`` channel, and adds a one-line
verdict. The numbers come entirely from the engine; the agents own the framing
and the write-back contract.
"""

from __future__ import annotations

from decisionverse.agents.base import Agent
from decisionverse.engine.modules import (
    run_feasibility_module,
    run_financial_module,
    run_risk_module,
    run_strategic_module,
)
from decisionverse.engine.projections import project_option
from decisionverse.state import DecisionState


def _best(results: dict) -> tuple[str, float]:
    winner = max(results.values(), key=lambda r: r.score)
    return winner.option_id, winner.score


class FinancialAgent(Agent):
    """Agent 3 - runs the five-year projection and scores financial viability."""

    name = "financial"
    role = "Projects 5-year cash flows and scores NPV, payback and ROI"

    def process(self, state: DecisionState) -> dict:
        scenario = self.scenario_of(state)
        scenario.horizon_years = state["horizon_years"]
        scenario.discount_rate = state["discount_rate"]

        projections = {
            opt.id: project_option(opt, scenario.horizon_years, scenario.discount_rate)
            for opt in scenario.options
        }
        results = run_financial_module(scenario, projections)
        winner_id, winner_score = _best(results)

        return {
            "projections": {k: v.to_dict() for k, v in projections.items()},
            "modules": {"financial": {k: v.to_dict() for k, v in results.items()}},
            "_summary": (
                f"{scenario.horizon_years}-year projections complete; "
                f"strongest financials: {scenario.option(winner_id).name}"
            ),
            "_detail": f"Leading financial score {winner_score:.1f}/100 "
            f"at a {scenario.discount_rate:.0%} discount rate",
        }


class RiskAgent(Agent):
    """Agent 4 - aggregates severity x likelihood exposure and reversibility."""

    name = "risk"
    role = "Scores aggregate risk exposure, tail risk and reversibility"

    def process(self, state: DecisionState) -> dict:
        scenario = self.scenario_of(state)
        results = run_risk_module(scenario)
        winner_id, winner_score = _best(results)
        riskiest = min(results.values(), key=lambda r: r.score)

        return {
            "modules": {"risk": {k: v.to_dict() for k, v in results.items()}},
            "_summary": f"Lowest risk exposure: {scenario.option(winner_id).name}",
            "_detail": (
                f"Safest option scores {winner_score:.1f}/100; "
                f"riskiest is {scenario.option(riskiest.option_id).name} "
                f"at {riskiest.score:.1f}/100"
            ),
        }


class StrategyAgent(Agent):
    """Agent 5 - scores fit against the scenario's strategic criteria."""

    name = "strategy"
    role = "Scores strategic alignment against weighted criteria"

    def process(self, state: DecisionState) -> dict:
        scenario = self.scenario_of(state)
        results = run_strategic_module(scenario)
        winner_id, winner_score = _best(results)

        return {
            "modules": {"strategic": {k: v.to_dict() for k, v in results.items()}},
            "_summary": f"Best strategic fit: {scenario.option(winner_id).name}",
            "_detail": f"Scored {winner_score:.1f}/100 across "
            f"{len(scenario.strategic_weights) or 'unweighted'} criteria",
        }


class FeasibilityAgent(Agent):
    """Agent 6 - scores whether the organisation can actually execute."""

    name = "feasibility"
    role = "Scores execution feasibility and time-to-value drag"

    def process(self, state: DecisionState) -> dict:
        scenario = self.scenario_of(state)
        results = run_feasibility_module(scenario)
        winner_id, winner_score = _best(results)
        slowest = max(scenario.options, key=lambda o: o.time_to_value_months)

        return {
            "modules": {"feasibility": {k: v.to_dict() for k, v in results.items()}},
            "_summary": f"Most executable: {scenario.option(winner_id).name}",
            "_detail": (
                f"Scored {winner_score:.1f}/100; slowest to value is {slowest.name} "
                f"at {slowest.time_to_value_months} months"
            ),
        }
