"""The eight agents of the DecisionVerse system.

1. intake       - frames the decision and sets weights
2. research     - assembles balanced evidence per option
3. financial    - 5-year projections and financial viability
4. risk         - exposure, tail risk and reversibility
5. strategy     - strategic alignment
6. feasibility  - execution feasibility and time to value
7. scoring      - weighted composite ranking + sensitivity
8. explainer    - explainable narration, counter-case and next actions

Agents 3-6 run concurrently; the rest are sequential.
"""

from decisionverse.agents.base import Agent
from decisionverse.agents.evaluation import (
    FeasibilityAgent,
    FinancialAgent,
    RiskAgent,
    StrategyAgent,
)
from decisionverse.agents.intake import IntakeAgent
from decisionverse.agents.research import ResearchAgent
from decisionverse.agents.synthesis import ExplainerAgent, ScoringAgent

#: Canonical registry - order matters for the dashboard's agent roster.
AGENT_CLASSES: tuple[type[Agent], ...] = (
    IntakeAgent,
    ResearchAgent,
    FinancialAgent,
    RiskAgent,
    StrategyAgent,
    FeasibilityAgent,
    ScoringAgent,
    ExplainerAgent,
)

AGENT_COUNT = len(AGENT_CLASSES)

#: Agents that fan out in parallel after research.
PARALLEL_AGENTS = ("financial", "risk", "strategy", "feasibility")


def agent_roster() -> list[dict[str, str]]:
    """``(name, role)`` records for display."""
    return [{"name": cls.name, "role": cls.role} for cls in AGENT_CLASSES]


__all__ = [
    "Agent",
    "IntakeAgent",
    "ResearchAgent",
    "FinancialAgent",
    "RiskAgent",
    "StrategyAgent",
    "FeasibilityAgent",
    "ScoringAgent",
    "ExplainerAgent",
    "AGENT_CLASSES",
    "AGENT_COUNT",
    "PARALLEL_AGENTS",
    "agent_roster",
]
