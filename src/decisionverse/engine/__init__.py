"""The deterministic decision engine underneath the agent layer.

Four evaluation modules, a five-year projection model, and an explainable
weighted-scoring layer. None of this depends on an LLM: given the same scenario
the engine always returns the same numbers, which is what makes the agents'
narrative auditable.
"""

from decisionverse.engine.modules import (
    ModuleResult,
    ScoreDriver,
    run_feasibility_module,
    run_financial_module,
    run_risk_module,
    run_strategic_module,
)
from decisionverse.engine.projections import ProjectionResult, project_option, project_scenario
from decisionverse.engine.scoring import DecisionScore, rank_options

__all__ = [
    "ModuleResult",
    "ScoreDriver",
    "run_financial_module",
    "run_risk_module",
    "run_strategic_module",
    "run_feasibility_module",
    "ProjectionResult",
    "project_option",
    "project_scenario",
    "DecisionScore",
    "rank_options",
]
