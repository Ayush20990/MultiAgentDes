"""The shared graph state that all eight agents read from and write to.

Channels written by more than one agent in the same superstep carry an explicit
reducer; LangGraph raises ``InvalidUpdateError`` otherwise. The four evaluation
agents run in parallel, so ``modules``, ``trace`` and ``assumptions`` all need
one.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from decisionverse.utils import extend_list, merge_dicts


class TraceEntry(TypedDict, total=False):
    """One line in the agent execution log."""

    agent: str
    step: int
    summary: str
    detail: str
    duration_ms: int
    used_llm: bool


class DecisionState(TypedDict, total=False):
    """State passed along every edge of the decision graph."""

    # --- set by the caller -------------------------------------------------
    scenario: dict[str, Any]
    scenario_id: str
    question: str
    weights: dict[str, float]
    horizon_years: int
    discount_rate: float

    # --- intake agent ------------------------------------------------------
    framing: dict[str, Any]
    assumptions: Annotated[list[str], extend_list]

    # --- research agent ----------------------------------------------------
    research: Annotated[dict[str, Any], merge_dicts]

    # --- the four evaluation agents (run in parallel) ----------------------
    modules: Annotated[dict[str, Any], merge_dicts]
    projections: dict[str, Any]

    # --- scoring + explainer agents ---------------------------------------
    ranking: dict[str, Any]
    explanation: dict[str, Any]

    # --- cross-cutting -----------------------------------------------------
    trace: Annotated[list[TraceEntry], extend_list]
    errors: Annotated[list[str], extend_list]


def initial_state(
    scenario_dict: dict[str, Any],
    weights: dict[str, float] | None = None,
    horizon_years: int | None = None,
    discount_rate: float | None = None,
) -> DecisionState:
    """Build the starting state for a run."""
    return DecisionState(
        scenario=scenario_dict,
        scenario_id=scenario_dict["id"],
        question=scenario_dict["question"],
        weights=weights or dict(scenario_dict["module_weights"]),
        horizon_years=horizon_years or scenario_dict.get("horizon_years", 5),
        discount_rate=(
            discount_rate if discount_rate is not None else scenario_dict.get("discount_rate", 0.10)
        ),
        assumptions=[],
        research={},
        modules={},
        trace=[],
        errors=[],
    )
