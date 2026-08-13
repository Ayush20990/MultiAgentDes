"""Base class shared by all eight agents.

Every agent is a callable node in the LangGraph graph. The base class handles
timing, trace logging and error containment so each subclass only implements
``process``. If an agent raises, the run continues with the failure recorded -
a broken narrative agent should not cost you the numbers.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from decisionverse.llm import LLMClient, get_llm
from decisionverse.scenarios import Scenario
from decisionverse.state import DecisionState


class Agent(ABC):
    """One node of the decision graph."""

    #: stable identifier, also used as the LangGraph node name
    name: str = "agent"
    #: shown in the dashboard's agent roster
    role: str = ""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or get_llm()
        self._used_llm = False

    # -- subclass hook ------------------------------------------------------
    @abstractmethod
    def process(self, state: DecisionState) -> dict:
        """Return the partial state update for this agent."""

    # -- graph entry point --------------------------------------------------
    def __call__(self, state: DecisionState) -> dict:
        started = time.perf_counter()
        self._used_llm = False
        try:
            update = self.process(state) or {}
            summary = update.pop("_summary", f"{self.name} completed")
            detail = update.pop("_detail", "")
            errors: list[str] = []
        except Exception as exc:  # noqa: BLE001 - deliberate containment
            update, summary, detail = {}, f"{self.name} failed", str(exc)[:400]
            errors = [f"{self.name}: {exc}"]

        update["trace"] = [
            {
                "agent": self.name,
                "role": self.role,
                "summary": summary,
                "detail": detail,
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "used_llm": self._used_llm,
            }
        ]
        if errors:
            update["errors"] = errors
        return update

    # -- helpers ------------------------------------------------------------
    def ask(self, system: str, user: str) -> str:
        """Call the LLM, recording whether this run actually used one."""
        text = self.llm.complete(system, user, agent=self.name)
        if text:
            self._used_llm = True
        return text

    @staticmethod
    def scenario_of(state: DecisionState) -> Scenario:
        """Rebuild the typed scenario from the serialised state."""
        from decisionverse.serialisation import scenario_from_dict

        return scenario_from_dict(state["scenario"])
