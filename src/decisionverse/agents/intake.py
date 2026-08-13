"""Agent 1 - Intake & Framing.

Turns a raw scenario into a working brief: what is actually being decided, what
must be true for the analysis to hold, and which module deserves the most
weight. It is the only agent allowed to adjust the weights, and it does so
transparently by recording a reason for every change.
"""

from __future__ import annotations

from decisionverse.agents.base import Agent
from decisionverse.state import DecisionState
from decisionverse.utils import bullet_lines, normalise_weights, parse_json_object

SYSTEM = """You are the intake analyst on a decision-intelligence team.
You reframe a decision precisely and surface the assumptions the analysis rests on.
You never recommend an option - that is another agent's job.
Reply with strict JSON only, no prose outside the object."""

USER_TEMPLATE = """Decision: {question}
Domain: {domain}
Context: {context}
Options under consideration:
{options}

Return JSON with exactly these keys:
{{
  "decision_statement": "one precise sentence naming the real choice",
  "success_criteria": ["3 measurable criteria for a good outcome"],
  "assumptions": ["4 assumptions this analysis depends on"],
  "key_unknowns": ["2 things that would most change the answer if resolved"]
}}"""


class IntakeAgent(Agent):
    name = "intake"
    role = "Frames the decision, states assumptions, sets evaluation weights"

    def process(self, state: DecisionState) -> dict:
        scenario = self.scenario_of(state)
        options_block = "\n".join(f"- {o.name}: {o.summary}" for o in scenario.options)

        raw = self.ask(
            SYSTEM,
            USER_TEMPLATE.format(
                question=state["question"],
                domain=scenario.domain,
                context=scenario.context,
                options=options_block,
            ),
        )
        parsed = parse_json_object(raw) or {}

        framing = {
            "decision_statement": parsed.get("decision_statement")
            or self._fallback_statement(state, scenario),
            "success_criteria": self._as_list(parsed.get("success_criteria"))
            or self._fallback_criteria(scenario),
            "key_unknowns": self._as_list(parsed.get("key_unknowns"))
            or [
                "How stable the cost assumptions are beyond year two",
                "Whether the organisation can sustain the required execution pace",
            ],
            "option_count": len(scenario.options),
            "horizon_years": state["horizon_years"],
            "source": "llm" if parsed else "deterministic",
        }

        assumptions = self._as_list(parsed.get("assumptions")) or self._fallback_assumptions(state)
        weights, weight_notes = self._derive_weights(state, scenario)
        framing["weight_rationale"] = weight_notes

        return {
            "framing": framing,
            "assumptions": assumptions,
            "weights": weights,
            "_summary": f"Framed the decision across {len(scenario.options)} options",
            "_detail": framing["decision_statement"],
        }

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _as_list(value) -> list[str]:
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        if isinstance(value, str):
            return bullet_lines(value)
        return []

    @staticmethod
    def _fallback_statement(state: DecisionState, scenario) -> str:
        names = ", ".join(o.name for o in scenario.options)
        return (
            f"Choose one of {names} to resolve: {state['question']} "
            f"over a {state['horizon_years']}-year horizon."
        )

    @staticmethod
    def _fallback_criteria(scenario) -> list[str]:
        return [
            f"Positive net present value at a {scenario.discount_rate:.0%} discount rate",
            "No unmitigated risk scoring above 16 on the 25-point exposure grid",
            "First measurable value delivered within twelve months",
        ]

    @staticmethod
    def _fallback_assumptions(state: DecisionState) -> list[str]:
        return [
            f"Cash-flow estimates are accurate to within +/-15% over {state['horizon_years']} years.",
            f"A discount rate of {state['discount_rate']:.0%} reflects the true cost of capital.",
            "The options are mutually exclusive and no hybrid is available.",
            "Risk severity and likelihood ratings were set by informed stakeholders.",
        ]

    @staticmethod
    def _derive_weights(state: DecisionState, scenario) -> tuple[dict[str, float], str]:
        """Normalise caller-supplied weights, falling back to the scenario's own."""
        supplied = state.get("weights") or scenario.module_weights
        weights = normalise_weights(dict(supplied))
        dominant = max(weights, key=weights.get)
        note = (
            f"Weights normalised to sum to 1.0; '{dominant}' carries the largest share "
            f"at {weights[dominant]:.0%}, so the recommendation is most sensitive to it."
        )
        return weights, note
