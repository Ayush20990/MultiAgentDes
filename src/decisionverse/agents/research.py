"""Agent 2 - Research & Evidence.

Builds a short evidence brief for each option: what supports it, what argues
against it, and what a decision maker should verify before committing. With no
LLM available it derives the same structure from the scenario's own data, so
downstream agents always receive a populated brief.
"""

from __future__ import annotations

from decisionverse.agents.base import Agent
from decisionverse.state import DecisionState
from decisionverse.utils import parse_json_object

SYSTEM = """You are a research analyst supporting a decision-intelligence team.
For each option you give balanced evidence - never advocacy. Be concrete and
specific to the option; avoid generic business filler.
Reply with strict JSON only."""

USER_TEMPLATE = """Decision: {question}
Context: {context}

Options:
{options}

For every option id, return an object with keys "supporting", "opposing" and
"verify", each a list of exactly 2 short factual statements (max 20 words each).

Return JSON shaped as: {{"<option_id>": {{"supporting": [], "opposing": [], "verify": []}}}}"""


class ResearchAgent(Agent):
    name = "research"
    role = "Assembles balanced evidence and open questions per option"

    def process(self, state: DecisionState) -> dict:
        scenario = self.scenario_of(state)
        options_block = "\n".join(
            f"- id={o.id} | {o.name}: {o.summary} | time to value {o.time_to_value_months} months"
            for o in scenario.options
        )

        raw = self.ask(
            SYSTEM,
            USER_TEMPLATE.format(
                question=state["question"],
                context=scenario.context,
                options=options_block,
            ),
        )
        parsed = parse_json_object(raw) or {}

        research: dict[str, dict] = {}
        for opt in scenario.options:
            entry = parsed.get(opt.id) if isinstance(parsed.get(opt.id), dict) else {}
            derived = self._derive(opt)
            research[opt.id] = {
                "option_name": opt.name,
                "supporting": self._clean(entry.get("supporting")) or derived["supporting"],
                "opposing": self._clean(entry.get("opposing")) or derived["opposing"],
                "verify": self._clean(entry.get("verify")) or derived["verify"],
                "source": "llm" if entry else "derived from scenario data",
            }

        covered = sum(1 for r in research.values() if r["source"] == "llm")
        return {
            "research": research,
            "_summary": f"Evidence brief built for {len(research)} options",
            "_detail": f"{covered} option(s) enriched by the model, rest derived from scenario data",
        }

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _clean(value) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(v).strip() for v in value if str(v).strip()][:3]

    @staticmethod
    def _derive(option) -> dict[str, list[str]]:
        """Evidence reconstructed from the option's own ratings and risks."""
        strengths = sorted(
            [*option.strategic.items(), *option.feasibility.items()],
            key=lambda kv: kv[1],
            reverse=True,
        )
        top = [f"Rated {v}/5 on {k.replace('_', ' ')}" for k, v in strengths[:2]]
        bottom = [f"Rated {v}/5 on {k.replace('_', ' ')}" for k, v in strengths[-2:] if v <= 3]

        worst_risks = sorted(option.risks, key=lambda r: r.exposure, reverse=True)[:2]
        opposing = [f"{r.name} (exposure {r.exposure}/25)" for r in worst_risks]

        fin = option.financials
        verify = [
            f"Confirm the {fin.annual_benefit:,.0f} annual benefit and "
            f"{fin.benefit_growth:.0%} growth assumption",
            f"Confirm value truly lands within {option.time_to_value_months} months",
        ]

        return {
            "supporting": top
            or [f"Up-front cost of {fin.initial_cost:,.0f} is the entry price for this path"],
            "opposing": (opposing + bottom)[:2] or ["No material objections recorded"],
            "verify": verify,
        }
