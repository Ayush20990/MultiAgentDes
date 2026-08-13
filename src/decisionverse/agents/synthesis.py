"""Agents 7 and 8 - scoring and explanation.

The scoring agent combines the four module verdicts into a ranked recommendation
with a sensitivity analysis. The explainer agent turns that into language a human
can act on, including the counter-case for the winner - a recommendation without
its own strongest objection is not decision support, it is advocacy.
"""

from __future__ import annotations

from decisionverse.agents.base import Agent
from decisionverse.engine.modules import ModuleResult, ScoreDriver
from decisionverse.engine.scoring import rank_options
from decisionverse.scenarios import MODULE_LABELS, MODULES
from decisionverse.state import DecisionState
from decisionverse.utils import bullet_lines, money, parse_json_object


def _rehydrate_modules(raw: dict) -> dict[str, dict[str, ModuleResult]]:
    """Rebuild ModuleResult objects from the serialised ``modules`` channel."""
    out: dict[str, dict[str, ModuleResult]] = {}
    for module, per_option in (raw or {}).items():
        out[module] = {
            option_id: ModuleResult(
                module=data["module"],
                option_id=data["option_id"],
                score=float(data["score"]),
                headline=data.get("headline", ""),
                metrics=data.get("metrics", {}),
                drivers=[ScoreDriver(**d) for d in data.get("drivers", [])],
            )
            for option_id, data in per_option.items()
        }
    return out


class ScoringAgent(Agent):
    """Agent 7 - the decision engine's composite scoring and ranking pass."""

    name = "scoring"
    role = "Combines module scores into a ranked, weighted recommendation"

    def process(self, state: DecisionState) -> dict:
        scenario = self.scenario_of(state)
        modules = _rehydrate_modules(state.get("modules", {}))

        missing = [m for m in MODULES if m not in modules]
        if len(missing) == len(MODULES):
            raise ValueError("No evaluation modules produced results; cannot rank options.")

        ranking = rank_options(scenario, modules, state.get("weights"))
        winner = ranking.scores[0]
        runner_up = ranking.scores[1] if len(ranking.scores) > 1 else None

        payload = ranking.to_dict()
        payload["missing_modules"] = missing
        payload["runner_up_id"] = runner_up.option_id if runner_up else None

        detail = f"{winner.option_name} scores {winner.composite:.1f}/100"
        if runner_up:
            detail += (
                f", ahead of {runner_up.option_name} by {ranking.margin:.1f} points "
                f"({ranking.confidence_label.lower()} confidence)"
            )

        return {
            "ranking": payload,
            "_summary": f"Ranked {len(ranking.scores)} options; leader is {winner.option_name}",
            "_detail": detail,
        }


SYSTEM = """You are the lead advisor presenting a decision recommendation.
You are given a completed quantitative analysis. Do not invent numbers, do not
change the ranking, and do not hedge into vagueness. Explain the result in plain
language a busy executive can act on, and state the strongest case against the
recommendation honestly. Reply with strict JSON only."""

USER_TEMPLATE = """Decision: {question}
Recommended: {winner} (composite {composite:.1f}/100, {confidence} confidence)
Runner-up: {runner_up}
Margin: {margin:.1f} points

Module scores for the recommendation:
{module_lines}

Key evidence for the recommendation:
{evidence}

Sensitivity: {sensitivity}

Return JSON with keys:
{{
  "headline": "one sentence stating the recommendation and why",
  "rationale": ["3 bullets, each citing a specific module score or figure"],
  "counter_case": ["2 bullets, the strongest honest argument against"],
  "first_actions": ["3 concrete next steps for the first 30 days"],
  "watch_conditions": ["2 signals that should trigger revisiting this decision"]
}}"""


class ExplainerAgent(Agent):
    """Agent 8 - explainable-AI narration of the engine's verdict."""

    name = "explainer"
    role = "Narrates the recommendation, counter-case and next actions"

    def process(self, state: DecisionState) -> dict:
        scenario = self.scenario_of(state)
        ranking = state.get("ranking") or {}
        if not ranking.get("scores"):
            raise ValueError("Explainer ran before any ranking was produced.")

        scores = ranking["scores"]
        winner = scores[0]
        runner_up = scores[1] if len(scores) > 1 else None
        research = (state.get("research") or {}).get(winner["option_id"], {})
        projection = (state.get("projections") or {}).get(winner["option_id"], {})

        module_lines = "\n".join(
            f"- {c['label']}: {c['module_score']:.0f}/100 "
            f"(weight {c['weight']:.0%}, contributes {c['contribution']:.1f} pts) - {c['headline']}"
            for c in winner["contributions"]
        )
        evidence = "\n".join(f"- {s}" for s in research.get("supporting", [])) or "- n/a"
        sensitivity = "; ".join(
            f"{MODULE_LABELS[m]}: {v}" for m, v in (ranking.get("sensitivity") or {}).items()
        )

        raw = self.ask(
            SYSTEM,
            USER_TEMPLATE.format(
                question=state["question"],
                winner=winner["option_name"],
                composite=winner["composite"],
                confidence=ranking.get("confidence_label", "unknown"),
                runner_up=runner_up["option_name"] if runner_up else "none",
                margin=ranking.get("margin", 0.0),
                module_lines=module_lines,
                evidence=evidence,
                sensitivity=sensitivity or "not computed",
            ),
        )
        parsed = parse_json_object(raw) or {}
        fallback = self._deterministic(state, scenario, ranking, projection, research)

        explanation = {
            "headline": parsed.get("headline") or fallback["headline"],
            "rationale": self._clean(parsed.get("rationale")) or fallback["rationale"],
            "counter_case": self._clean(parsed.get("counter_case")) or fallback["counter_case"],
            "first_actions": self._clean(parsed.get("first_actions")) or fallback["first_actions"],
            "watch_conditions": self._clean(parsed.get("watch_conditions"))
            or fallback["watch_conditions"],
            "score_attribution": [
                {
                    "module": c["module"],
                    "label": c["label"],
                    "module_score": c["module_score"],
                    "weight": c["weight"],
                    "points": c["contribution"],
                    "share": c["share_of_total"],
                }
                for c in winner["contributions"]
            ],
            "margin_explanation": self._margin_text(ranking, winner, runner_up),
            "source": "llm" if parsed else "deterministic",
        }

        return {
            "explanation": explanation,
            "_summary": f"Recommendation explained: {winner['option_name']}",
            "_detail": explanation["headline"],
        }

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _clean(value) -> list[str]:
        if isinstance(value, str):
            return bullet_lines(value)
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        return []

    @staticmethod
    def _margin_text(ranking: dict, winner: dict, runner_up: dict | None) -> str:
        if not runner_up:
            return "Only one option was evaluated, so no comparison was possible."
        margin = ranking.get("margin", 0.0)
        if margin < 3:
            return (
                f"{winner['option_name']} and {runner_up['option_name']} are within "
                f"{margin:.1f} points - effectively a tie. Treat the choice as driven by "
                f"factors outside this model."
            )
        deltas = {
            c["module"]: c["contribution"]
            - next(
                (r["contribution"] for r in runner_up["contributions"] if r["module"] == c["module"]),
                0.0,
            )
            for c in winner["contributions"]
        }
        driver = max(deltas, key=deltas.get)
        return (
            f"{winner['option_name']} leads by {margin:.1f} points; the largest single source "
            f"of that gap is {MODULE_LABELS.get(driver, driver)} "
            f"(+{deltas[driver]:.1f} points against {runner_up['option_name']})."
        )

    @staticmethod
    def _deterministic(state, scenario, ranking: dict, projection: dict, research: dict) -> dict:
        winner = ranking["scores"][0]
        option = scenario.option(winner["option_id"])
        top = max(winner["contributions"], key=lambda c: c["module_score"])
        low = min(winner["contributions"], key=lambda c: c["module_score"])
        # What actually won it: the module contributing the most weighted points,
        # which is not always the module with the highest raw score.
        decisive = max(winner["contributions"], key=lambda c: c["contribution"])
        npv = projection.get("npv")
        payback = projection.get("payback_years")

        rationale = [
            f"{top['label']} is the strongest dimension at {top['module_score']:.0f}/100, "
            f"contributing {top['contribution']:.1f} of the {winner['composite']:.1f} composite points.",
        ]
        if npv is not None:
            rationale.append(
                f"Five-year NPV of {money(npv)} at a {state['discount_rate']:.0%} discount rate"
                + (f", paying back in {payback:.1f} years." if payback else ", with no payback inside the horizon.")
            )
        weight_summary = " / ".join(
            "{0} {1:.0%}".format(c["label"], c["weight"]) for c in winner["contributions"]
        )
        rationale.append(
            f"Weighted at {weight_summary}, the ranking reflects the stated priorities."
        )

        worst_risk = max(option.risks, key=lambda r: r.exposure) if option.risks else None
        checkpoint = max(1, option.time_to_value_months // 3)
        checkpoint_text = f"{checkpoint} month" + ("" if checkpoint == 1 else "s")
        counter = [
            f"{low['label']} is the weak point at {low['module_score']:.0f}/100 - {low['headline']}.",
        ]
        if worst_risk:
            counter.append(
                f"'{worst_risk.name}' carries {worst_risk.exposure}/25 exposure; "
                f"mitigation depends on: {worst_risk.mitigation or 'no plan recorded'}."
            )

        return {
            "headline": (
                f"Recommend {option.name}: {decisive['label'].lower()} contributes the most "
                f"({decisive['contribution']:.1f} of {winner['composite']:.1f} points), giving it a "
                f"{ranking.get('margin', 0):.1f}-point lead "
                f"({ranking.get('confidence_label', 'unknown').lower()} confidence)."
            ),
            "rationale": rationale,
            "counter_case": counter,
            "first_actions": [
                f"Validate the benefit assumption behind {option.name} with a two-week data pull.",
                (
                    f"Stand up mitigation for '{worst_risk.name}' before committing budget."
                    if worst_risk
                    else "Document the top three risks before committing budget."
                ),
                f"Set a checkpoint at {checkpoint_text} against the success criteria.",
            ],
            "watch_conditions": [
                f"Realised benefits tracking more than 15% below the {money(option.financials.annual_benefit)} plan.",
                (research.get("verify") or ["A material change in the cost assumptions."])[0],
            ],
        }
