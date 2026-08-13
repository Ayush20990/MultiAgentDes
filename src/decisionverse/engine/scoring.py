"""Explainable weighted scoring and ranking.

The composite score is a plain weighted sum of the four module scores. That
choice is deliberate: every point in the final number can be traced back to a
module, and every module score back to its drivers. Nothing in the pipeline is a
black box.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from decisionverse.engine.modules import ModuleResult
from decisionverse.scenarios import MODULE_LABELS, MODULES, Scenario
from decisionverse.utils import normalise_weights


@dataclass
class Contribution:
    """How much one module contributed to an option's composite score."""

    module: str
    label: str
    module_score: float
    weight: float
    contribution: float
    share_of_total: float
    headline: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DecisionScore:
    """An option's composite result and the evidence behind it."""

    option_id: str
    option_name: str
    composite: float
    rank: int = 0
    contributions: list[Contribution] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    swing_factor: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["contributions"] = [c.to_dict() for c in self.contributions]
        return data


@dataclass
class RankingResult:
    """The engine's full verdict on a scenario."""

    scores: list[DecisionScore]
    weights: dict[str, float]
    winner_id: str
    margin: float
    confidence: float
    confidence_label: str
    sensitivity: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "scores": [s.to_dict() for s in self.scores],
            "weights": self.weights,
            "winner_id": self.winner_id,
            "margin": self.margin,
            "confidence": self.confidence,
            "confidence_label": self.confidence_label,
            "sensitivity": self.sensitivity,
        }


def _confidence(margin: float, spread: float) -> tuple[float, str]:
    """Confidence in the ranking, from the winner's margin over the runner-up.

    A 20-point margin is treated as decisive; a sub-3-point margin means the
    engine is effectively calling a tie and says so.
    """
    raw = min(1.0, margin / 20.0)
    # A tightly clustered field means the weights are doing most of the work,
    # which should temper confidence further.
    if spread < 10:
        raw *= 0.75
    pct = round(raw * 100, 1)
    if margin < 3:
        label = "Too close to call"
    elif pct >= 70:
        label = "High"
    elif pct >= 40:
        label = "Moderate"
    else:
        label = "Low"
    return pct, label


def _sensitivity(
    module_results: dict[str, dict[str, ModuleResult]],
    scenario: Scenario,
    weights: dict[str, float],
    winner_id: str,
) -> dict[str, str]:
    """Find which weight changes would flip the recommendation.

    For each module, push its weight to 0 and to double, renormalise, and see
    whether the winner survives. This is the honest way to answer "how much does
    this answer depend on my priorities?".
    """
    out: dict[str, str] = {}
    for module in MODULES:
        flipped: list[str] = []
        for label, factor in (("ignored", 0.0), ("doubled", 2.0)):
            trial = normalise_weights({**weights, module: weights.get(module, 0.0) * factor})
            best_id, best_score = "", float("-inf")
            for opt in scenario.options:
                total = sum(
                    module_results[m][opt.id].score * trial.get(m, 0.0)
                    for m in MODULES
                    if m in module_results
                )
                if total > best_score:
                    best_id, best_score = opt.id, total
            if best_id != winner_id:
                flipped.append(f"{label} -> {scenario.option(best_id).name}")
        out[module] = (
            "; ".join(flipped) if flipped else "recommendation holds under both stress tests"
        )
    return out


def rank_options(
    scenario: Scenario,
    module_results: dict[str, dict[str, ModuleResult]],
    weights: dict[str, float] | None = None,
) -> RankingResult:
    """Combine module scores into a ranked, explained recommendation.

    ``module_results`` is ``{module_name: {option_id: ModuleResult}}``.
    """
    weights = normalise_weights(weights or scenario.module_weights)
    active_modules = [m for m in MODULES if m in module_results]

    scores: list[DecisionScore] = []
    for opt in scenario.options:
        contributions: list[Contribution] = []
        composite = 0.0
        for module in active_modules:
            result = module_results[module][opt.id]
            weight = weights.get(module, 0.0)
            contribution = result.score * weight
            composite += contribution
            contributions.append(
                Contribution(
                    module=module,
                    label=MODULE_LABELS[module],
                    module_score=round(result.score, 2),
                    weight=round(weight, 3),
                    contribution=round(contribution, 2),
                    share_of_total=0.0,  # filled in once the composite is known
                    headline=result.headline,
                )
            )
        for c in contributions:
            c.share_of_total = round(c.contribution / composite, 3) if composite else 0.0

        ranked_contribs = sorted(contributions, key=lambda c: c.module_score, reverse=True)
        scores.append(
            DecisionScore(
                option_id=opt.id,
                option_name=opt.name,
                composite=round(composite, 2),
                contributions=contributions,
                strengths=[
                    f"{c.label}: {c.module_score:.0f}/100 - {c.headline}"
                    for c in ranked_contribs
                    if c.module_score >= 60
                ],
                weaknesses=[
                    f"{c.label}: {c.module_score:.0f}/100 - {c.headline}"
                    for c in reversed(ranked_contribs)
                    if c.module_score < 45
                ],
                swing_factor=ranked_contribs[0].label if ranked_contribs else "",
            )
        )

    scores.sort(key=lambda s: s.composite, reverse=True)
    for position, score in enumerate(scores, start=1):
        score.rank = position

    winner = scores[0]
    margin = round(winner.composite - scores[1].composite, 2) if len(scores) > 1 else 0.0
    spread = round(scores[0].composite - scores[-1].composite, 2) if len(scores) > 1 else 0.0
    confidence, label = _confidence(margin, spread)

    return RankingResult(
        scores=scores,
        weights=weights,
        winner_id=winner.option_id,
        margin=margin,
        confidence=confidence,
        confidence_label=label,
        sensitivity=_sensitivity(module_results, scenario, weights, winner.option_id),
    )
