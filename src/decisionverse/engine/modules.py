"""The four evaluation modules of the decision engine.

Each module turns raw scenario data into a 0-100 score for every option, plus an
itemised list of drivers explaining how that score was reached. The drivers are
what the explainability layer renders - no score is ever reported without the
components that produced it.

Modules deliberately score *relative to the option set*: a 5-year NPV is only
"good" compared to the alternatives on the table.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from decisionverse.engine.projections import ProjectionResult
from decisionverse.scenarios import Option, Scenario
from decisionverse.utils import clamp, min_max_scale, normalise_weights, weighted_mean


@dataclass
class ScoreDriver:
    """One explainable component of a module score."""

    label: str
    raw_value: str  # human-readable raw measurement
    points: float  # points contributed to the 0-100 module score
    weight: float  # share of the module score this component controls
    direction: str  # "positive" | "negative" | "neutral"
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ModuleResult:
    """A module's verdict on one option."""

    module: str
    option_id: str
    score: float
    drivers: list[ScoreDriver] = field(default_factory=list)
    metrics: dict[str, float | None] = field(default_factory=dict)
    headline: str = ""

    def to_dict(self) -> dict:
        return {
            "module": self.module,
            "option_id": self.option_id,
            "score": self.score,
            "headline": self.headline,
            "metrics": self.metrics,
            "drivers": [d.to_dict() for d in self.drivers],
        }


# --------------------------------------------------------------------------- #
# Module 1 - Financial viability
# --------------------------------------------------------------------------- #
# NPV dominates, but an option that only pays back in year 4.9 is materially
# worse than one that pays back in year 2, which is what the payback term
# captures.
FINANCIAL_WEIGHTS = {"npv": 0.50, "payback": 0.30, "roi": 0.20}


def run_financial_module(
    scenario: Scenario,
    projections: dict[str, ProjectionResult],
) -> dict[str, ModuleResult]:
    """Score options on NPV, discounted payback and ROI over the horizon."""
    options = scenario.options
    horizon = scenario.horizon_years

    npvs = [projections[o.id].npv for o in options]
    rois = [projections[o.id].roi for o in options]
    # Options that never pay back are treated as paying back just past the
    # horizon, so they rank last without being excluded from the scale.
    paybacks = [
        projections[o.id].payback_years
        if projections[o.id].payback_years is not None
        else horizon + 2.0
        for o in options
    ]

    npv_scaled = min_max_scale(npvs)
    roi_scaled = min_max_scale(rois)
    payback_scaled = min_max_scale(paybacks, invert=True)

    results: dict[str, ModuleResult] = {}
    for idx, opt in enumerate(options):
        proj = projections[opt.id]
        drivers = [
            ScoreDriver(
                label="Net present value",
                raw_value=f"{proj.npv:,.0f} {scenario.currency}",
                points=round(npv_scaled[idx] * FINANCIAL_WEIGHTS["npv"], 2),
                weight=FINANCIAL_WEIGHTS["npv"],
                direction="positive" if proj.npv > 0 else "negative",
                note=f"Discounted at {scenario.discount_rate:.0%} over {horizon} years.",
            ),
            ScoreDriver(
                label="Discounted payback",
                raw_value=(
                    f"{proj.payback_years:.1f} yrs"
                    if proj.payback_years is not None
                    else f"beyond {horizon} yrs"
                ),
                points=round(payback_scaled[idx] * FINANCIAL_WEIGHTS["payback"], 2),
                weight=FINANCIAL_WEIGHTS["payback"],
                direction="positive" if proj.payback_years is not None else "negative",
                note="Capital tied up for longer is capital unavailable elsewhere.",
            ),
            ScoreDriver(
                label="Return on investment",
                raw_value=f"{proj.roi:.0%}",
                points=round(roi_scaled[idx] * FINANCIAL_WEIGHTS["roi"], 2),
                weight=FINANCIAL_WEIGHTS["roi"],
                direction="positive" if proj.roi > 0 else "negative",
                note="Total net cash flow divided by total capital deployed.",
            ),
        ]
        score = clamp(sum(d.points for d in drivers))
        results[opt.id] = ModuleResult(
            module="financial",
            option_id=opt.id,
            score=round(score, 2),
            drivers=drivers,
            metrics={
                "npv": proj.npv,
                "irr": proj.irr,
                "roi": proj.roi,
                "payback_years": proj.payback_years,
                "total_investment": proj.total_investment,
                "npv_low": proj.npv_low,
                "npv_high": proj.npv_high,
            },
            headline=(
                f"NPV {proj.npv:,.0f} with "
                + (
                    f"payback in {proj.payback_years:.1f} years"
                    if proj.payback_years is not None
                    else f"no payback inside {horizon} years"
                )
            ),
        )
    return results


# --------------------------------------------------------------------------- #
# Module 2 - Risk exposure
# --------------------------------------------------------------------------- #
def run_risk_module(scenario: Scenario) -> dict[str, ModuleResult]:
    """Score options on aggregate risk exposure and reversibility.

    Exposure uses the mean of ``severity x likelihood`` (max 25) rather than the
    sum, so an option is not punished merely for having been documented in more
    detail than its rivals. The single worst risk is then applied as a separate
    penalty, because one catastrophic risk is not offset by several mild ones.
    """
    results: dict[str, ModuleResult] = {}
    for opt in scenario.options:
        risks = opt.risks
        if risks:
            mean_exposure = sum(r.exposure for r in risks) / len(risks)
            worst = max(risks, key=lambda r: r.exposure)
        else:
            mean_exposure, worst = 0.0, None

        base = 100.0 * (1 - mean_exposure / 25.0)
        # Worst-case penalty: up to 18 points for a 5x5 risk.
        tail_penalty = (worst.exposure / 25.0) * 18.0 if worst else 0.0
        # Reversibility credit: a one-way door (1) earns nothing, trivially
        # undone (5) earns 12 points back.
        reversibility_credit = (opt.reversibility - 1) / 4.0 * 12.0

        drivers = [
            ScoreDriver(
                label="Aggregate risk exposure",
                raw_value=f"{mean_exposure:.1f}/25 mean severity x likelihood",
                points=round(base * 0.80, 2),
                weight=0.80,
                direction="negative" if mean_exposure > 10 else "positive",
                note=f"Across {len(risks)} identified risks.",
            ),
            ScoreDriver(
                label="Worst-case risk",
                raw_value=(f"{worst.name} ({worst.exposure}/25)" if worst else "none logged"),
                points=round(-tail_penalty, 2),
                weight=0.18,
                direction="negative" if tail_penalty > 6 else "neutral",
                note=(worst.mitigation or "No mitigation recorded.") if worst else "",
            ),
            ScoreDriver(
                label="Reversibility",
                raw_value=f"{opt.reversibility}/5",
                points=round(reversibility_credit, 2),
                weight=0.12,
                direction="positive" if opt.reversibility >= 4 else "negative",
                note="Cheap-to-undo decisions carry less risk at the same exposure.",
            ),
        ]
        score = clamp(sum(d.points for d in drivers))
        results[opt.id] = ModuleResult(
            module="risk",
            option_id=opt.id,
            score=round(score, 2),
            drivers=drivers,
            metrics={
                "mean_exposure": round(mean_exposure, 2),
                "max_exposure": float(worst.exposure) if worst else 0.0,
                "risk_count": float(len(risks)),
                "reversibility": float(opt.reversibility),
            },
            headline=(
                f"Top risk: {worst.name} ({worst.severity}x{worst.likelihood})"
                if worst
                else "No material risks logged"
            ),
        )
    return results


# --------------------------------------------------------------------------- #
# Modules 3 & 4 - Strategic alignment and execution feasibility
# --------------------------------------------------------------------------- #
def _rating_module(
    scenario: Scenario,
    module: str,
    ratings_of: str,
    weights: dict[str, float],
    time_penalty: bool,
) -> dict[str, ModuleResult]:
    """Shared machinery for the two 1-5 rating modules."""
    weights = normalise_weights(weights) if weights else {}
    results: dict[str, ModuleResult] = {}

    for opt in scenario.options:
        ratings: dict[str, int] = getattr(opt, ratings_of) or {}
        if not weights:
            equal = 1.0 / len(ratings) if ratings else 0.0
            active = {k: equal for k in ratings}
        else:
            active = normalise_weights({k: weights.get(k, 0.0) for k in ratings}) if ratings else {}

        drivers: list[ScoreDriver] = []
        for criterion, rating in ratings.items():
            weight = active.get(criterion, 0.0)
            # 1..5 maps onto 0..100 before weighting.
            points = (rating - 1) / 4.0 * 100.0 * weight
            drivers.append(
                ScoreDriver(
                    label=criterion.replace("_", " ").title(),
                    raw_value=f"{rating}/5",
                    points=round(points, 2),
                    weight=round(weight, 3),
                    direction="positive" if rating >= 4 else "negative" if rating <= 2 else "neutral",
                )
            )

        score = sum(d.points for d in drivers)

        if time_penalty:
            # Anything past a year starts costing feasibility points, capped at 15.
            months = opt.time_to_value_months
            penalty = min(15.0, max(0.0, (months - 6) / 24.0 * 15.0))
            drivers.append(
                ScoreDriver(
                    label="Time to value",
                    raw_value=f"{months} months",
                    points=round(-penalty, 2),
                    weight=0.15,
                    direction="negative" if penalty > 5 else "neutral",
                    note="Delivery risk compounds with elapsed time before first value.",
                )
            )
            score -= penalty

        score = clamp(score)
        best = max(ratings.items(), key=lambda kv: kv[1]) if ratings else None
        worst = min(ratings.items(), key=lambda kv: kv[1]) if ratings else None
        results[opt.id] = ModuleResult(
            module=module,
            option_id=opt.id,
            score=round(score, 2),
            drivers=drivers,
            metrics={
                "mean_rating": round(weighted_mean([(r, active.get(c, 0.0)) for c, r in ratings.items()]), 2)
                if ratings
                else 0.0,
                "criteria_count": float(len(ratings)),
                "time_to_value_months": float(opt.time_to_value_months),
            },
            headline=(
                f"Strongest on {best[0].replace('_', ' ')} ({best[1]}/5), "
                f"weakest on {worst[0].replace('_', ' ')} ({worst[1]}/5)"
                if best and worst
                else "No criteria rated"
            ),
        )
    return results


def run_strategic_module(scenario: Scenario) -> dict[str, ModuleResult]:
    """Score options against the scenario's strategic criteria."""
    return _rating_module(
        scenario,
        module="strategic",
        ratings_of="strategic",
        weights=scenario.strategic_weights,
        time_penalty=False,
    )


def run_feasibility_module(scenario: Scenario) -> dict[str, ModuleResult]:
    """Score options on how realistically the organisation can execute them."""
    return _rating_module(
        scenario,
        module="feasibility",
        ratings_of="feasibility",
        weights=scenario.feasibility_weights,
        time_penalty=True,
    )


def option_by_id(scenario: Scenario, option_id: str) -> Option:
    return scenario.option(option_id)
