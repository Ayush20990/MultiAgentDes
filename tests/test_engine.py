"""Tests for the deterministic decision engine."""

from __future__ import annotations

import pytest

from decisionverse.engine.modules import (
    run_feasibility_module,
    run_financial_module,
    run_risk_module,
    run_strategic_module,
)
from decisionverse.engine.projections import project_option, project_scenario
from decisionverse.engine.scoring import rank_options
from decisionverse.scenarios import (
    MODULES,
    SCENARIOS,
    Financials,
    Option,
    Risk,
    Scenario,
    get_scenario,
)
from decisionverse.utils import min_max_scale, normalise_weights, parse_json_object


# --------------------------------------------------------------------------- #
# Projections
# --------------------------------------------------------------------------- #
def test_projection_horizon_and_year_zero():
    option = Option(
        id="x",
        name="X",
        summary="",
        financials=Financials(initial_cost=1000, annual_cost=100, annual_benefit=500),
    )
    proj = project_option(option, horizon_years=5, discount_rate=0.10)
    assert len(proj.rows) == 6  # year 0 plus five projected years
    assert proj.rows[0].year == 0
    assert proj.rows[0].net_cash_flow == -1000


def test_npv_matches_manual_calculation():
    """Flat 400/yr net for 5 years on a 1000 outlay at 10%."""
    option = Option(
        id="x",
        name="X",
        summary="",
        financials=Financials(
            initial_cost=1000, annual_cost=100, annual_benefit=500, cost_growth=0.0
        ),
    )
    proj = project_option(option, horizon_years=5, discount_rate=0.10)
    expected = -1000 + sum(400 / (1.10**y) for y in range(1, 6))
    assert proj.npv == pytest.approx(expected, abs=0.5)


def test_payback_is_none_when_never_recovered():
    option = Option(
        id="x",
        name="X",
        summary="",
        financials=Financials(initial_cost=100_000, annual_cost=500, annual_benefit=100),
    )
    proj = project_option(option, horizon_years=5)
    assert proj.payback_years is None
    assert proj.npv < 0


def test_irr_none_for_always_negative_series():
    option = Option(
        id="x",
        name="X",
        summary="",
        financials=Financials(initial_cost=5_000, annual_cost=1_000, annual_benefit=0),
    )
    assert project_option(option, horizon_years=5).irr is None


def test_ramp_delays_benefit_recognition():
    fast = Option(
        id="f", name="F", summary="",
        financials=Financials(initial_cost=0, annual_benefit=1000, ramp_years=1.0),
    )
    slow = Option(
        id="s", name="S", summary="",
        financials=Financials(initial_cost=0, annual_benefit=1000, ramp_years=3.0),
    )
    assert project_option(fast).npv > project_option(slow).npv


def test_sensitivity_band_brackets_the_central_npv():
    proj = project_option(get_scenario("build_vs_buy").options[0])
    assert proj.npv_low < proj.npv < proj.npv_high


# --------------------------------------------------------------------------- #
# Modules
# --------------------------------------------------------------------------- #
def test_all_module_scores_stay_in_range():
    for scenario in SCENARIOS.values():
        projections = project_scenario(scenario)
        results = {
            "financial": run_financial_module(scenario, projections),
            "risk": run_risk_module(scenario),
            "strategic": run_strategic_module(scenario),
            "feasibility": run_feasibility_module(scenario),
        }
        for module, per_option in results.items():
            assert set(per_option) == {o.id for o in scenario.options}
            for result in per_option.values():
                assert 0.0 <= result.score <= 100.0, f"{scenario.id}/{module} out of range"
                assert result.drivers, f"{scenario.id}/{module} produced no drivers"


def test_lower_risk_option_scores_higher():
    scenario = Scenario(
        id="t", title="t", question="t", domain="t", context="t",
        options=[
            Option(
                id="safe", name="Safe", summary="", financials=Financials(),
                risks=[Risk("minor", 1, 1)], reversibility=5,
            ),
            Option(
                id="risky", name="Risky", summary="", financials=Financials(),
                risks=[Risk("severe", 5, 5)], reversibility=1,
            ),
        ],
    )
    results = run_risk_module(scenario)
    assert results["safe"].score > results["risky"].score


def test_feasibility_penalises_slow_time_to_value():
    def make(months: int) -> Option:
        return Option(
            id=f"o{months}", name=f"O{months}", summary="", financials=Financials(),
            feasibility={"a": 5, "b": 5}, time_to_value_months=months,
        )

    scenario = Scenario(
        id="t", title="t", question="t", domain="t", context="t",
        options=[make(3), make(36)],
        feasibility_weights={"a": 0.5, "b": 0.5},
    )
    results = run_feasibility_module(scenario)
    assert results["o3"].score > results["o36"].score


def test_module_driver_points_sum_to_score():
    scenario = get_scenario("pricing_model")
    results = run_risk_module(scenario)
    for result in results.values():
        total = sum(d.points for d in result.drivers)
        assert result.score == pytest.approx(max(0.0, min(100.0, total)), abs=0.01)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def _module_results(scenario: Scenario) -> dict:
    projections = project_scenario(scenario)
    return {
        "financial": run_financial_module(scenario, projections),
        "risk": run_risk_module(scenario),
        "strategic": run_strategic_module(scenario),
        "feasibility": run_feasibility_module(scenario),
    }


def test_ranking_is_ordered_and_composite_matches_contributions():
    scenario = get_scenario("cloud_migration")
    ranking = rank_options(scenario, _module_results(scenario))

    composites = [s.composite for s in ranking.scores]
    assert composites == sorted(composites, reverse=True)
    assert [s.rank for s in ranking.scores] == [1, 2, 3]
    assert ranking.winner_id == ranking.scores[0].option_id

    for score in ranking.scores:
        assert score.composite == pytest.approx(
            sum(c.contribution for c in score.contributions), abs=0.05
        )


def test_weights_are_normalised_and_change_the_outcome():
    scenario = get_scenario("career_switch")
    modules = _module_results(scenario)

    ranking = rank_options(scenario, modules, {"financial": 10, "risk": 10, "strategic": 10, "feasibility": 10})
    assert sum(ranking.weights.values()) == pytest.approx(1.0)
    assert all(w == pytest.approx(0.25) for w in ranking.weights.values())

    finance_only = rank_options(
        scenario, modules, {"financial": 1.0, "risk": 0.0, "strategic": 0.0, "feasibility": 0.0}
    )
    best_financially = max(modules["financial"].values(), key=lambda r: r.score).option_id
    assert finance_only.winner_id == best_financially


def test_sensitivity_covers_every_module():
    scenario = get_scenario("market_expansion")
    ranking = rank_options(scenario, _module_results(scenario))
    assert set(ranking.sensitivity) == set(MODULES)
    assert all(isinstance(v, str) and v for v in ranking.sensitivity.values())


def test_confidence_flags_a_near_tie():
    scenario = Scenario(
        id="t", title="t", question="t", domain="t", context="t",
        options=[
            Option(id="a", name="A", summary="", financials=Financials(annual_benefit=1000)),
            Option(id="b", name="B", summary="", financials=Financials(annual_benefit=1000)),
        ],
    )
    ranking = rank_options(scenario, _module_results(scenario))
    assert ranking.margin < 3
    assert ranking.confidence_label == "Too close to call"


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def test_min_max_scale_handles_identical_values():
    assert min_max_scale([7.0, 7.0, 7.0]) == [52.5, 52.5, 52.5]


def test_min_max_scale_inverts():
    normal = min_max_scale([1.0, 5.0])
    inverted = min_max_scale([1.0, 5.0], invert=True)
    assert normal[0] < normal[1]
    assert inverted[0] > inverted[1]


def test_normalise_weights_handles_all_zero():
    assert normalise_weights({"a": 0, "b": 0}) == {"a": 0.5, "b": 0.5}


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Sure, here you go:\n{"a": 1}\nHope that helps.',
    ],
)
def test_parse_json_object_tolerates_model_formatting(raw):
    assert parse_json_object(raw) == {"a": 1}


@pytest.mark.parametrize("raw", ["", "no json here", "[1, 2, 3]"])
def test_parse_json_object_returns_none_on_failure(raw):
    assert parse_json_object(raw) is None


# --------------------------------------------------------------------------- #
# Scenario data integrity
# --------------------------------------------------------------------------- #
def test_shipped_scenarios_are_well_formed():
    assert len(SCENARIOS) >= 6
    for scenario in SCENARIOS.values():
        assert len(scenario.options) >= 2
        assert len({o.id for o in scenario.options}) == len(scenario.options)
        assert set(scenario.module_weights) == set(MODULES)
        for option in scenario.options:
            assert option.risks, f"{scenario.id}/{option.id} has no risks"
            assert option.strategic and option.feasibility
            assert all(1 <= r <= 5 for r in option.strategic.values())
            assert all(1 <= r <= 5 for r in option.feasibility.values())
            assert all(1 <= r.severity <= 5 and 1 <= r.likelihood <= 5 for r in option.risks)
            # Weight keys must line up with the criteria the options are rated on.
            if scenario.strategic_weights:
                assert set(option.strategic) <= set(scenario.strategic_weights)
            if scenario.feasibility_weights:
                assert set(option.feasibility) <= set(scenario.feasibility_weights)


def test_get_scenario_rejects_unknown_id():
    with pytest.raises(KeyError):
        get_scenario("does_not_exist")
