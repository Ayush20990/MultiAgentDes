"""Five-year financial projection model.

Year 0 carries the up-front cost; years 1..N carry benefits (ramped and grown)
net of operating costs (also grown). From that cash-flow series the model
derives NPV, IRR, discounted payback, ROI and a simple sensitivity band.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from decisionverse.scenarios import Financials, Option, Scenario


@dataclass
class YearRow:
    """One row of the projection table."""

    year: int
    benefit: float
    cost: float
    net_cash_flow: float
    discount_factor: float
    discounted_cash_flow: float
    cumulative_cash_flow: float
    cumulative_discounted: float


@dataclass
class ProjectionResult:
    """Full projection for a single option."""

    option_id: str
    option_name: str
    horizon_years: int
    discount_rate: float
    rows: list[YearRow] = field(default_factory=list)
    npv: float = 0.0
    irr: float | None = None
    roi: float = 0.0
    payback_years: float | None = None
    total_investment: float = 0.0
    total_net: float = 0.0
    npv_low: float = 0.0
    npv_high: float = 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["rows"] = [asdict(r) if not isinstance(r, dict) else r for r in self.rows]
        return data

    @property
    def cash_flows(self) -> list[float]:
        return [r.net_cash_flow for r in self.rows]


def _cash_flow_series(fin: Financials, horizon: int) -> list[float]:
    """Nominal net cash flow for years 0..horizon."""
    flows = [-fin.initial_cost]
    ramp_years = max(0.25, fin.ramp_years)
    for year in range(1, horizon + 1):
        ramp = min(1.0, year / ramp_years)
        benefit = fin.annual_benefit * ramp * (1 + fin.benefit_growth) ** (year - 1)
        cost = fin.annual_cost * (1 + fin.cost_growth) ** (year - 1)
        net = benefit - cost
        if year == horizon:
            net += fin.salvage_value
        flows.append(net)
    return flows


def _npv(flows: list[float], rate: float) -> float:
    return sum(cf / (1 + rate) ** i for i, cf in enumerate(flows))


def _irr(flows: list[float], low: float = -0.95, high: float = 50.0) -> float | None:
    """Bisection IRR.

    The upper bound is deliberately generous (5000%): low-capital options with
    immediate returns genuinely have enormous IRRs, and a tighter band would
    report them as "no IRR" alongside options that never pay back at all.
    Returns ``None`` only when the series truly never crosses zero.
    """
    f_low, f_high = _npv(flows, low), _npv(flows, high)
    if f_low * f_high > 0:
        return None
    for _ in range(200):
        mid = (low + high) / 2
        f_mid = _npv(flows, mid)
        if abs(f_mid) < 1e-6:
            return mid
        if f_low * f_mid < 0:
            high, f_high = mid, f_mid
        else:
            low, f_low = mid, f_mid
    return (low + high) / 2


def _payback(cumulative: list[float]) -> float | None:
    """Discounted payback in years, linearly interpolated inside the crossing year."""
    for idx in range(1, len(cumulative)):
        if cumulative[idx] >= 0:
            prev = cumulative[idx - 1]
            gained = cumulative[idx] - prev
            if gained <= 0:
                return float(idx)
            return (idx - 1) + (-prev / gained)
    return None


def project_option(
    option: Option,
    horizon_years: int = 5,
    discount_rate: float = 0.10,
) -> ProjectionResult:
    """Build the full projection for one option."""
    fin = option.financials
    flows = _cash_flow_series(fin, horizon_years)

    rows: list[YearRow] = []
    cum, cum_disc = 0.0, 0.0
    for year, net in enumerate(flows):
        ramp = min(1.0, year / max(0.25, fin.ramp_years)) if year else 0.0
        benefit = (
            fin.annual_benefit * ramp * (1 + fin.benefit_growth) ** (year - 1) if year else 0.0
        )
        if year == horizon_years:
            benefit += fin.salvage_value
        cost = (
            fin.annual_cost * (1 + fin.cost_growth) ** (year - 1) if year else fin.initial_cost
        )
        factor = 1 / (1 + discount_rate) ** year
        disc = net * factor
        cum += net
        cum_disc += disc
        rows.append(
            YearRow(
                year=year,
                benefit=round(benefit, 2),
                cost=round(cost, 2),
                net_cash_flow=round(net, 2),
                discount_factor=round(factor, 4),
                discounted_cash_flow=round(disc, 2),
                cumulative_cash_flow=round(cum, 2),
                cumulative_discounted=round(cum_disc, 2),
            )
        )

    npv = _npv(flows, discount_rate)
    irr = _irr(flows)
    payback = _payback([r.cumulative_discounted for r in rows])
    total_investment = fin.initial_cost + sum(r.cost for r in rows[1:])
    total_net = sum(flows)
    roi = total_net / total_investment if total_investment else 0.0

    # Sensitivity band: benefits +/-15%, the dominant source of forecast error.
    low_fin = Financials(**{**fin.to_dict(), "annual_benefit": fin.annual_benefit * 0.85})
    high_fin = Financials(**{**fin.to_dict(), "annual_benefit": fin.annual_benefit * 1.15})

    return ProjectionResult(
        option_id=option.id,
        option_name=option.name,
        horizon_years=horizon_years,
        discount_rate=discount_rate,
        rows=rows,
        npv=round(npv, 2),
        irr=round(irr, 4) if irr is not None else None,
        roi=round(roi, 4),
        payback_years=round(payback, 2) if payback is not None else None,
        total_investment=round(total_investment, 2),
        total_net=round(total_net, 2),
        npv_low=round(_npv(_cash_flow_series(low_fin, horizon_years), discount_rate), 2),
        npv_high=round(_npv(_cash_flow_series(high_fin, horizon_years), discount_rate), 2),
    )


def project_scenario(scenario: Scenario) -> dict[str, ProjectionResult]:
    """Project every option in a scenario, keyed by option id."""
    return {
        opt.id: project_option(opt, scenario.horizon_years, scenario.discount_rate)
        for opt in scenario.options
    }
