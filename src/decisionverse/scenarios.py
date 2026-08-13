"""Decision scenarios and the data model every agent reads from.

A scenario bundles the question, the mutually exclusive options, the criteria
each evaluation module scores against, and the module weights that reflect what
the decision maker actually cares about.

Seven reference scenarios ship with the system; users can add their own at
runtime through :func:`register_scenario` or the dashboard's custom builder.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from decisionverse.utils import normalise_weights

# The four evaluation modules of the decision engine.
MODULES = ("financial", "risk", "strategic", "feasibility")

MODULE_LABELS = {
    "financial": "Financial Viability",
    "risk": "Risk Exposure",
    "strategic": "Strategic Alignment",
    "feasibility": "Execution Feasibility",
}


@dataclass
class Financials:
    """Cash-flow inputs for the 5-year projection module.

    All figures are in the same nominal currency unit. ``ramp_years`` models the
    fact that benefits rarely land at full value in year one.
    """

    initial_cost: float = 0.0
    annual_cost: float = 0.0
    annual_benefit: float = 0.0
    benefit_growth: float = 0.0  # compounding, e.g. 0.08 = +8%/yr
    cost_growth: float = 0.03
    ramp_years: float = 1.0
    salvage_value: float = 0.0  # recovered at the end of the horizon

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Risk:
    """A single named risk, scored on the classic severity x likelihood grid."""

    name: str
    severity: int  # 1 (annoyance) .. 5 (decision-ending)
    likelihood: int  # 1 (remote) .. 5 (near-certain)
    mitigation: str = ""

    @property
    def exposure(self) -> int:
        return self.severity * self.likelihood


@dataclass
class Option:
    """One course of action being evaluated."""

    id: str
    name: str
    summary: str
    financials: Financials
    risks: list[Risk] = field(default_factory=list)
    # criterion name -> rating 1..5 (5 = strongest)
    strategic: dict[str, int] = field(default_factory=dict)
    feasibility: dict[str, int] = field(default_factory=dict)
    time_to_value_months: int = 12
    reversibility: int = 3  # 1 = one-way door, 5 = trivially undone
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["financials"] = self.financials.to_dict()
        return data


@dataclass
class Scenario:
    """A complete decision problem."""

    id: str
    title: str
    question: str
    domain: str
    context: str
    options: list[Option]
    module_weights: dict[str, float] = field(
        default_factory=lambda: {
            "financial": 0.35,
            "risk": 0.25,
            "strategic": 0.25,
            "feasibility": 0.15,
        }
    )
    strategic_weights: dict[str, float] = field(default_factory=dict)
    feasibility_weights: dict[str, float] = field(default_factory=dict)
    horizon_years: int = 5
    discount_rate: float = 0.10
    currency: str = "USD"

    def option(self, option_id: str) -> Option:
        for opt in self.options:
            if opt.id == option_id:
                return opt
        raise KeyError(f"Unknown option '{option_id}' in scenario '{self.id}'")

    def normalised_weights(self) -> dict[str, float]:
        return normalise_weights(self.module_weights)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "question": self.question,
            "domain": self.domain,
            "context": self.context,
            "module_weights": self.module_weights,
            "strategic_weights": self.strategic_weights,
            "feasibility_weights": self.feasibility_weights,
            "horizon_years": self.horizon_years,
            "discount_rate": self.discount_rate,
            "currency": self.currency,
            "options": [o.to_dict() for o in self.options],
        }


# --------------------------------------------------------------------------- #
# Reference scenarios
# --------------------------------------------------------------------------- #
def _career_switch() -> Scenario:
    return Scenario(
        id="career_switch",
        title="Career Move After Graduation",
        question="Should I take the big-tech offer, join an early-stage startup, or stay for a master's?",
        domain="Personal / Career",
        context=(
            "A final-year engineering student holds three mutually exclusive paths. "
            "Figures are annual post-tax compensation net of living costs, in USD."
        ),
        module_weights={"financial": 0.30, "risk": 0.20, "strategic": 0.35, "feasibility": 0.15},
        strategic_weights={"skill_growth": 0.35, "network_quality": 0.25, "optionality": 0.25, "brand": 0.15},
        feasibility_weights={"offer_certainty": 0.4, "relocation_ease": 0.3, "workload_sustainability": 0.3},
        options=[
            Option(
                id="bigtech",
                name="Big-tech offer",
                summary="Platform engineering role at an established firm with a structured ladder.",
                financials=Financials(
                    initial_cost=4_000,
                    annual_cost=26_000,
                    annual_benefit=68_000,
                    benefit_growth=0.09,
                    cost_growth=0.04,
                    ramp_years=1.0,
                ),
                risks=[
                    Risk("Narrow, tooling-specific skill growth", 3, 4, "Rotate teams after 18 months"),
                    Risk("Layoff exposure in a downturn", 4, 2, "Keep 6-month runway"),
                    Risk("Slow promotion velocity", 2, 3, "Target internal mobility"),
                ],
                strategic={"skill_growth": 3, "network_quality": 4, "optionality": 4, "brand": 5},
                feasibility={"offer_certainty": 5, "relocation_ease": 4, "workload_sustainability": 4},
                time_to_value_months=1,
                reversibility=4,
            ),
            Option(
                id="startup",
                name="Early-stage startup",
                summary="Founding-engineer seat with meaningful equity and no safety net.",
                financials=Financials(
                    initial_cost=3_000,
                    annual_cost=24_000,
                    annual_benefit=52_000,
                    benefit_growth=0.22,
                    cost_growth=0.04,
                    ramp_years=1.5,
                    salvage_value=60_000,  # expected-value of equity at exit
                ),
                risks=[
                    Risk("Company fails within the horizon", 5, 3, "Negotiate accelerated vesting"),
                    Risk("Equity dilutes to near zero", 4, 3, "Insist on pro-rata rights"),
                    Risk("Burnout from sustained overload", 3, 4, "Hard cap on on-call weeks"),
                ],
                strategic={"skill_growth": 5, "network_quality": 3, "optionality": 3, "brand": 2},
                feasibility={"offer_certainty": 4, "relocation_ease": 3, "workload_sustainability": 2},
                time_to_value_months=2,
                reversibility=3,
            ),
            Option(
                id="masters",
                name="Master's degree",
                summary="Two-year funded research master's, deferring full-time income.",
                financials=Financials(
                    initial_cost=38_000,
                    annual_cost=18_000,
                    annual_benefit=34_000,
                    benefit_growth=0.28,
                    cost_growth=0.03,
                    ramp_years=2.5,
                ),
                risks=[
                    Risk("Two years of forgone compensation", 4, 5, "Secure a funded assistantship"),
                    Risk("Degree does not shift hiring outcomes", 3, 2, "Target research-heavy labs"),
                    Risk("Market conditions worsen by graduation", 3, 3, "Intern each summer"),
                ],
                strategic={"skill_growth": 5, "network_quality": 4, "optionality": 5, "brand": 4},
                feasibility={"offer_certainty": 3, "relocation_ease": 3, "workload_sustainability": 4},
                time_to_value_months=30,
                reversibility=2,
            ),
        ],
    )


def _cloud_migration() -> Scenario:
    return Scenario(
        id="cloud_migration",
        title="Infrastructure Migration Strategy",
        question="Should we lift-and-shift to the cloud, re-architect cloud-native, or stay on-prem?",
        domain="Engineering / Infrastructure",
        context=(
            "A 220-person SaaS company runs a monolith on ageing owned hardware. "
            "The lease on the primary data centre expires in 18 months."
        ),
        module_weights={"financial": 0.35, "risk": 0.30, "strategic": 0.20, "feasibility": 0.15},
        strategic_weights={"scalability": 0.35, "talent_appeal": 0.2, "vendor_independence": 0.2, "compliance_fit": 0.25},
        feasibility_weights={"team_readiness": 0.4, "tooling_maturity": 0.3, "downtime_tolerance": 0.3},
        options=[
            Option(
                id="lift_shift",
                name="Lift and shift",
                summary="Move VMs to managed cloud instances with minimal code change.",
                financials=Financials(
                    initial_cost=850_000,
                    annual_cost=1_450_000,
                    annual_benefit=1_720_000,
                    benefit_growth=0.06,
                    cost_growth=0.05,
                    ramp_years=1.0,
                ),
                risks=[
                    Risk("Cloud bill overruns without refactoring", 4, 4, "FinOps guardrails from day one"),
                    Risk("Monolith bottlenecks persist", 3, 4, "Carve out the hottest service"),
                    Risk("Migration weekend outage", 4, 2, "Dual-run for one billing cycle"),
                ],
                strategic={"scalability": 3, "talent_appeal": 3, "vendor_independence": 2, "compliance_fit": 4},
                feasibility={"team_readiness": 4, "tooling_maturity": 5, "downtime_tolerance": 3},
                time_to_value_months=9,
                reversibility=3,
            ),
            Option(
                id="cloud_native",
                name="Re-architect cloud-native",
                summary="Decompose into services on managed Kubernetes with autoscaling.",
                financials=Financials(
                    initial_cost=2_400_000,
                    annual_cost=1_150_000,
                    annual_benefit=2_260_000,
                    benefit_growth=0.14,
                    cost_growth=0.04,
                    ramp_years=2.5,
                ),
                risks=[
                    Risk("Re-architecture overruns schedule", 4, 4, "Strangler-fig, service by service"),
                    Risk("Distributed-systems complexity", 4, 3, "Invest in tracing before splitting"),
                    Risk("Feature freeze frustrates sales", 3, 3, "Reserve 30% capacity for roadmap"),
                ],
                strategic={"scalability": 5, "talent_appeal": 5, "vendor_independence": 3, "compliance_fit": 4},
                feasibility={"team_readiness": 2, "tooling_maturity": 4, "downtime_tolerance": 4},
                time_to_value_months=24,
                reversibility=1,
            ),
            Option(
                id="stay_onprem",
                name="Renew on-prem",
                summary="Refresh hardware and renew the data-centre lease for five years.",
                financials=Financials(
                    initial_cost=1_900_000,
                    annual_cost=980_000,
                    annual_benefit=1_640_000,
                    benefit_growth=0.03,
                    cost_growth=0.06,
                    ramp_years=1.0,
                    salvage_value=300_000,
                ),
                risks=[
                    Risk("Capacity ceiling during demand spikes", 4, 4, "Burst to cloud for peaks"),
                    Risk("Hardware failure and long lead times", 3, 3, "Hold spare inventory"),
                    Risk("Falling behind on compliance certifications", 4, 2, "Annual external audit"),
                ],
                strategic={"scalability": 2, "talent_appeal": 2, "vendor_independence": 5, "compliance_fit": 3},
                feasibility={"team_readiness": 5, "tooling_maturity": 3, "downtime_tolerance": 2},
                time_to_value_months=6,
                reversibility=2,
            ),
        ],
    )


def _build_vs_buy() -> Scenario:
    return Scenario(
        id="build_vs_buy",
        title="Analytics Platform: Build vs Buy",
        question="Should we build the analytics platform in-house, buy a vendor product, or extend open source?",
        domain="Product / Engineering",
        context="A Series-B fintech needs customer-facing analytics within the next four quarters.",
        module_weights={"financial": 0.30, "risk": 0.25, "strategic": 0.25, "feasibility": 0.20},
        strategic_weights={"differentiation": 0.4, "data_control": 0.3, "roadmap_control": 0.3},
        feasibility_weights={"team_capacity": 0.4, "integration_effort": 0.35, "support_model": 0.25},
        options=[
            Option(
                id="build",
                name="Build in-house",
                summary="Dedicated squad of six builds the platform from primitives.",
                financials=Financials(
                    initial_cost=1_100_000,
                    annual_cost=940_000,
                    annual_benefit=1_780_000,
                    benefit_growth=0.16,
                    cost_growth=0.05,
                    ramp_years=2.0,
                ),
                risks=[
                    Risk("Scope creep beyond the core use case", 4, 4, "Freeze v1 requirements"),
                    Risk("Key-person dependency", 4, 3, "Pair on every subsystem"),
                    Risk("Opportunity cost on the core roadmap", 4, 4, "Ring-fence the squad"),
                ],
                strategic={"differentiation": 5, "data_control": 5, "roadmap_control": 5},
                feasibility={"team_capacity": 2, "integration_effort": 3, "support_model": 3},
                time_to_value_months=18,
                reversibility=2,
            ),
            Option(
                id="buy",
                name="Buy vendor product",
                summary="Licence an embedded analytics SaaS with per-seat pricing.",
                financials=Financials(
                    initial_cost=260_000,
                    annual_cost=720_000,
                    annual_benefit=1_390_000,
                    benefit_growth=0.09,
                    cost_growth=0.10,
                    ramp_years=1.0,
                ),
                risks=[
                    Risk("Price escalation at renewal", 4, 4, "Three-year cap negotiated up front"),
                    Risk("Vendor lock-in on data model", 4, 3, "Keep the warehouse as source of truth"),
                    Risk("Roadmap misalignment", 3, 3, "Quarterly design-partner reviews"),
                ],
                strategic={"differentiation": 2, "data_control": 2, "roadmap_control": 2},
                feasibility={"team_capacity": 5, "integration_effort": 4, "support_model": 5},
                time_to_value_months=4,
                reversibility=4,
            ),
            Option(
                id="open_source",
                name="Extend open source",
                summary="Self-host an OSS engine and build only the customer-facing layer.",
                financials=Financials(
                    initial_cost=520_000,
                    annual_cost=780_000,
                    annual_benefit=1_560_000,
                    benefit_growth=0.13,
                    cost_growth=0.05,
                    ramp_years=1.5,
                ),
                risks=[
                    Risk("Upstream project loses maintainers", 4, 2, "Fund a maintainer seat"),
                    Risk("Self-hosting operational load", 3, 4, "Managed hosting for the engine"),
                    Risk("Licence terms change", 5, 2, "Pin to the last permissive release"),
                ],
                strategic={"differentiation": 4, "data_control": 5, "roadmap_control": 4},
                feasibility={"team_capacity": 3, "integration_effort": 3, "support_model": 3},
                time_to_value_months=9,
                reversibility=3,
            ),
        ],
    )


def _market_expansion() -> Scenario:
    return Scenario(
        id="market_expansion",
        title="Geographic Market Expansion",
        question="Which market should we enter next: Western Europe, Southeast Asia, or deepen the home market?",
        domain="Business Strategy",
        context="A profitable B2B SaaS firm has one year of runway earmarked for growth investment.",
        module_weights={"financial": 0.40, "risk": 0.25, "strategic": 0.20, "feasibility": 0.15},
        strategic_weights={"market_size": 0.35, "competitive_whitespace": 0.3, "brand_fit": 0.35},
        feasibility_weights={"regulatory_load": 0.35, "hiring_ease": 0.35, "localisation_effort": 0.30},
        options=[
            Option(
                id="europe",
                name="Western Europe",
                summary="Establish a Dublin entity and sell into regulated enterprise buyers.",
                financials=Financials(
                    initial_cost=1_400_000,
                    annual_cost=2_100_000,
                    annual_benefit=3_300_000,
                    benefit_growth=0.18,
                    cost_growth=0.06,
                    ramp_years=2.0,
                ),
                risks=[
                    Risk("GDPR and data-residency obligations", 4, 4, "EU-region tenancy before launch"),
                    Risk("Long enterprise sales cycles", 3, 4, "Land-and-expand via mid-market"),
                    Risk("FX exposure on revenue", 2, 4, "Hedge 60% of forecast"),
                ],
                strategic={"market_size": 5, "competitive_whitespace": 3, "brand_fit": 4},
                feasibility={"regulatory_load": 2, "hiring_ease": 4, "localisation_effort": 3},
                time_to_value_months=15,
                reversibility=2,
            ),
            Option(
                id="sea",
                name="Southeast Asia",
                summary="Singapore hub with a distributed regional sales team.",
                financials=Financials(
                    initial_cost=900_000,
                    annual_cost=1_500_000,
                    annual_benefit=2_450_000,
                    benefit_growth=0.26,
                    cost_growth=0.07,
                    ramp_years=2.5,
                ),
                risks=[
                    Risk("Fragmented regulation across markets", 4, 4, "Sequence country by country"),
                    Risk("Lower willingness to pay", 4, 3, "Regional pricing tiers"),
                    Risk("Channel-partner dependency", 3, 3, "Dual-source every territory"),
                ],
                strategic={"market_size": 4, "competitive_whitespace": 5, "brand_fit": 3},
                feasibility={"regulatory_load": 2, "hiring_ease": 3, "localisation_effort": 2},
                time_to_value_months=18,
                reversibility=3,
            ),
            Option(
                id="deepen_home",
                name="Deepen home market",
                summary="Redirect the same budget into upsell and vertical specialisation at home.",
                financials=Financials(
                    initial_cost=350_000,
                    annual_cost=1_150_000,
                    annual_benefit=2_050_000,
                    benefit_growth=0.10,
                    cost_growth=0.04,
                    ramp_years=1.0,
                ),
                risks=[
                    Risk("Market saturation caps growth", 4, 4, "Open an adjacent vertical"),
                    Risk("Concentration in a single economy", 4, 2, "Revisit expansion in 24 months"),
                    Risk("Competitor price war", 3, 3, "Compete on integration depth"),
                ],
                strategic={"market_size": 2, "competitive_whitespace": 2, "brand_fit": 5},
                feasibility={"regulatory_load": 5, "hiring_ease": 5, "localisation_effort": 5},
                time_to_value_months=6,
                reversibility=5,
            ),
        ],
    )


def _pricing_model() -> Scenario:
    return Scenario(
        id="pricing_model",
        title="SaaS Pricing Model Change",
        question="Should we move to usage-based pricing, keep per-seat, or run a hybrid?",
        domain="Product / Monetisation",
        context="Net revenue retention has stalled at 104% and large accounts are seat-capped.",
        module_weights={"financial": 0.40, "risk": 0.25, "strategic": 0.20, "feasibility": 0.15},
        strategic_weights={"expansion_headroom": 0.4, "positioning_clarity": 0.3, "customer_fairness": 0.3},
        feasibility_weights={"metering_readiness": 0.4, "billing_migration": 0.35, "sales_enablement": 0.25},
        options=[
            Option(
                id="usage",
                name="Usage-based",
                summary="Meter API calls and charge on consumption with a committed floor.",
                financials=Financials(
                    initial_cost=620_000,
                    annual_cost=430_000,
                    annual_benefit=1_820_000,
                    benefit_growth=0.20,
                    cost_growth=0.04,
                    ramp_years=2.0,
                ),
                risks=[
                    Risk("Revenue becomes less predictable", 4, 4, "Commit-plus-overage contracts"),
                    Risk("Bill shock triggers churn", 5, 3, "Spend alerts and soft caps"),
                    Risk("Metering accuracy disputes", 3, 3, "Publish an auditable usage ledger"),
                ],
                strategic={"expansion_headroom": 5, "positioning_clarity": 3, "customer_fairness": 4},
                feasibility={"metering_readiness": 2, "billing_migration": 2, "sales_enablement": 3},
                time_to_value_months=12,
                reversibility=2,
            ),
            Option(
                id="per_seat",
                name="Keep per-seat",
                summary="Retain the current model and raise list price on renewal.",
                financials=Financials(
                    initial_cost=60_000,
                    annual_cost=210_000,
                    annual_benefit=1_180_000,
                    benefit_growth=0.05,
                    cost_growth=0.03,
                    ramp_years=1.0,
                ),
                risks=[
                    Risk("Expansion stays capped by headcount", 4, 5, "Add premium capability tiers"),
                    Risk("Seat-sharing erodes revenue", 3, 4, "Enforce SSO-based identity"),
                    Risk("Price increase drives churn", 3, 3, "Grandfather the top 20 accounts"),
                ],
                strategic={"expansion_headroom": 2, "positioning_clarity": 5, "customer_fairness": 3},
                feasibility={"metering_readiness": 5, "billing_migration": 5, "sales_enablement": 5},
                time_to_value_months=3,
                reversibility=5,
            ),
            Option(
                id="hybrid",
                name="Hybrid platform fee",
                summary="Platform base fee plus metered overage above an included allowance.",
                financials=Financials(
                    initial_cost=480_000,
                    annual_cost=380_000,
                    annual_benefit=1_690_000,
                    benefit_growth=0.15,
                    cost_growth=0.04,
                    ramp_years=1.5,
                ),
                risks=[
                    Risk("Pricing page complexity slows deals", 3, 4, "Three tiers, one metered dimension"),
                    Risk("Partial metering build still required", 3, 4, "Reuse the analytics pipeline"),
                    Risk("Migration confuses existing base", 3, 3, "Opt-in migration over two renewals"),
                ],
                strategic={"expansion_headroom": 4, "positioning_clarity": 3, "customer_fairness": 4},
                feasibility={"metering_readiness": 3, "billing_migration": 3, "sales_enablement": 4},
                time_to_value_months=8,
                reversibility=3,
            ),
        ],
    )


def _hiring_strategy() -> Scenario:
    return Scenario(
        id="hiring_strategy",
        title="Engineering Capacity Strategy",
        question="Do we hire full-time engineers, contract an agency, or open an offshore centre?",
        domain="Operations / Talent",
        context="The roadmap needs roughly twelve additional engineers within two quarters.",
        module_weights={"financial": 0.30, "risk": 0.25, "strategic": 0.20, "feasibility": 0.25},
        strategic_weights={"knowledge_retention": 0.4, "culture_fit": 0.3, "scalability": 0.3},
        feasibility_weights={"time_to_staff": 0.4, "management_overhead": 0.3, "timezone_overlap": 0.3},
        options=[
            Option(
                id="fulltime",
                name="Full-time hires",
                summary="Twelve permanent engineers recruited over two quarters.",
                financials=Financials(
                    initial_cost=420_000,
                    annual_cost=2_280_000,
                    annual_benefit=3_450_000,
                    benefit_growth=0.12,
                    cost_growth=0.06,
                    ramp_years=1.5,
                ),
                risks=[
                    Risk("Hiring pipeline misses the target", 4, 4, "Dual-track agency sourcing"),
                    Risk("Onboarding drag on senior staff", 3, 4, "Structured 30-60-90 plans"),
                    Risk("Over-hiring if demand softens", 4, 2, "Stage hiring against bookings"),
                ],
                strategic={"knowledge_retention": 5, "culture_fit": 5, "scalability": 3},
                feasibility={"time_to_staff": 2, "management_overhead": 4, "timezone_overlap": 5},
                time_to_value_months=9,
                reversibility=2,
            ),
            Option(
                id="agency",
                name="Contract agency",
                summary="A specialist agency supplies a ready-made pod of ten.",
                financials=Financials(
                    initial_cost=120_000,
                    annual_cost=2_950_000,
                    annual_benefit=3_600_000,
                    benefit_growth=0.06,
                    cost_growth=0.08,
                    ramp_years=1.0,
                ),
                risks=[
                    Risk("Knowledge leaves at contract end", 5, 4, "Mandatory pairing with staff engineers"),
                    Risk("Rate rises at renewal", 3, 4, "Two-year rate card"),
                    Risk("Quality varies across the pod", 3, 3, "Right to reject any placement"),
                ],
                strategic={"knowledge_retention": 1, "culture_fit": 2, "scalability": 5},
                feasibility={"time_to_staff": 5, "management_overhead": 3, "timezone_overlap": 4},
                time_to_value_months=2,
                reversibility=5,
            ),
            Option(
                id="offshore",
                name="Offshore centre",
                summary="Stand up an owned development centre in a lower-cost region.",
                financials=Financials(
                    initial_cost=780_000,
                    annual_cost=1_460_000,
                    annual_benefit=3_050_000,
                    benefit_growth=0.14,
                    cost_growth=0.07,
                    ramp_years=2.5,
                ),
                risks=[
                    Risk("Culture and process divergence", 4, 4, "Rotate leads through HQ quarterly"),
                    Risk("Local attrition in a hot market", 4, 4, "Above-market band from the start"),
                    Risk("Entity and compliance setup delays", 3, 3, "Employer-of-record for year one"),
                ],
                strategic={"knowledge_retention": 4, "culture_fit": 3, "scalability": 5},
                feasibility={"time_to_staff": 2, "management_overhead": 2, "timezone_overlap": 2},
                time_to_value_months=14,
                reversibility=1,
            ),
        ],
    )


def _product_launch() -> Scenario:
    return Scenario(
        id="product_launch",
        title="Launch Timing Decision",
        question="Do we launch now, run a limited pilot first, or delay one quarter to harden the product?",
        domain="Product / GTM",
        context="A flagship release is feature-complete but carries a known reliability backlog.",
        module_weights={"financial": 0.30, "risk": 0.35, "strategic": 0.20, "feasibility": 0.15},
        strategic_weights={"first_mover": 0.4, "brand_protection": 0.35, "learning_speed": 0.25},
        feasibility_weights={"support_readiness": 0.4, "docs_readiness": 0.25, "infra_headroom": 0.35},
        options=[
            Option(
                id="launch_now",
                name="Launch now",
                summary="Ship to general availability on the announced date.",
                financials=Financials(
                    initial_cost=180_000,
                    annual_cost=520_000,
                    annual_benefit=1_450_000,
                    benefit_growth=0.11,
                    cost_growth=0.05,
                    ramp_years=1.0,
                ),
                risks=[
                    Risk("Reliability incidents in week one", 5, 4, "Feature flags and staged rollout"),
                    Risk("Support queue overwhelmed", 3, 4, "Temporary surge staffing"),
                    Risk("Negative launch coverage", 4, 3, "Pre-brief analysts on known gaps"),
                ],
                strategic={"first_mover": 5, "brand_protection": 2, "learning_speed": 4},
                feasibility={"support_readiness": 2, "docs_readiness": 3, "infra_headroom": 2},
                time_to_value_months=1,
                reversibility=2,
            ),
            Option(
                id="pilot",
                name="Limited pilot",
                summary="Twenty design partners for six weeks, then general availability.",
                financials=Financials(
                    initial_cost=140_000,
                    annual_cost=470_000,
                    annual_benefit=1_320_000,
                    benefit_growth=0.15,
                    cost_growth=0.04,
                    ramp_years=1.3,
                ),
                risks=[
                    Risk("Pilot feedback forces rework", 3, 4, "Timebox to two rework sprints"),
                    Risk("Competitor announces first", 3, 3, "Publish the roadmap publicly"),
                    Risk("Pilot cohort unrepresentative", 3, 3, "Stratify by segment and scale"),
                ],
                strategic={"first_mover": 3, "brand_protection": 5, "learning_speed": 5},
                feasibility={"support_readiness": 4, "docs_readiness": 4, "infra_headroom": 4},
                time_to_value_months=4,
                reversibility=4,
            ),
            Option(
                id="delay",
                name="Delay one quarter",
                summary="Hold the launch and burn down the reliability backlog first.",
                financials=Financials(
                    initial_cost=260_000,
                    annual_cost=560_000,
                    annual_benefit=1_380_000,
                    benefit_growth=0.09,
                    cost_growth=0.05,
                    ramp_years=1.4,
                ),
                risks=[
                    Risk("Quarter of forgone revenue", 4, 5, "Pre-sell with launch credits"),
                    Risk("Scope expands to fill the delay", 4, 4, "Freeze the backlog on day one"),
                    Risk("Team morale dips", 2, 3, "Ship internal milestones publicly"),
                ],
                strategic={"first_mover": 2, "brand_protection": 5, "learning_speed": 2},
                feasibility={"support_readiness": 5, "docs_readiness": 5, "infra_headroom": 5},
                time_to_value_months=5,
                reversibility=3,
            ),
        ],
    )


SCENARIOS: dict[str, Scenario] = {
    s.id: s
    for s in (
        _career_switch(),
        _cloud_migration(),
        _build_vs_buy(),
        _market_expansion(),
        _pricing_model(),
        _hiring_strategy(),
        _product_launch(),
    )
}


def get_scenario(scenario_id: str) -> Scenario:
    """Look up a scenario, with a helpful error listing valid ids."""
    try:
        return SCENARIOS[scenario_id]
    except KeyError:
        valid = ", ".join(sorted(SCENARIOS))
        raise KeyError(f"Unknown scenario '{scenario_id}'. Available: {valid}") from None


def list_scenarios() -> list[tuple[str, str, str]]:
    """``(id, title, domain)`` triples for menus and CLI listings."""
    return [(s.id, s.title, s.domain) for s in SCENARIOS.values()]


def register_scenario(scenario: Scenario) -> None:
    """Add or replace a scenario at runtime."""
    SCENARIOS[scenario.id] = scenario
