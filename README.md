# DecisionVerse — Multi-Agent Decision Intelligence System

A LangGraph-orchestrated system of **8 AI agents** that evaluates real strategic decisions across **7 built-in scenarios**, combining a **4-module decision engine**, **5-year financial projections**, and **explainable scoring** — surfaced through a Streamlit dashboard.

Every number the system reports can be traced back to the measurement that produced it. There is no step where a score appears without its drivers.

---

## What it does

You give it a decision with two or more mutually exclusive options. It returns a ranked recommendation, the full arithmetic behind that ranking, a five-year cash-flow simulation, an honest counter-case, and a sensitivity analysis telling you whether the answer actually depends on the evidence or merely on how you set the weights.

---

## Architecture

```
                        ┌──────────────┐
   START ──────────────►│  1. intake   │  frames the decision, sets weights
                        └──────┬───────┘
                               ▼
                        ┌──────────────┐
                        │ 2. research  │  balanced evidence per option
                        └──────┬───────┘
              ┌────────────────┼────────────────┬────────────────┐
              ▼                ▼                ▼                ▼
       ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌──────────────┐
       │3. financial │  │  4. risk    │  │ 5. strategy │  │6. feasibility│   ← run in parallel
       └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └───────┬──────┘
              └────────────────┴────────┬───────┴─────────────────┘
                                        ▼
                                 ┌─────────────┐
                                 │ 7. scoring  │  weighted composite + sensitivity
                                 └──────┬──────┘
                                        ▼
                                 ┌──────────────┐
                                 │ 8. explainer │  recommendation + counter-case
                                 └──────┬───────┘
                                        ▼
                                       END
```

Agents 3–6 fan out from research and fan back in at scoring. Because they write to the shared `modules` channel in the same superstep, that channel carries an explicit merge reducer (`src/decisionverse/state.py`) — LangGraph rejects concurrent writes otherwise.

### The 8 agents

| # | Agent | Responsibility |
|---|-------|----------------|
| 1 | `intake` | Frames the decision, states assumptions, normalises evaluation weights |
| 2 | `research` | Builds a balanced evidence brief per option (supports / opposes / verify) |
| 3 | `financial` | Runs 5-year projections; scores NPV, discounted payback, ROI |
| 4 | `risk` | Scores aggregate exposure, tail risk, and reversibility |
| 5 | `strategy` | Scores strategic alignment against weighted criteria |
| 6 | `feasibility` | Scores execution feasibility and time-to-value drag |
| 7 | `scoring` | Combines module scores into a ranked composite + sensitivity analysis |
| 8 | `explainer` | Narrates the recommendation, its counter-case, and next actions |

### The 4 evaluation modules

| Module | Scores on | Method |
|--------|-----------|--------|
| **Financial Viability** | NPV (50%), discounted payback (30%), ROI (20%) | Min-max scaled across the option set |
| **Risk Exposure** | Mean severity × likelihood, worst-case tail penalty, reversibility credit | 25-point exposure grid |
| **Strategic Alignment** | Scenario-specific criteria rated 1–5 | Weighted mean |
| **Execution Feasibility** | Readiness criteria rated 1–5, minus a time-to-value penalty | Weighted mean, capped 15-point penalty |

Each module returns a 0–100 score **and** an itemised driver list. The composite is a plain weighted sum — deliberately, so every point traces back to a measurement.

---

## Quick start

```bash
# 1. Create and activate the virtual environment
python -m venv .venv
.venv\Scripts\activate           # Windows
# source .venv/bin/activate      # macOS / Linux

# 2. Install
pip install -r requirements.txt
pip install -e .

# 3. Run the dashboard
streamlit run app.py
```

The system runs **without an API key**. In offline mode every score, projection and sensitivity result is still computed by the decision engine — only the natural-language narration falls back to deterministic text.

To enable LLM narration, create your `.env` and add a free [Groq](https://console.groq.com/keys) key:

```bash
copy .env.example .env        # Windows
# cp .env.example .env        # macOS / Linux
```

Then edit the one line:

```
GROQ_API_KEY=gsk_...
```

`.env` is gitignored and never committed. Three agents use the model — `intake`, `research` and `explainer`; the other five are pure computation. You can confirm which ones reached the model in the dashboard's **Agent trace** tab, or force deterministic mode at any time with `DECISIONVERSE_OFFLINE=true`.

---

## Command line

```bash
decisionverse list                        # all scenarios and agents
decisionverse run cloud_migration         # full analysis
decisionverse run build_vs_buy --weights financial=0.5,risk=0.2,strategic=0.2,feasibility=0.1
decisionverse run pricing_model --horizon 8 --discount 0.15 --json report.json
```

Equivalently, without installing: `python -m decisionverse.cli run cloud_migration`.

### Python API

```python
from decisionverse.graph import run_decision

report = run_decision(
    "market_expansion",
    weights={"financial": 0.4, "risk": 0.3, "strategic": 0.2, "feasibility": 0.1},
    horizon_years=5,
)

print(report.winner["option_name"], report.winner["composite"])
print(report.explanation["headline"])
print(report.ranking["sensitivity"])
```

Stream agent-by-agent progress with `stream_decision(...)`, which yields `(node_name, update)` as each agent finishes.

---

## Built-in scenarios

| id | Decision | Domain |
|----|----------|--------|
| `career_switch` | Big-tech offer vs startup vs master's degree | Personal / Career |
| `cloud_migration` | Lift-and-shift vs cloud-native vs on-prem renewal | Infrastructure |
| `build_vs_buy` | Build vs buy vs extend open source | Product / Engineering |
| `market_expansion` | Western Europe vs Southeast Asia vs deepen home | Business Strategy |
| `pricing_model` | Usage-based vs per-seat vs hybrid | Monetisation |
| `hiring_strategy` | Full-time vs agency vs offshore centre | Operations / Talent |
| `product_launch` | Launch now vs pilot vs delay a quarter | Product / GTM |

Add your own by constructing a `Scenario` and calling `register_scenario` — see `src/decisionverse/scenarios.py`.

---

## Dashboard

Seven tabs, all driven by the same report object the CLI prints:

- **Recommendation** — the verdict, its rationale, and the case against it
- **Scoring** — stacked contribution bars, per-option radar profile, winner waterfall
- **Drivers** — every individual measurement behind each module score
- **5-year timeline** — cumulative discounted cash flow with the break-even crossing, plus NPV/IRR/payback/ROI and a ±15% sensitivity band
- **Sensitivity** — whether the recommendation survives zeroing and doubling each weight
- **Evidence** — framing, assumptions, and the per-option evidence brief
- **Agent trace** — per-agent timing, LLM usage, errors, and full JSON export

---

## Explainability

Three mechanisms, all visible in the UI and the JSON export:

1. **Score attribution** — each composite decomposes into `module_score × weight = points`, and each module score into its named drivers with raw measurements.
2. **Margin analysis** — the explainer identifies which module contributed most of the gap between the winner and the runner-up.
3. **Weight sensitivity** — each module's weight is pushed to zero and doubled. If the recommendation flips, the system says so rather than presenting a fragile answer as settled.

The system also refuses to overclaim: margins under 3 points are labelled **"Too close to call"** and flagged in the dashboard.

---

## Testing

```bash
pytest
```

48 tests covering NPV/IRR/payback arithmetic against hand-computed values, module score bounds and monotonicity, composite/contribution consistency, weight normalisation, graph topology (verifying agents 3–6 genuinely fan out rather than chain), agent failure containment, JSON round-tripping, and full dashboard execution via Streamlit's `AppTest`.

**The suite never touches the network**, even when a real `GROQ_API_KEY` is present. `tests/conftest.py` forces offline mode for the whole session — without it, the dashboard test (which goes through `run_decision` without an explicit client) would turn every local test run into live, billable API calls.

---

## Project layout

```
├── app.py                          Streamlit dashboard
├── pyproject.toml                  packaging + pytest config
├── requirements.txt
├── src/decisionverse/
│   ├── config.py                   env-driven settings, live/offline mode
│   ├── llm.py                      Groq client + deterministic fallback
│   ├── state.py                    LangGraph state schema and reducers
│   ├── scenarios.py                data model + 7 built-in scenarios
│   ├── serialisation.py            dict ⇄ dataclass conversion
│   ├── graph.py                    graph wiring, run_decision, DecisionReport
│   ├── cli.py                      command-line interface
│   ├── utils.py                    reducers, scaling, JSON coercion
│   ├── agents/                     the 8 agents
│   │   ├── base.py                 timing, tracing, error containment
│   │   ├── intake.py               agent 1
│   │   ├── research.py             agent 2
│   │   ├── evaluation.py           agents 3–6
│   │   └── synthesis.py            agents 7–8
│   └── engine/                     deterministic decision engine
│       ├── modules.py              the 4 evaluation modules
│       ├── projections.py          5-year cash-flow model
│       └── scoring.py              weighted composite + sensitivity
└── tests/
    ├── test_engine.py              engine arithmetic and data integrity
    └── test_graph.py               agents, orchestration, failure handling
```

---

## Design notes

**Why the engine is separate from the agents.** LLMs are used for framing, evidence and narration — never for arithmetic. Given the same scenario the engine always returns the same numbers, which is what makes the narrative auditable and the tests deterministic.

**Why scores are relative.** A five-year NPV is only "good" compared to the alternatives on the table, so financial scoring is min-max scaled across the option set rather than against an absolute benchmark.

**Why risk uses the mean, not the sum.** Summing severity × likelihood would punish an option merely for having been documented more thoroughly than its rivals. The mean measures exposure; a separate tail penalty handles the fact that one catastrophic risk is not offset by several mild ones.

**Why agent failures don't abort the run.** Every agent is wrapped by `Agent.__call__`, which contains exceptions, records them in the trace, and lets the graph continue. A flaky network should cost you the narrative, never the numbers.

---

## Limitations

- Cash-flow inputs are scenario assumptions, not market data; the ±15% sensitivity band is a crude proxy for forecast error.
- Risk severity/likelihood ratings are human judgements — the engine propagates them faithfully but cannot validate them.
- The composite weighted sum assumes the four modules are independent and mutually compensating, which is an approximation.
- The sensitivity analysis varies one weight at a time; it does not explore the joint weight space.

---

## Built with

LangGraph · LangChain · Groq (Llama 3.3 70B) · Streamlit · Plotly · pandas · pytest
