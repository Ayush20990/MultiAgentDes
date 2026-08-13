"""Command-line entry point.

    decisionverse list
    decisionverse run cloud_migration
    decisionverse run build_vs_buy --weights financial=0.5,risk=0.2,strategic=0.2,feasibility=0.1
    decisionverse run pricing_model --json report.json
"""

from __future__ import annotations

import argparse
import json
import sys

from decisionverse.agents import AGENT_COUNT, agent_roster
from decisionverse.config import get_settings
from decisionverse.graph import DecisionReport, run_decision
from decisionverse.scenarios import MODULE_LABELS, SCENARIOS, list_scenarios
from decisionverse.utils import money

BAR = "=" * 78


def _parse_weights(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    weights: dict[str, float] = {}
    for piece in raw.split(","):
        if "=" not in piece:
            raise SystemExit(f"Bad --weights entry '{piece}'. Use module=value pairs.")
        key, value = piece.split("=", 1)
        key = key.strip()
        if key not in MODULE_LABELS:
            raise SystemExit(f"Unknown module '{key}'. Valid: {', '.join(MODULE_LABELS)}")
        weights[key] = float(value)
    return weights


def _print_scenarios() -> None:
    print(f"\n{len(SCENARIOS)} scenarios available:\n")
    for sid, title, domain in list_scenarios():
        print(f"  {sid:<18} {title}")
        print(f"  {'':<18} {domain}")
    print(f"\n{AGENT_COUNT} agents in the pipeline:\n")
    for agent in agent_roster():
        print(f"  {agent['name']:<12} {agent['role']}")
    print()


def _print_report(report: DecisionReport) -> None:
    ranking = report.ranking
    explanation = report.explanation

    print(f"\n{BAR}")
    print(f"  {report.scenario_title}")
    print(f"  {report.question}")
    print(f"{BAR}")
    print(f"  mode: {report.mode}   runtime: {report.duration_ms} ms")

    framing = report.state.get("framing", {})
    if framing.get("decision_statement"):
        print(f"\nFRAMING\n  {framing['decision_statement']}")

    print("\nRANKING")
    for score in report.scores:
        marker = ">>" if score["rank"] == 1 else "  "
        print(f"  {marker} {score['rank']}. {score['option_name']:<30} {score['composite']:6.2f}/100")
        for c in score["contributions"]:
            print(
                f"        {c['label']:<24} {c['module_score']:6.1f}  x{c['weight']:.2f}"
                f"  = {c['contribution']:5.1f} pts"
            )

    print(
        f"\n  margin: {ranking.get('margin', 0):.1f} pts"
        f"   confidence: {ranking.get('confidence_label')} ({ranking.get('confidence', 0):.0f}%)"
    )

    print("\nFINANCIALS (5-year)")
    print(f"  {'Option':<30}{'NPV':>14}{'IRR':>9}{'Payback':>10}{'ROI':>9}")
    for score in report.scores:
        proj = report.projections.get(score["option_id"], {})
        irr = f"{proj.get('irr'):.1%}" if proj.get("irr") is not None else "n/a"
        payback = (
            f"{proj.get('payback_years'):.1f} yr" if proj.get("payback_years") is not None else "none"
        )
        print(
            f"  {score['option_name']:<30}{money(proj.get('npv', 0)):>14}{irr:>9}"
            f"{payback:>10}{proj.get('roi', 0):>8.0%}"
        )

    if explanation:
        print(f"\nRECOMMENDATION\n  {explanation.get('headline', '')}")
        for label, key in (
            ("Why", "rationale"),
            ("Counter-case", "counter_case"),
            ("First 30 days", "first_actions"),
            ("Watch for", "watch_conditions"),
        ):
            items = explanation.get(key) or []
            if items:
                print(f"\n  {label}:")
                for item in items:
                    print(f"    - {item}")
        if explanation.get("margin_explanation"):
            print(f"\n  Margin: {explanation['margin_explanation']}")

    sensitivity = ranking.get("sensitivity") or {}
    if sensitivity:
        print("\nSENSITIVITY (does the answer survive a change of priorities?)")
        for module, verdict in sensitivity.items():
            print(f"  {MODULE_LABELS[module]:<24} {verdict}")

    print("\nAGENT TRACE")
    for idx, entry in enumerate(report.trace, start=1):
        flag = "LLM" if entry.get("used_llm") else "det"
        print(f"  {idx}. [{flag}] {entry['agent']:<12} {entry['summary']} ({entry['duration_ms']} ms)")

    if report.errors:
        print("\nERRORS")
        for err in report.errors:
            print(f"  ! {err}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="decisionverse",
        description="Multi-agent decision intelligence on LangGraph + Groq.",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("list", help="list scenarios and agents")

    run_p = sub.add_parser("run", help="run the 8-agent pipeline on a scenario")
    run_p.add_argument("scenario", help="scenario id (see 'decisionverse list')")
    run_p.add_argument("--weights", help="e.g. financial=0.4,risk=0.3,strategic=0.2,feasibility=0.1")
    run_p.add_argument("--horizon", type=int, help="projection horizon in years (default 5)")
    run_p.add_argument("--discount", type=float, help="discount rate, e.g. 0.12")
    run_p.add_argument("--json", metavar="PATH", help="also write the full report as JSON")

    args = parser.parse_args(argv)

    if args.command == "list":
        _print_scenarios()
        return 0

    if args.command != "run":
        parser.print_help()
        return 1

    if args.scenario not in SCENARIOS:
        print(f"Unknown scenario '{args.scenario}'. Try: {', '.join(sorted(SCENARIOS))}")
        return 1

    settings = get_settings()
    print(f"DecisionVerse - {AGENT_COUNT} agents, mode: {settings.mode_label}")

    report = run_decision(
        args.scenario,
        weights=_parse_weights(args.weights),
        horizon_years=args.horizon,
        discount_rate=args.discount,
    )
    _print_report(report)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2)
        print(f"Full report written to {args.json}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
