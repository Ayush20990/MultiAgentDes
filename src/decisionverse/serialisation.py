"""Conversion between typed scenario objects and plain dicts.

LangGraph state must stay JSON-serialisable (checkpointing, dashboard caching,
report export), so the graph carries dicts and agents rehydrate the dataclasses
they need.
"""

from __future__ import annotations

from typing import Any

from decisionverse.scenarios import Financials, Option, Risk, Scenario


def option_from_dict(data: dict[str, Any]) -> Option:
    fin = data.get("financials") or {}
    known = {f for f in Financials.__dataclass_fields__}
    return Option(
        id=data["id"],
        name=data["name"],
        summary=data.get("summary", ""),
        financials=Financials(**{k: v for k, v in fin.items() if k in known}),
        risks=[
            Risk(
                name=r["name"],
                severity=int(r["severity"]),
                likelihood=int(r["likelihood"]),
                mitigation=r.get("mitigation", ""),
            )
            for r in data.get("risks", [])
        ],
        strategic={k: int(v) for k, v in (data.get("strategic") or {}).items()},
        feasibility={k: int(v) for k, v in (data.get("feasibility") or {}).items()},
        time_to_value_months=int(data.get("time_to_value_months", 12)),
        reversibility=int(data.get("reversibility", 3)),
        evidence=list(data.get("evidence", [])),
    )


def scenario_from_dict(data: dict[str, Any]) -> Scenario:
    """Rebuild a :class:`Scenario` from its serialised form."""
    return Scenario(
        id=data["id"],
        title=data.get("title", data["id"]),
        question=data.get("question", ""),
        domain=data.get("domain", ""),
        context=data.get("context", ""),
        options=[option_from_dict(o) for o in data.get("options", [])],
        module_weights=dict(data.get("module_weights") or {}),
        strategic_weights=dict(data.get("strategic_weights") or {}),
        feasibility_weights=dict(data.get("feasibility_weights") or {}),
        horizon_years=int(data.get("horizon_years", 5)),
        discount_rate=float(data.get("discount_rate", 0.10)),
        currency=data.get("currency", "USD"),
    )
