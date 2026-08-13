"""Small shared helpers: state reducers, numeric scaling, JSON coercion."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Sequence


# --------------------------------------------------------------------------- #
# LangGraph state reducers
# --------------------------------------------------------------------------- #
def merge_dicts(left: dict | None, right: dict | None) -> dict:
    """Shallow-merge reducer for dict channels written by parallel agents.

    Nested dicts are merged one level deep so that two agents writing
    ``{"risk": {...}}`` and ``{"financial": {...}}`` in the same superstep do not
    clobber each other.
    """
    out = dict(left or {})
    for key, value in (right or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            merged = dict(out[key])
            merged.update(value)
            out[key] = merged
        else:
            out[key] = value
    return out


def extend_list(left: list | None, right: list | None) -> list:
    """Append reducer for list channels (trace log, assumptions)."""
    return list(left or []) + list(right or [])


# --------------------------------------------------------------------------- #
# Numeric helpers
# --------------------------------------------------------------------------- #
def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def min_max_scale(
    values: Sequence[float],
    invert: bool = False,
    floor: float = 5.0,
    ceiling: float = 100.0,
) -> list[float]:
    """Scale ``values`` onto ``[floor, ceiling]``.

    ``invert=True`` means "lower raw value is better" (e.g. payback period).
    When every value is identical the whole set lands at the midpoint, which
    keeps the module from inventing a ranking it cannot justify.
    """
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        mid = (floor + ceiling) / 2
        return [mid] * len(values)
    span = ceiling - floor
    scaled = [floor + (v - lo) / (hi - lo) * span for v in values]
    if invert:
        scaled = [floor + ceiling - s for s in scaled]
    return scaled


def weighted_mean(pairs: Iterable[tuple[float, float]]) -> float:
    """Weighted mean of ``(value, weight)`` pairs; 0.0 when weights sum to 0."""
    total_w = 0.0
    total = 0.0
    for value, weight in pairs:
        total += value * weight
        total_w += weight
    return total / total_w if total_w else 0.0


def normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    """Rescale a weight mapping so the values sum to 1.0."""
    total = sum(max(0.0, w) for w in weights.values())
    if total <= 0:
        equal = 1.0 / len(weights) if weights else 0.0
        return {k: equal for k in weights}
    return {k: max(0.0, w) / total for k, w in weights.items()}


def money(value: float) -> str:
    """Compact currency formatting used across CLI and dashboard output."""
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 1_000_000_000:
        return f"{sign}${v / 1_000_000_000:.2f}B"
    if v >= 1_000_000:
        return f"{sign}${v / 1_000_000:.2f}M"
    if v >= 1_000:
        return f"{sign}${v / 1_000:.1f}K"
    return f"{sign}${v:,.0f}"


# --------------------------------------------------------------------------- #
# LLM output coercion
# --------------------------------------------------------------------------- #
_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json_object(raw: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from an LLM response.

    Handles fenced code blocks and leading prose, both of which models emit even
    when asked not to. Returns ``None`` rather than raising so callers can fall
    back to deterministic text.
    """
    if not raw:
        return None
    candidate = raw.strip()
    block = _JSON_BLOCK.search(candidate)
    if block:
        candidate = block.group(1).strip()
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end <= start:
            return None
        candidate = candidate[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def bullet_lines(raw: str, limit: int = 5) -> list[str]:
    """Turn a model's prose/bullet reply into a clean list of short strings."""
    lines: list[str] = []
    for line in (raw or "").splitlines():
        cleaned = line.strip().lstrip("-*•").strip()
        cleaned = re.sub(r"^\d+[.)]\s*", "", cleaned)
        if len(cleaned) > 3:
            lines.append(cleaned)
        if len(lines) >= limit:
            break
    return lines
