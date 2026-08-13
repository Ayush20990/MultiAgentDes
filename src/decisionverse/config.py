"""Runtime configuration for DecisionVerse.

Everything is read from the environment (optionally via a local ``.env``), so the
system can run in two modes:

* **live**    - ``GROQ_API_KEY`` is set, agents call Groq-hosted LLMs.
* **offline** - no key present, agents fall back to deterministic reasoning.

The offline path is not a stub: every numeric result in the report is produced by
the decision engine, which never needs an LLM. Only the natural-language layer
degrades.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

# Groq model ids. Kept in one place so swapping models is a one-line change.
DEFAULT_MODEL = "llama-3.3-70b-versatile"
FAST_MODEL = "llama-3.1-8b-instant"


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the process configuration."""

    groq_api_key: str | None = None
    model: str = DEFAULT_MODEL
    fast_model: str = FAST_MODEL
    temperature: float = 0.2
    max_tokens: int = 1024
    request_timeout: float = 45.0
    horizon_years: int = 5
    discount_rate: float = 0.10
    offline_forced: bool = False
    tags: tuple[str, ...] = field(default=())

    @property
    def live_mode(self) -> bool:
        """True when agents are allowed to make real LLM calls."""
        return bool(self.groq_api_key) and not self.offline_forced

    @property
    def mode_label(self) -> str:
        return "live (Groq)" if self.live_mode else "offline (deterministic)"


def _as_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _as_float(raw: str | None, default: float) -> float:
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        return default


def _as_int(raw: str | None, default: int) -> int:
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process."""
    key = os.getenv("GROQ_API_KEY") or None
    if key and key.startswith("gsk_your"):  # placeholder from .env.example
        key = None
    return Settings(
        groq_api_key=key,
        model=os.getenv("DECISIONVERSE_MODEL", DEFAULT_MODEL),
        fast_model=os.getenv("DECISIONVERSE_FAST_MODEL", FAST_MODEL),
        temperature=_as_float(os.getenv("DECISIONVERSE_TEMPERATURE"), 0.2),
        max_tokens=_as_int(os.getenv("DECISIONVERSE_MAX_TOKENS"), 1024),
        request_timeout=_as_float(os.getenv("DECISIONVERSE_TIMEOUT"), 45.0),
        horizon_years=_as_int(os.getenv("DECISIONVERSE_HORIZON_YEARS"), 5),
        discount_rate=_as_float(os.getenv("DECISIONVERSE_DISCOUNT_RATE"), 0.10),
        offline_forced=_as_bool(os.getenv("DECISIONVERSE_OFFLINE")),
    )


def reset_settings_cache() -> None:
    """Drop the cached settings (used by the dashboard after a key is entered)."""
    get_settings.cache_clear()
