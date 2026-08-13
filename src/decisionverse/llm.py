"""Groq LLM access with a deterministic offline fallback.

Agents never talk to Groq directly - they call :class:`LLMClient`, which either
issues a real request or reports that it is unavailable. Callers are required to
handle unavailability, which is what lets the whole system run and be tested
without an API key.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from decisionverse.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class LLMCall:
    """One recorded model invocation, surfaced in the dashboard's trace view."""

    agent: str
    model: str
    prompt_chars: int
    response_chars: int
    latency_ms: int
    ok: bool
    error: str = ""


@dataclass
class LLMClient:
    """Thin wrapper over ``langchain_groq.ChatGroq``."""

    settings: Settings = field(default_factory=get_settings)
    calls: list[LLMCall] = field(default_factory=list)
    _client: object | None = field(default=None, init=False, repr=False)
    _init_error: str = field(default="", init=False, repr=False)

    @property
    def available(self) -> bool:
        """True when a live model call can actually be made."""
        if not self.settings.live_mode:
            return False
        return self._ensure_client() is not None

    @property
    def status(self) -> str:
        if self.settings.offline_forced:
            return "offline (forced by DECISIONVERSE_OFFLINE)"
        if not self.settings.groq_api_key:
            return "offline (no GROQ_API_KEY)"
        if self._init_error:
            return f"offline (client error: {self._init_error})"
        return f"live via Groq ({self.settings.model})"

    def _ensure_client(self):
        if self._client is not None or self._init_error:
            return self._client
        try:
            from langchain_groq import ChatGroq

            self._client = ChatGroq(
                api_key=self.settings.groq_api_key,
                model=self.settings.model,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
                timeout=self.settings.request_timeout,
                max_retries=1,
            )
        except Exception as exc:  # missing package, bad key shape, etc.
            self._init_error = str(exc)
            logger.warning("Groq client unavailable, falling back to offline mode: %s", exc)
            self._client = None
        return self._client

    def complete(self, system: str, user: str, agent: str = "unknown") -> str:
        """Run one chat completion. Returns ``""`` when unavailable or on error.

        Failures are logged into ``calls`` and swallowed - a flaky network should
        degrade the narrative, never break the decision report.
        """
        client = self._ensure_client() if self.settings.live_mode else None
        if client is None:
            return ""

        started = time.perf_counter()
        try:
            response = client.invoke(
                [("system", system), ("human", user)]
            )
            text = getattr(response, "content", "") or ""
            if isinstance(text, list):  # some providers return content blocks
                text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
            self.calls.append(
                LLMCall(
                    agent=agent,
                    model=self.settings.model,
                    prompt_chars=len(system) + len(user),
                    response_chars=len(text),
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    ok=True,
                )
            )
            return text.strip()
        except Exception as exc:
            self.calls.append(
                LLMCall(
                    agent=agent,
                    model=self.settings.model,
                    prompt_chars=len(system) + len(user),
                    response_chars=0,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    ok=False,
                    error=str(exc)[:300],
                )
            )
            logger.warning("LLM call failed in agent '%s': %s", agent, exc)
            return ""

    def usage_summary(self) -> dict:
        ok = [c for c in self.calls if c.ok]
        return {
            "calls": len(self.calls),
            "successful": len(ok),
            "failed": len(self.calls) - len(ok),
            "total_latency_ms": sum(c.latency_ms for c in self.calls),
            "model": self.settings.model if ok else None,
        }


_shared: LLMClient | None = None


def get_llm(settings: Settings | None = None) -> LLMClient:
    """Process-wide client, so call statistics accumulate in one place."""
    global _shared
    if _shared is None or settings is not None:
        _shared = LLMClient(settings=settings or get_settings())
    return _shared


def reset_llm() -> None:
    global _shared
    _shared = None
