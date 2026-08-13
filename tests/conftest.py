"""Shared test configuration.

The suite is hermetic by construction: offline mode is forced for every test
before any module reads the environment. Without this, a real ``GROQ_API_KEY``
in a developer's ``.env`` would silently turn the tests into live, billable,
network-dependent runs - and the dashboard test, which goes through
``run_decision`` without an explicit client, would be the first to do it.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def force_offline_mode():
    """Pin the whole session to deterministic mode, whatever ``.env`` contains."""
    previous = {
        "DECISIONVERSE_OFFLINE": os.environ.get("DECISIONVERSE_OFFLINE"),
        "GROQ_API_KEY": os.environ.get("GROQ_API_KEY"),
    }
    os.environ["DECISIONVERSE_OFFLINE"] = "true"
    os.environ.pop("GROQ_API_KEY", None)

    # Drop anything cached from an earlier import of the settings/LLM modules.
    from decisionverse.config import reset_settings_cache
    from decisionverse.llm import reset_llm

    reset_settings_cache()
    reset_llm()

    yield

    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    reset_settings_cache()
    reset_llm()
