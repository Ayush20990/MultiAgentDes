"""DecisionVerse - Multi-Agent Decision Intelligence System."""

__version__ = "1.0.0"

from decisionverse.config import Settings, get_settings
from decisionverse.scenarios import SCENARIOS, get_scenario, list_scenarios

__all__ = [
    "__version__",
    "Settings",
    "get_settings",
    "SCENARIOS",
    "get_scenario",
    "list_scenarios",
]
