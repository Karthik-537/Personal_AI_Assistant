"""Agent configuration registry.

Simple dictionary-based registry for specialized agents. New agents can be
registered by adding entries to the AGENTS dictionary without modifying
the orchestration graph topology.
"""

from __future__ import annotations

from typing import Any, Callable

from backend.agent.email_agent import EmailAgent
from backend.agent.weather_agent import WeatherAgent
from backend.config import Settings


def _create_email_agent(settings: Settings) -> EmailAgent:
    """Factory function for EmailAgent."""
    return EmailAgent(settings)


def _create_weather_agent(settings: Settings) -> WeatherAgent:
    """Factory function for WeatherAgent."""
    return WeatherAgent(settings)


# Agent registry: maps agent names to factory functions and descriptions
AGENTS: dict[str, dict[str, Any]] = {
    "weather": {
        "factory": _create_weather_agent,
        "description": "Handles weather and forecast queries.",
    },
    "email": {
        "factory": _create_email_agent,
        "description": "Handles email search, reading, composing and sending.",
    },
}


def get_agent_factory(agent_name: str) -> Callable[[Settings], Any]:
    """Get the factory function for an agent by name.

    Raises:
        KeyError: If the agent name is not registered.
    """
    if agent_name not in AGENTS:
        raise KeyError(f"Agent '{agent_name}' is not registered. Available agents: {list(AGENTS.keys())}")
    return AGENTS[agent_name]["factory"]


def get_agent_description(agent_name: str) -> str:
    """Get the description for an agent by name.

    Raises:
        KeyError: If the agent name is not registered.
    """
    if agent_name not in AGENTS:
        raise KeyError(f"Agent '{agent_name}' is not registered. Available agents: {list(AGENTS.keys())}")
    return AGENTS[agent_name]["description"]


def list_agent_names() -> list[str]:
    """Return a list of all registered agent names."""
    return list(AGENTS.keys())


def list_agent_descriptions() -> dict[str, str]:
    """Return a mapping of agent names to their descriptions."""
    return {name: info["description"] for name, info in AGENTS.items()}
