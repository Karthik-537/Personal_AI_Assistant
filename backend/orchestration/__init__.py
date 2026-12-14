"""Multi-agent orchestration system using LangGraph.

This module provides a scalable orchestration layer for routing requests
to specialized agents (Weather, Email, etc.) and coordinating multi-agent workflows.
"""

from __future__ import annotations

from backend.orchestration.agents import AGENTS, get_agent_factory, get_agent_description
from backend.orchestration.orchestrator import Orchestrator

__all__ = [
    "Orchestrator",
    "AGENTS",
    "get_agent_factory",
    "get_agent_description",
]
