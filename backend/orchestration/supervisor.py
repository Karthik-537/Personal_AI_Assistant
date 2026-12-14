"""Supervisor: LLM-based routing for incoming requests.

The Supervisor analyzes user intent and routes requests to the appropriate
agent or planner. It uses structured output to make consistent routing decisions.
"""

from __future__ import annotations

import logging

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from backend.config import Settings
from backend.orchestration.agents import list_agent_descriptions
from backend.orchestration.state import SupervisorDecision

logger = logging.getLogger(__name__)


class Supervisor:
    """LLM-based request router."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.1,  # Low temperature for consistent routing
        )
        self._llm_structured = self._llm.with_structured_output(SupervisorDecision)

        # Build agent descriptions string for the system prompt
        agent_descriptions = list_agent_descriptions()
        self._agent_info = "\n".join(
            f"- {name}: {desc}"
            for name, desc in agent_descriptions.items()
        )

    async def route(self, user_message: str) -> SupervisorDecision:
        """Analyze the user message and determine routing.

        Returns:
            SupervisorDecision with request_type and selected_agent (if simple).
        """
        system_prompt = f"""You are a supervisor that routes user requests to specialized agents.

Available agents:
{self._agent_info}

Classify the request as one of:
- simple: A request that can be handled by a single specialized agent
- complex: A request that requires multiple agents working together
- general: A general query that does not require a specialized agent

For simple requests, identify which agent should handle it.
For complex requests, set selected_agent to None (the planner will handle it).
For general requests, set selected_agent to None and handle the query directly.

Be precise: only classify as complex if the request explicitly requires
multiple different capabilities (e.g., "check weather and email the forecast").
"""

        try:
            decision = await self._llm_structured.ainvoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_message),
                ]
            )
            logger.info(
                "Supervisor decision: %s -> %s (agent: %s)",
                decision.request_type,
                decision.reasoning,
                decision.selected_agent,
            )

            # Validate that selected_agent is actually registered
            if decision.selected_agent and decision.selected_agent not in list_agent_descriptions():
                logger.warning(
                    "Supervisor selected unregistered agent '%s', treating as general query",
                    decision.selected_agent,
                )
                decision.request_type = "general"
                decision.selected_agent = None

            return decision
        except Exception as exc:
            logger.exception("Supervisor routing failed, defaulting to general query")
            # Fallback to general query on error
            return SupervisorDecision(
                request_type="general",
                selected_agent=None,
                reasoning=f"Routing failed with error: {exc}",
            )
