"""Planner: Task decomposition for multi-agent workflows.

The Planner breaks complex requests into smaller tasks, assigns them to
appropriate agents, and identifies dependencies between tasks.
"""

from __future__ import annotations

import logging
import uuid

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

from backend.config import Settings
from backend.orchestration.agents import list_agent_descriptions
from backend.orchestration.state import Plan, Task

logger = logging.getLogger(__name__)


class Planner:
    """Task planner for multi-agent workflows."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.2,
        )
        self._llm_structured = self._llm.with_structured_output(Plan)

        # Build agent descriptions string
        agent_descriptions = list_agent_descriptions()
        self._agent_info = "\n".join(
            f"- {name}: {desc}"
            for name, desc in agent_descriptions.items()
        )
        self._registered_agents = list(agent_descriptions.keys())

    async def plan(self, user_message: str) -> Plan:
        """Decompose a complex request into tasks.

        Returns:
            Plan with a list of tasks in execution order.
        """
        system_prompt = f"""You are a task planner that breaks complex requests into smaller tasks.

Available agents:
{self._agent_info}

Break the user's request into a sequence of tasks. Each task should:
- Have a unique task_id (use format like "task_1", "task_2", etc.)
- Be assigned to one of the available agents
- Have a clear instruction that the agent can execute
- List any task_ids it depends on (empty list if no dependencies)

Guidelines:
- Tasks without dependencies can execute in any order.
- Tasks with dependencies must wait for their prerequisites to complete.
- Only use agent names from the available list.
- Ensure the task flow logically completes the user's request.
- If information from one task is needed in another, create a dependency.

Example:
User: "Check tomorrow's weather and email the forecast to John."
Plan:
- task_1: weather agent - "Get tomorrow's weather forecast." (no dependencies)
- task_2: email agent - "Email the weather forecast to John." (depends on task_1)
"""

        try:
            plan = await self._llm_structured.ainvoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_message),
                ]
            )

            # Validate that all agents are registered
            for task in plan.tasks:
                if task.agent not in self._registered_agents:
                    logger.warning(
                        "Planner assigned task '%s' to unregistered agent '%s'",
                        task.task_id,
                        task.agent,
                    )
                    raise ValueError(
                        f"Task '{task.task_id}' assigned to unregistered agent '{task.agent}'. "
                        f"Available agents: {self._registered_agents}"
                    )

            # Ensure task_ids are unique
            task_ids = [t.task_id for t in plan.tasks]
            if len(task_ids) != len(set(task_ids)):
                raise ValueError("Plan contains duplicate task_ids")

            # Validate dependencies reference existing tasks
            for task in plan.tasks:
                for dep in task.depends_on:
                    if dep not in task_ids:
                        raise ValueError(
                            f"Task '{task.task_id}' depends on non-existent task '{dep}'"
                        )

            logger.info(
                "Planner created plan with %d tasks: %s",
                len(plan.tasks),
                [f"{t.task_id}({t.agent})" for t in plan.tasks],
            )

            return plan

        except Exception as exc:
            logger.exception("Planner failed to create plan")
            raise RuntimeError(f"Planner failed: {exc}") from exc
