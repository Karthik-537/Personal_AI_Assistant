"""Dynamic Executor: Generic task execution with lazy agent initialization.

The Executor retrieves tasks, checks dependencies, initializes agents lazily,
and executes tasks while managing the execution state.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any

from backend.config import Settings
from backend.orchestration.agents import get_agent_factory
from backend.orchestration.state import OrchestrationState, Task, TaskResult

logger = logging.getLogger(__name__)


class Executor:
    """Dynamic executor for multi-agent tasks."""

    def __init__(self, settings: Settings):
        self._settings = settings
        # Cache for agent instances: agent_name -> agent_instance
        self._agent_instances: dict[str, Any] = {}
        # Locks for preventing duplicate connections
        self._connection_locks: dict[str, asyncio.Lock] = {}

    def _get_connection_lock(self, agent_name: str) -> asyncio.Lock:
        """Get or create a connection lock for an agent."""
        if agent_name not in self._connection_locks:
            self._connection_locks[agent_name] = asyncio.Lock()
        return self._connection_locks[agent_name]

    async def _get_or_create_agent(self, agent_name: str) -> Any:
        """Get an existing agent instance or create and connect a new one.

        Uses a lock to prevent duplicate connections during concurrent requests.
        """
        if agent_name in self._agent_instances:
            return self._agent_instances[agent_name]

        lock = self._get_connection_lock(agent_name)
        async with lock:
            # Double-check after acquiring lock
            if agent_name in self._agent_instances:
                return self._agent_instances[agent_name]

            logger.info("Initializing agent '%s'", agent_name)
            factory = get_agent_factory(agent_name)
            agent = factory(self._settings)
            await agent.connect()
            self._agent_instances[agent_name] = agent
            logger.info("Agent '%s' initialized and connected", agent_name)
            return agent

    async def execute_next_task(self, state: OrchestrationState) -> OrchestrationState:
        """Execute the next available task in the plan.

        Returns:
            Updated orchestration state.
        """
        if not state.plan or state.current_task_index >= len(state.plan.tasks):
            # No more tasks to execute
            return state

        # Find the next task whose dependencies are satisfied
        task = None
        for i in range(state.current_task_index, len(state.plan.tasks)):
            candidate = state.plan.tasks[i]
            if self._can_execute_task(candidate, state.task_results):
                task = candidate
                state.current_task_index = i + 1
                break

        if task is None:
            # No executable task found (waiting for dependencies or all done)
            return state

        logger.info("Executing task %s with agent '%s'", task.task_id, task.agent)

        # Mark task as in_progress
        state.task_results[task.task_id] = TaskResult(
            task_id=task.task_id,
            agent=task.agent,
            status="in_progress",
        )

        try:
            # Get or create the agent
            agent = await self._get_or_create_agent(task.agent)

            # Build context from dependency results
            context = self._build_dependency_context(task, state.task_results)

            # Execute the task
            instruction = task.instruction
            if context:
                instruction = f"{instruction}\n\nContext from previous tasks:\n{context}"

            result = await agent.chat(instruction)

            # Mark task as completed
            state.task_results[task.task_id] = TaskResult(
                task_id=task.task_id,
                agent=task.agent,
                status="completed",
                result=result,
            )
            logger.info("Task %s completed successfully", task.task_id)

        except Exception as exc:
            logger.exception("Task %s failed", task.task_id)
            state.task_results[task.task_id] = TaskResult(
                task_id=task.task_id,
                agent=task.agent,
                status="failed",
                error=str(exc),
            )

        return state

    def _can_execute_task(self, task: Task, task_results: dict[str, TaskResult]) -> bool:
        """Check if a task's dependencies are satisfied."""
        for dep_id in task.depends_on:
            dep_result = task_results.get(dep_id)
            if not dep_result or dep_result.status != "completed":
                return False
        return True

    def _build_dependency_context(self, task: Task, task_results: dict[str, TaskResult]) -> str:
        """Build a context string from completed dependency results."""
        if not task.depends_on:
            return ""

        context_parts = []
        for dep_id in task.depends_on:
            dep_result = task_results.get(dep_id)
            if dep_result and dep_result.status == "completed" and dep_result.result:
                context_parts.append(
                    f"Task {dep_id} ({dep_result.agent}): {dep_result.result}"
                )

        return "\n".join(context_parts)

    async def check_all_tasks_complete(self, state: OrchestrationState) -> bool:
        """Check if all tasks are completed or failed."""
        if not state.plan:
            return True

        for task in state.plan.tasks:
            result = state.task_results.get(task.task_id)
            if not result or result.status in ("pending", "in_progress"):
                return False
        return True

    async def check_any_task_failed(self, state: OrchestrationState) -> bool:
        """Check if any task has failed."""
        for result in state.task_results.values():
            if result.status == "failed":
                return True
        return False

    async def close_all(self) -> None:
        """Close all initialized agents."""
        for agent_name, agent in self._agent_instances.items():
            logger.info("Closing agent '%s'", agent_name)
            try:
                await agent.close()
            except Exception as exc:
                logger.exception("Error closing agent '%s'", agent_name)
        self._agent_instances.clear()
