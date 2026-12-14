"""State models for orchestration.

Pydantic models for the orchestration workflow state, including task definitions,
execution results, and routing decisions.
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class Task(BaseModel):
    """A single task in a multi-agent workflow."""

    task_id: str = Field(description="Unique identifier for this task")
    agent: str = Field(description="Name of the agent to execute this task")
    instruction: str = Field(description="Natural language instruction for the agent")
    depends_on: list[str] = Field(
        default_factory=list,
        description="List of task_ids this task depends on"
    )


class TaskResult(BaseModel):
    """Result of executing a task."""

    task_id: str
    agent: str
    status: str = Field(description="One of: pending, in_progress, completed, failed")
    result: str | None = None
    error: str | None = None


class SupervisorDecision(BaseModel):
    """Routing decision from the Supervisor."""

    request_type: str = Field(
        description="One of: simple, complex, general"
    )
    selected_agent: str | None = Field(
        default=None,
        description="For simple requests: the agent to route to"
    )
    reasoning: str = Field(description="Explanation for the decision")


class Plan(BaseModel):
    """Task plan from the Planner."""

    tasks: list[Task] = Field(description="List of tasks in execution order")
    reasoning: str = Field(description="Explanation of the plan")


class OrchestrationState(BaseModel):
    """State for the orchestration graph."""

    user_message: str
    session_id: str
    supervisor_decision: SupervisorDecision | None = None
    plan: Plan | None = None
    task_results: dict[str, TaskResult] = Field(default_factory=dict)
    current_task_index: int = 0
    final_response: str | None = None
    # For interrupt resumption
    interrupted_agent: str | None = None
    interrupted_task_id: str | None = None
    agent_thread_ids: dict[str, str] = Field(default_factory=dict)
