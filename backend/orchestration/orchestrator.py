"""Orchestrator: Main multi-agent orchestration graph.

The Orchestrator coordinates the Supervisor, Planner, Executor, and
Response Aggregator in a fixed LangGraph topology.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from backend.config import Settings
from backend.orchestration.executor import Executor
from backend.orchestration.planner import Planner
from backend.orchestration.state import (
    OrchestrationState,
    SupervisorDecision,
)
from backend.orchestration.supervisor import Supervisor

logger = logging.getLogger(__name__)


class OrchestratorState(TypedDict):
    """State for the orchestration LangGraph."""

    user_message: str
    session_id: str
    supervisor_decision: SupervisorDecision | None
    plan: dict[str, Any] | None
    task_results: dict[str, dict[str, Any]]
    current_task_index: int
    final_response: str | None
    interrupted_agent: str | None
    interrupted_task_id: str | None
    agent_thread_ids: dict[str, str]


class Orchestrator:
    """Main multi-agent orchestrator."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._session_id = str(uuid.uuid4())

        # Initialize components
        self._supervisor = Supervisor(settings)
        self._planner = Planner(settings)
        self._executor = Executor(settings)
        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
        )

        # Build the orchestration graph
        self._checkpointer = InMemorySaver()
        self._build_graph()

    def _build_graph(self):
        """Build the fixed orchestration graph topology."""

        async def supervisor_node(state: OrchestratorState) -> OrchestratorState:
            """Supervisor node: route the request."""
            decision = await self._supervisor.route(state["user_message"])
            state["supervisor_decision"] = decision
            logger.info("Supervisor routed to: %s", decision.request_type)
            return state

        async def planner_node(state: OrchestratorState) -> OrchestratorState:
            """Planner node: create a task plan for complex requests."""
            plan = await self._planner.plan(state["user_message"])
            state["plan"] = plan.model_dump()
            state["current_task_index"] = 0
            state["task_results"] = {}
            logger.info("Planner created plan with %d tasks", len(plan.tasks))
            return state

        async def executor_node(state: OrchestratorState) -> OrchestratorState:
            """Executor node: execute the next task."""
            # Convert dicts back to Pydantic models for the executor
            from backend.orchestration.state import OrchestrationState as OrchestState, Plan, TaskResult

            orchest_state = OrchestState(
                user_message=state["user_message"],
                session_id=state["session_id"],
                supervisor_decision=SupervisorDecision.model_validate(state["supervisor_decision"])
                if state["supervisor_decision"]
                else None,
                plan=Plan.model_validate(state["plan"]) if state["plan"] else None,
                task_results={
                    k: TaskResult.model_validate(v) for k, v in state["task_results"].items()
                },
                current_task_index=state["current_task_index"],
                final_response=state["final_response"],
                interrupted_agent=state["interrupted_agent"],
                interrupted_task_id=state["interrupted_task_id"],
                agent_thread_ids=state["agent_thread_ids"],
            )

            # Check if we're resuming from an interrupt
            if state["interrupted_agent"] and state["interrupted_task_id"]:
                result = await self._handle_interrupt_resume(state, orchest_state)
                state["final_response"] = result
                state["interrupted_agent"] = None
                state["interrupted_task_id"] = None
                return state

            # Execute next task
            orchest_state = await self._executor.execute_next_task(orchest_state)

            # Convert back to dict
            state["task_results"] = {
                k: v.model_dump() for k, v in orchest_state.task_results.items()
            }
            state["current_task_index"] = orchest_state.current_task_index

            # Check for interrupt (Email Agent)
            await self._check_for_interrupt(state, orchest_state)

            return state

        async def simple_executor_node(state: OrchestratorState) -> OrchestratorState:
            """Simple executor: route directly to a single agent."""
            if not state["supervisor_decision"] or not state["supervisor_decision"].selected_agent:
                state["final_response"] = "No agent selected for this request."
                return state

            agent_name = state["supervisor_decision"].selected_agent
            logger.info("Simple executor routing to agent: %s", agent_name)

            # Get the agent from executor
            agent = await self._executor._get_or_create_agent(agent_name)

            # Check if resuming from interrupt
            if state["interrupted_agent"] == agent_name:
                if hasattr(agent, "resume_confirmation"):
                    result = await agent.resume_confirmation(state["user_message"])
                    state["final_response"] = result
                    state["interrupted_agent"] = None
                    return state

            # Execute the request
            try:
                result = await agent.chat(state["user_message"])

                # Check if agent is awaiting confirmation
                if hasattr(agent, "is_awaiting_confirmation") and agent.is_awaiting_confirmation():
                    state["interrupted_agent"] = agent_name
                    state["final_response"] = result
                    if hasattr(agent, "get_thread_id"):
                        state["agent_thread_ids"][agent_name] = agent.get_thread_id()
                else:
                    state["final_response"] = result
            except Exception as exc:
                logger.exception("Simple executor failed for agent %s", agent_name)
                state["final_response"] = f"Error: {exc}"

            return state

        async def general_handler_node(state: OrchestratorState) -> OrchestratorState:
            """General handler: respond to general queries without specialized agents."""
            system_message = SystemMessage(
                content="You are a helpful assistant. Answer the user's question directly."
            )
            response = await self._llm.ainvoke(
                [system_message, HumanMessage(content=state["user_message"])]
            )
            state["final_response"] = response.content
            return state

        async def aggregator_node(state: OrchestratorState) -> OrchestratorState:
            """Aggregator: compile final response from task results."""
            if not state["task_results"]:
                state["final_response"] = "No tasks were executed."
                return state

            # Build summary
            completed = [r for r in state["task_results"].values() if r["status"] == "completed"]
            failed = [r for r in state["task_results"].values() if r["status"] == "failed"]

            summary_parts = []
            if completed:
                summary_parts.append(f"Completed {len(completed)} task(s).")
            if failed:
                summary_parts.append(f"Failed {len(failed)} task(s).")

            # Compile results
            results_text = "\n\n".join(
                f"Task {task_id} ({result['agent']}): {result.get('result', 'No result')}"
                for task_id, result in state["task_results"].items()
                if result["status"] == "completed"
            )

            if failed:
                errors = "\n\n".join(
                    f"Task {task_id} ({result['agent']}): {result.get('error', 'Unknown error')}"
                    for task_id, result in state["task_results"].items()
                    if result["status"] == "failed"
                )
                results_text += f"\n\nErrors:\n{errors}"

            state["final_response"] = f"{'. '.join(summary_parts)}\n\n{results_text}"
            return state

        async def check_task_status_node(state: OrchestratorState) -> str:
            """Check if all tasks are complete or if more tasks remain."""
            from backend.orchestration.state import OrchestrationState as OrchestState, Plan, TaskResult

            orchest_state = OrchestState(
                user_message=state["user_message"],
                session_id=state["session_id"],
                supervisor_decision=SupervisorDecision.model_validate(state["supervisor_decision"])
                if state["supervisor_decision"]
                else None,
                plan=Plan.model_validate(state["plan"]) if state["plan"] else None,
                task_results={
                    k: TaskResult.model_validate(v) for k, v in state["task_results"].items()
                },
                current_task_index=state["current_task_index"],
                final_response=state["final_response"],
                interrupted_agent=state["interrupted_agent"],
                interrupted_task_id=state["interrupted_task_id"],
                agent_thread_ids=state["agent_thread_ids"],
            )

            all_complete = await self._executor.check_all_tasks_complete(orchest_state)
            any_failed = await self._executor.check_any_task_failed(orchest_state)

            if any_failed:
                return "aggregator"
            if all_complete:
                return "aggregator"
            return "executor"

        async def route_after_supervisor(state: OrchestratorState) -> str:
            """Route after supervisor based on request type."""
            decision = state["supervisor_decision"]
            if not decision:
                return "general"

            request_type = decision.request_type
            if request_type == "simple":
                return "simple_executor"
            elif request_type == "complex":
                return "planner"
            else:
                return "general"

        # Build graph
        builder = StateGraph(OrchestratorState)

        # Add nodes
        builder.add_node("supervisor", supervisor_node)
        builder.add_node("planner", planner_node)
        builder.add_node("executor", executor_node)
        builder.add_node("simple_executor", simple_executor_node)
        builder.add_node("general", general_handler_node)
        builder.add_node("aggregator", aggregator_node)
        builder.add_node("check_task_status", check_task_status_node)

        # Add edges
        builder.add_edge(START, "supervisor")
        builder.add_conditional_edges("supervisor", route_after_supervisor, ["simple_executor", "planner", "general"])
        builder.add_edge("planner", "executor")
        builder.add_conditional_edges("check_task_status", check_task_status_node, ["executor", "aggregator"])
        builder.add_edge("executor", "check_task_status")
        builder.add_edge("simple_executor", END)
        builder.add_edge("general", END)
        builder.add_edge("aggregator", END)

        self._graph = builder.compile(checkpointer=InMemorySaver())

    async def _check_for_interrupt(self, state: OrchestratorState, orchest_state: Any) -> None:
        """Check if any agent is awaiting confirmation and update state."""
        # Get the last executed task
        if orchest_state.current_task_index > 0:
            last_task_index = orchest_state.current_task_index - 1
            if orchest_state.plan and last_task_index < len(orchest_state.plan.tasks):
                last_task = orchest_state.plan.tasks[last_task_index]
                agent_name = last_task.agent

                # Check if the agent is awaiting confirmation
                agent = self._executor._agent_instances.get(agent_name)
                if agent and hasattr(agent, "is_awaiting_confirmation") and agent.is_awaiting_confirmation():
                    state["interrupted_agent"] = agent_name
                    state["interrupted_task_id"] = last_task.task_id
                    if hasattr(agent, "get_thread_id"):
                        state["agent_thread_ids"][agent_name] = agent.get_thread_id()
                    logger.info("Agent '%s' is awaiting confirmation", agent_name)

    async def _handle_interrupt_resume(self, state: OrchestratorState, orchest_state: Any) -> str:
        """Handle resuming from an interrupt."""
        agent_name = state["interrupted_agent"]
        agent = self._executor._agent_instances.get(agent_name)

        if not agent:
            return f"Agent '{agent_name}' not found for resume."

        if hasattr(agent, "resume_confirmation"):
            result = await agent.resume_confirmation(state["user_message"])
            # Update the task result
            if state["interrupted_task_id"]:
                from backend.orchestration.state import TaskResult
                orchest_state.task_results[state["interrupted_task_id"]] = TaskResult(
                    task_id=state["interrupted_task_id"],
                    agent=agent_name,
                    status="completed",
                    result=result,
                )
            return result

        return "Cannot resume: agent does not support confirmation resumption."

    async def chat(self, message: str) -> str:
        """Process a user message through the orchestration graph.

        Args:
            message: The user's message.

        Returns:
            The final response from the orchestration.
        """
        initial_state: OrchestratorState = {
            "user_message": message,
            "session_id": self._session_id,
            "supervisor_decision": None,
            "plan": None,
            "task_results": {},
            "current_task_index": 0,
            "final_response": None,
            "interrupted_agent": None,
            "interrupted_task_id": None,
            "agent_thread_ids": {},
        }

        config = {
            "configurable": {"thread_id": self._session_id},
            "recursion_limit": self._settings.max_tool_rounds * 2 + 10,
        }

        result = await self._graph.ainvoke(initial_state, config)
        return result["final_response"] or "No response generated."

    async def close(self) -> None:
        """Close all agents and clean up resources."""
        await self._executor.close_all()
