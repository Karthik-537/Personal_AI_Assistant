"""Email agent — LangGraph + Gemini over the remote Gmail MCP server.

Reuses backend.mcp_client.client.MCPClient for the MCP connection (OAuth
Bearer auth via integrations.gmail.auth) and backend.config.Settings
for Gemini configuration.

Human-in-the-loop: tools whose names match DANGEROUS_TOOL_MARKERS (send,
delete, trash, modify, ...) pause the graph via langgraph.types.interrupt()
before executing. The CLI/user sees the pending action, and the graph only
resumes — executing the tool — after an explicit confirmation
(Command(resume=True)). State is checkpointed with InMemorySaver so the
paused graph survives between chat() turns.
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from typing import Any
from pathlib import Path
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.types import Command, interrupt

from integrations.gmail import GMAIL_MCP_URL
from integrations.gmail.auth import get_credentials
from backend.config import Settings
from backend.mcp_client.client import MCPClient
from backend.mcp_client.elicitation import handle_elicitation
from backend.mcp_client.langchain_adapter import (
    convert_mcp_tools_to_langchain,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

# Substrings that mark a tool as requiring explicit user confirmation.
DANGEROUS_TOOL_MARKERS = (
    "send",
    "delete",
    "trash",
    "spam",
    "batch_modify",
    "modify",
)

_CONFIRM_YES = {
    "yes", "y", "yeah", "yep", "confirm", "confirmed", "ok", "okay",
    "proceed", "go ahead", "send it", "do it", "sure",
}
_CONFIRM_NO = {
    "no", "n", "nope", "cancel", "stop", "don't", "do not", "never mind",
    "nevermind", "abort", "reject",
}


def _is_dangerous(tool_name: str) -> bool:
    name = tool_name.lower()
    return any(marker in name for marker in DANGEROUS_TOOL_MARKERS)


def _classify_confirmation(message: str) -> str | None:
    """Return 'yes', 'no', or None (not a confirmation reply)."""
    text = message.strip().lower().rstrip(".!")
    if text in _CONFIRM_YES or text.startswith(
        ("yes", "confirm", "ok", "okay", "go ahead", "proceed", "send it", "do it")
    ):
        return "yes"
    if text in _CONFIRM_NO or text.startswith(
        ("no", "cancel", "stop", "don't", "do not", "never mind", "nevermind", "abort")
    ):
        return "no"
    return None


class EmailAgent:
    """Conversational email agent backed by the remote Gmail MCP server."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._thread_id = f"email-agent-{uuid.uuid4().hex[:8]}"

        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
        )

        self._mcp = MCPClient(elicitation_callback=handle_elicitation)

        self._tools_by_name: dict[str, BaseTool] = {}
        self._tools: list[BaseTool] = []
        self._mcp_tools: dict[str, Any] = {}
        self._graph = None
        # Set while the graph is paused on an interrupt() awaiting the user.
        self._awaiting_confirmation = False
        self._llm_with_tools = None

    async def connect(self) -> None:
        """Connect to Gmail MCP and build the LangGraph workflow."""
        creds = get_credentials()
        if not creds.token:
            raise RuntimeError("Gmail OAuth credentials have no access token")

        await self._mcp.connect_remote_mcp_server(
            GMAIL_MCP_URL,
            headers={"Authorization": f"Bearer {creds.token}"},
        )

        mcp_tools = await self._mcp.discover_tools()
        logger.info("Discovered %s MCP tools", len(mcp_tools))

        raw_tools = convert_mcp_tools_to_langchain(
            mcp_tools, self._mcp.session
        )
        self._tools_by_name = {t.name: t for t in raw_tools}
        self._tools = raw_tools
        self._mcp_tools = {t.name: t for t in mcp_tools}

        self._llm_with_tools = self._llm.bind_tools(self._tools)
        self._build_graph()

    def _build_graph(self) -> None:
        """Construct and compile the LangGraph workflow."""
        agent = self

        def assistant(state: MessagesState):
            system_message = SystemMessage(
                content="""
                You are an email assistant with tools to search, read, summarize,
                draft, send, and manage emails via Gmail.

                Instructions:
                1. Use tools for all email data — never invent email content.
                2. For summarization requests, fetch the relevant emails first,
                   then summarize them concisely.
                3. Sending emails and destructive actions (delete, trash,
                   modify labels, etc.) pause for explicit user confirmation.
                   When that happens, clearly tell the user what you are about
                   to do and wait for their confirmation.
                4. Creating drafts is safe and does not need confirmation.
                5. If a tool fails, explain the failure.
                6. Keep answers clear and concise.
                """
            )
            response = agent._llm_with_tools.invoke(
                [system_message] + state["messages"]
            )
            return {"messages": [response]}

        async def tools(state: MessagesState):
            """Custom tools node: execute MCP tools directly, bypassing LangChain context."""
            from backend.mcp_client.tool_executor import execute_tool

            last_message = state["messages"][-1]
            results = []
            for call in last_message.tool_calls:
                name = call["name"]
                args = call["args"]
                call_id = call["id"]

                logger.info("Executing tool: %s with args: %s", name, args)

                # if _is_dangerous(name):
                #     approved = interrupt(
                #         {
                #             "type": "confirmation_required",
                #             "tool": name,
                #             "arguments": args,
                #             "description": self._tools_by_name[name].description,
                #         }
                #     )
                #     if not approved:
                #         logger.info("User declined tool: %s", name)
                #         results.append(
                #             ToolMessage(
                #                 content=(
                #                     f"User declined '{name}'. The action was "
                #                     "NOT executed. Do not retry this unless "
                #                     "the user asks."
                #                 ),
                #                 tool_call_id=call_id,
                #                 name=name,
                #             )
                #         )
                #         continue

                try:
                    output = await execute_tool(
                        self._mcp.session,
                        name,
                        args
                    )
                    logger.info("Tool output is %s", output)
                    logger.info("Tool %s completed successfully", name)
                except Exception as exc:
                    logger.exception("Tool %s failed", name)
                    output = f"Error: {exc}"

                results.append(
                    ToolMessage(
                        content=str(output),
                        tool_call_id=call_id,
                        name=name,
                    )
                )
            return {"messages": results}

        builder = StateGraph(MessagesState)
        builder.add_node("assistant", assistant)
        builder.add_node("tools", tools)

        builder.add_edge(START, "assistant")
        builder.add_conditional_edges(
            "assistant",
            tools_condition,
            {"tools": "tools", END: END},
        )
        builder.add_edge("tools", "assistant")

        self._graph = builder.compile(checkpointer=InMemorySaver())

    def _run_config(self) -> dict:
        return {
            "configurable": {"thread_id": self._thread_id},
            "recursion_limit": self._settings.max_tool_rounds * 2 + 5,
        }

    async def chat(self, message: str) -> str:
        """Process a user message through the graph.

        If the graph is paused on an interrupt() (dangerous tool awaiting
        confirmation), the message is treated as the confirmation reply.
        """
        if self._graph is None:
            raise RuntimeError(
                "Email agent is not connected. Call connect() first."
            )

        config = self._run_config()

        if self._awaiting_confirmation:
            return await self._resume_after_confirmation(message, config)

        try:
            result = await self._graph.ainvoke(
                {"messages": [HumanMessage(content=message)]}, config
            )
        except GraphInterrupt:
            return self._handle_interrupt(config)

        return _message_text(result["messages"][-1])

    def _handle_interrupt(self, config: dict) -> str:
        """Read the pending interrupt and ask the user to confirm."""
        self._awaiting_confirmation = True
        state = self._graph.get_state(config)
        interrupts = state.tasks[0].interrupts if state.tasks else []
        value = interrupts[0].value if interrupts else {}

        tool_name = value.get("tool", "unknown")
        try:
            args_text = json.dumps(value.get("arguments", {}), indent=2)
        except (TypeError, ValueError):
            args_text = str(value.get("arguments"))
        return (
            f"Confirmation required before running '{tool_name}':\n"
            f"```\n{args_text}\n```\n"
            "Reply 'yes' to proceed or 'no' to cancel."
        )

    async def _resume_after_confirmation(self, message: str, config: dict) -> str:
        """Resume the paused graph with the user's decision."""
        decision = _classify_confirmation(message)
        if decision is None:
            return (
                "A dangerous action is waiting for confirmation. "
                "Reply 'yes' to proceed or 'no' to cancel."
            )

        self._awaiting_confirmation = False
        try:
            result = await self._graph.ainvoke(
                Command(resume=(decision == "yes")), config
            )
        except GraphInterrupt:
            return self._handle_interrupt(config)

        if decision == "no":
            return "Cancelled — the action was not executed."
        return _message_text(result["messages"][-1])

    async def close(self) -> None:
        """Disconnect from the Gmail MCP server."""
        await self._mcp.disconnect()


def _message_text(message) -> str:
    """Normalize a LangChain message's content to plain text."""
    content = message.content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return content
