"""Email agent — LangGraph + Gemini over the remote Gmail MCP server.

Reuses backend.mcp_client.client.MCPClient for the MCP connection (OAuth
Bearer auth via integrations.gmail.auth) and backend.config.Settings
for Gemini configuration.

Safety model: tools whose names match DANGEROUS_TOOL_MARKERS (send, delete,
trash, modify, ...) are wrapped so the model cannot execute them directly.
Calling one records a pending action and returns a "confirmation required"
message; the action only runs when the user explicitly confirms in chat().
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage
)
from langchain_core.tools import BaseTool, StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from backend.mcp_client.langchain_adapter import (
    convert_mcp_tools_to_langchain
)
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from integrations.gmail import GMAIL_MCP_URL
from integrations.gmail.auth import get_credentials
from backend.config import Settings
from backend.mcp_client.client import MCPClient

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

        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
        )

        self._mcp = MCPClient()

        self._history: list = []
        self._tools: list[BaseTool] = []
        self._tools_by_name: dict[str, BaseTool] = {}
        self._pending_action: tuple[str, dict] | None = None
        self._llm_with_tools = None
        self._graph = None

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
        logger.info(
            "Discovered %s MCP tools",
            len(mcp_tools)
        )

        # Convert MCP tools into LangChain tools
        raw_tools = convert_mcp_tools_to_langchain(
            mcp_tools,
            self._mcp.session
        )

        self._tools_by_name = {t.name: t for t in raw_tools}
        self._tools = [self._guard_if_dangerous(t) for t in raw_tools]

        self._llm_with_tools = self._llm.bind_tools(self._tools)
        self._build_graph()

    def _guard_if_dangerous(self, tool: BaseTool) -> BaseTool:
        """Wrap send/delete-type tools so they require user confirmation."""
        if not _is_dangerous(tool.name):
            return tool

        async def guarded(**kwargs):
            self._pending_action = (tool.name, kwargs)
            return (
                "This action requires explicit user confirmation and has NOT "
                "been executed. Summarize exactly what will happen (recipients, "
                "subject, content, or affected messages) and ask the user to "
                "confirm. Do not call this tool again until they reply."
            )

        return StructuredTool(
            name=tool.name,
            description=(
                (tool.description or tool.name)
                + " [Requires explicit user confirmation before execution.]"
            ),
            args_schema=tool.args_schema,
            coroutine=guarded,
        )

    def _build_graph(self) -> None:
        """Construct and compile the LangGraph workflow."""

        async def tool_node(state: MessagesState):
            """Performs the tool call"""
            result = []
            for tool_call in state["messages"][-1].tool_calls:
                tool = self._tools_by_name.get(tool_call["name"])
                observation = await tool.coroutine(**tool_call["args"])
                logger.info(f"Tool result: {observation}")
                result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
            return {"messages": result}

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
                   modify labels, etc.) require explicit user confirmation —
                   the tools enforce this automatically. When that happens,
                   clearly tell the user what you are about to do and wait for
                   their confirmation.
                4. Creating drafts is safe and does not need confirmation.
                5. If a tool fails, explain the failure.
                6. Keep answers clear and concise.
                """
            )
            response = self._llm_with_tools.invoke(
                [system_message] + state["messages"]
            )
            return {"messages": [response]}

        builder = StateGraph(MessagesState)
        builder.add_node("assistant", assistant)
        builder.add_node("tools", tool_node)

        builder.add_edge(START, "assistant")
        builder.add_conditional_edges(
            "assistant",
            tools_condition,
            {"tools": "tools", END: END},
        )
        builder.add_edge("tools", "assistant")

        self._graph = builder.compile()

    async def chat(self, message: str) -> str:
        """Process a user message, handling pending confirmations first."""
        if self._graph is None:
            raise RuntimeError(
                "Email agent is not connected. Call connect() first."
            )

        if self._pending_action is not None:
            decision = _classify_confirmation(message)
            if decision is not None:
                return await self._resolve_pending(decision, message)
            # Unrelated message — keep the pending action alive.

        self._history.append(HumanMessage(content=message))
        try:
            result = await self._graph.ainvoke(
                {"messages": self._history},
                config={
                    "recursion_limit": self._settings.max_tool_rounds * 2 + 5
                },
            )
            self._history = result["messages"]
        except Exception as e:
            logger.exception(f"Agent execution failed:{e}")

        return _message_text(self._history[-1])

    async def _resolve_pending(self, decision: str, message: str) -> str:
        """Execute or cancel the pending dangerous action."""
        name, args = self._pending_action
        self._pending_action = None
        self._history.append(HumanMessage(content=message))

        if decision == "no":
            self._history.append(
                AIMessage(content=f"Cancelled the pending '{name}' action.")
            )
            return f"Cancelled — '{name}' was not executed."

        tool = self._tools_by_name.get(name)
        if tool is None:
            self._history.append(
                AIMessage(content=f"Pending tool '{name}' is no longer available.")
            )
            return f"Error: tool '{name}' is not available."

        try:
            result = await tool.ainvoke(args)
        except Exception as exc:  # noqa: BLE001 — surface tool failure to user
            logger.exception("Pending action %r failed", name)
            result = f"failed: {exc}"

        self._history.append(
            AIMessage(content=f"[Confirmed] '{name}' executed. Result: {result}")
        )
        return f"Confirmed — '{name}' executed.\n{result}"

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
