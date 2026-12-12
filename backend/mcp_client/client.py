
from __future__ import annotations

import logging
from contextlib import AsyncExitStack
from typing import Callable, Awaitable

import httpx2

from mcp import Client, StdioServerParameters
from mcp.client import ClientRequestContext
from mcp.client.streamable_http import streamable_http_client

from mcp.types import (
    ElicitRequestParams,
    ElicitResult,
    ErrorData,
    Tool,
)

logger = logging.getLogger(__name__)


# ----------------------------------
# Elicitation callback type
# ----------------------------------

ElicitationCallback = Callable[
    [ClientRequestContext, ElicitRequestParams],
    Awaitable[ElicitResult | ErrorData],
]


class MCPClient:
    """
    MCP client supporting:

    1. Local server through stdio
    2. Remote server through Streamable HTTP

    Supports elicitation, tool discovery and dynamic execution.
    """

    def __init__(
        self,
        server_params: StdioServerParameters | None = None,
        elicitation_callback: ElicitationCallback | None = None,
    ):

        self._params = server_params
        self._elicitation_callback = elicitation_callback

        self.client: Client | None = None
        self._tools: list[Tool] | None = None

        self._exit_stack = AsyncExitStack()

    # ----------------------------------
    # Local MCP connection
    # ----------------------------------

    async def connect_local_mcp_server(self) -> None:

        if self.client is not None:
            raise RuntimeError("MCP client is already connected")

        if self._params is None:
            raise RuntimeError(
                "StdioServerParameters are required"
            )

        try:
            logger.info("Connecting to local MCP server")

            self.client = await self._exit_stack.enter_async_context(
                Client(
                    self._params,
                    elicitation_callback=self._elicitation_callback,
                    input_required_max_rounds=5,
                )
            )

            logger.info(
                "Connected. Protocol: %s",
                self.client.protocol_version,
            )

            self._tools = None

        except Exception:
            await self.disconnect()
            raise

    # ----------------------------------
    # Remote MCP connection
    # ----------------------------------

    async def connect_remote_mcp_server(
        self,
        url: str,
        headers: dict[str, str] | None = None,
    ) -> None:

        if self.client is not None:
            raise RuntimeError("MCP client is already connected")

        try:

            logger.info("Connecting to remote MCP server: %s", url)

            http_client = await self._exit_stack.enter_async_context(
                httpx2.AsyncClient(
                    headers=headers or {},
                    timeout=httpx2.Timeout(
                        30.0,
                        read=300.0,
                    ),
                )
            )

            transport = streamable_http_client(
                url=url,
                http_client=http_client,
            )

            self.client = await self._exit_stack.enter_async_context(
                Client(
                    transport,
                    elicitation_callback=self._elicitation_callback,
                    input_required_max_rounds=5,
                )
            )

            logger.info(
                "Connected. Protocol: %s",
                self.client.protocol_version,
            )

            self._tools = None

        except Exception:
            await self.disconnect()
            raise

    # ----------------------------------
    # Tool discovery
    # ----------------------------------

    async def discover_tools(self) -> list[Tool]:

        if self.client is None:
            raise RuntimeError("MCPClient is not connected")

        if self._tools is None:

            result = await self.client.list_tools()

            self._tools = list(result.tools)

            logger.info(
                "Discovered %d tools: %s",
                len(self._tools),
                [tool.name for tool in self._tools],
            )

        return self._tools

    # ----------------------------------
    # Dynamic tool execution
    # ----------------------------------

    async def call_tool(
        self,
        name: str,
        arguments: dict,
    ):

        if self.client is None:
            raise RuntimeError("MCPClient is not connected")

        logger.info("Executing MCP tool: %s", name)

        return await self.client.call_tool(
            name=name,
            arguments=arguments,
        )

    # ----------------------------------
    # Disconnect
    # ----------------------------------

    async def disconnect(self) -> None:

        await self._exit_stack.aclose()

        self.client = None
        self._tools = None

        self._exit_stack = AsyncExitStack()

        logger.info("MCP connection closed")
