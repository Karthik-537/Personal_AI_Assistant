"""Execute MCP tool calls and normalize results for Gemini.

Gemini expects tool responses as strings. MCP returns CallToolResult whose
content blocks hold text (usually a JSON string for our tools). This module
unwraps that into a clean JSON string, and surfaces MCP-level errors.
"""

from __future__ import annotations

import json
import logging
import asyncio

from mcp import ClientSession
from mcp.types import (
    CallToolResult,
    ElicitResult,
    ElicitRequest,
    InputRequiredResult
)

logger = logging.getLogger(__name__)


async def execute_tool(
    session: ClientSession,
    name: str,
    arguments: dict,
) -> str:

    logger.info("Executing MCP tool %r", name)

    result = await session.call_tool(
        name,
        arguments,
        allow_input_required=True,
    )

    while isinstance(result, InputRequiredResult):

        responses = {}

        for key, request in (result.input_requests or {}).items():

            logger.info(
                "MCP requires user input: %s",
                request.model_dump(mode="json", by_alias=True),
            )
            response = await get_user_approval(request)

            responses[key] = response

        # Resume the original tool execution.
        result = await session.call_tool(
            name,
            arguments,
            input_responses=responses,
            request_state=result.request_state,
            allow_input_required=True,
        )

    if not isinstance(result, CallToolResult):
        raise RuntimeError(
            f"Unexpected result type: {type(result)}"
        )

    if result.is_error:
        error_text = ""

        if result.content:
            error_text = getattr(
                result.content[0], "text", ""
            ) or ""

        raise RuntimeError(error_text)

    if result.structured_content is not None:
        return json.dumps(
            result.structured_content,
            ensure_ascii=False,
        )

    texts = [
        c.text
        for c in (result.content or [])
        if getattr(c, "text", None) is not None
    ]

    return json.dumps(
        {"result": "\n".join(texts)},
        ensure_ascii=False,
    )


async def get_user_approval(request: ElicitRequest) -> ElicitResult:
    """Display MCP elicitation request and obtain user approval."""

    params = request.params

    print("\n" + "=" * 60)
    print("             MCP APPROVAL REQUIRED")
    print("=" * 60)

    print(f"\n{params.message}")

    schema = getattr(params, "requested_schema", {}) or {}
    properties = schema.get("properties", {})

    approval_field = properties.get("approval_choice", {})
    choices = approval_field.get("enum", [])

    if not choices:
        logger.error("No approval choices found in request schema")
        return ElicitResult(action="decline")

    print("\nAvailable choices:")

    for index, choice in enumerate(choices, start=1):
        print(f"{index}. {choice}")

    while True:
        try:
            user_input = await asyncio.to_thread(
                input,
                "\nSelect your choice (number): "
            )

            choice = user_input.strip()
            if choice not in choices:
                raise RuntimeError("Invalid approval choice")
            break
        except (ValueError, EOFError, KeyboardInterrupt):
            print("\nApproval denied.")
            return ElicitResult(action="decline")

    print(f"\nSelected: {choice}")

    return ElicitResult(
        action="accept",
        content={
            "approval_choice": choice
        }
    )
