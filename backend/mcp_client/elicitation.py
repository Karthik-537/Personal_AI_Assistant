"""MCP elicitation handler for form-based user interaction.

This module provides the elicitation callback that handles server-initiated
user approval requests (e.g., Gmail MCP data protection policy approvals).

The callback supports:
- Form mode: structured data collection with JSON Schema validation
- URL mode: directing users to external URLs for sensitive interactions
- Accept, decline, and cancel responses
"""

from __future__ import annotations

import logging
from mcp.types import (
    ElicitRequestFormParams,
    ElicitRequestParams,
    ElicitRequestURLParams,
    ElicitResult,
    ErrorData,
)

logger = logging.getLogger(__name__)


async def handle_elicitation(
    context,
    params: ElicitRequestParams,
) -> ElicitResult | ErrorData:
    """Handle MCP elicitation requests from the server.
    
    This callback is invoked when the MCP server requires user input
    (e.g., Gmail MCP data protection policy approval).
    
    Args:
        context: The client request context with session and request ID.
        params: The elicitation parameters (form or URL mode).
    
    Returns:
        ElicitResult with action ("accept", "decline", "cancel") and content.
        ErrorData if the request is unsupported or invalid.
    """
    print("\nMCP Elicitation:", params.message)
    
    try:

        # Case 1: Form-based elicitation
        if isinstance(params, ElicitRequestFormParams):

            schema = params.requested_schema
            properties = schema.get("properties", {})
            required = schema.get("required", [])

            content = {}

            for field, definition in properties.items():

                choices = definition.get("enum")

                if choices:
                    print(f"\n{field}: {choices}")

                value = input(f"Enter {field}: ").strip()

                if field in required and not value:
                    print("Required field cannot be empty.")
                    return ElicitResult(action="decline")

                if not value:
                    content[field] = None
                elif definition.get("type") == "boolean":
                    if value.lower() not in ("true", "false"):
                        return ElicitResult(action="decline")
                    content[field] = value.lower() == "true"
                else:
                    if choices and value not in choices:
                        return ElicitResult(action="decline")
                    content[field] = value

            return ElicitResult(
                action="accept",
                content=content
            )

        # Case 2: URL-based elicitation
        elif isinstance(params, ElicitRequestURLParams):

            print("Requested URL:", params.url)

            approval = input(
                "Do you approve this URL interaction? (yes/no): "
            ).strip().lower()

            return ElicitResult(
                action="accept" if approval == "yes" else "decline"
            )
        else:
            return ErrorData(
                code=-32601,
                message=f"Unsupported elicitation type: {type(params).__name__}",
            )
    
    except Exception as exc:
        logger.exception(
            "Error handling elicitation request (request_id=%s)",
            context.request_id,
        )
        return ErrorData(
            code=-32603,
            message=f"Elicitation handling error: {exc}",
        )
