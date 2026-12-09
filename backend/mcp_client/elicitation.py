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
import sys
from typing import Any

from mcp.shared.context import RequestContext
from mcp.types import (
    ElicitRequestFormParams,
    ElicitRequestParams,
    ElicitRequestURLParams,
    ElicitResult,
    ErrorData,
)

# Type alias for client-side request context
ClientRequestContext = RequestContext

logger = logging.getLogger(__name__)


def _render_schema_field(
    field_name: str,
    field_schema: dict[str, Any],
    is_required: bool,
) -> str:
    """Render a single schema field for user display."""
    field_type = field_schema.get("type", "string")
    description = field_schema.get("description", "")
    enum_values = field_schema.get("enum", None)
    default = field_schema.get("default", None)

    lines = [f"  - {field_name} ({field_type})"]
    
    if description:
        lines.append(f"      Description: {description}")
    
    if enum_values:
        lines.append(f"      Options: {', '.join(str(v) for v in enum_values)}")
    
    if default is not None:
        lines.append(f"      Default: {default}")
    
    if is_required:
        lines.append("      Required: Yes")
    else:
        lines.append("      Required: No (press Enter to skip)")
    
    return "\n".join(lines)


def _collect_form_input(
    params: ElicitRequestFormParams,
) -> dict[str, Any]:
    """Collect user input for a form elicitation request."""
    schema = params.requestedSchema
    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    
    result = {}
    
    print(f"\n{'='*60}")
    print(f"MCP Server Request: {params.message}")
    print(f"{'='*60}\n")
    
    for field_name, field_schema in properties.items():
        print(_render_schema_field(field_name, field_schema, field_name in required))
        
        # For enum fields, show numbered options
        enum_values = field_schema.get("enum")
        if enum_values:
            print("\n      Select option:")
            for i, value in enumerate(enum_values, 1):
                print(f"        {i}. {value}")
            
            while True:
                try:
                    choice = input(f"\n      Enter choice (1-{len(enum_values)}): ").strip()
                    if not choice and field_name not in required:
                        result[field_name] = field_schema.get("default")
                        break
                    
                    idx = int(choice) - 1
                    if 0 <= idx < len(enum_values):
                        result[field_name] = enum_values[idx]
                        break
                    print(f"      Invalid choice. Please enter 1-{len(enum_values)}.")
                except (ValueError, KeyboardInterrupt):
                    if field_name not in required:
                        result[field_name] = field_schema.get("default")
                        break
                    print("      Invalid input. Please try again.")
        else:
            # For non-enum fields, collect raw input
            field_type = field_schema.get("type", "string")
            default = field_schema.get("default")
            
            while True:
                prompt = f"\n      Enter value for {field_name}"
                if default is not None:
                    prompt += f" (default: {default})"
                prompt += ": "
                
                try:
                    user_input = input(prompt).strip()
                    
                    if not user_input:
                        if field_name in required:
                            print("      This field is required. Please enter a value.")
                            continue
                        result[field_name] = default
                        break
                    
                    # Type conversion
                    if field_type == "boolean":
                        lower = user_input.lower()
                        if lower in ("true", "yes", "y", "1"):
                            result[field_name] = True
                        elif lower in ("false", "no", "n", "0"):
                            result[field_name] = False
                        else:
                            print("      Please enter 'yes' or 'no'.")
                            continue
                    elif field_type == "integer":
                        result[field_name] = int(user_input)
                    elif field_type == "number":
                        result[field_name] = float(user_input)
                    else:
                        result[field_name] = user_input
                    
                    break
                except (ValueError, KeyboardInterrupt):
                    if field_name not in required:
                        result[field_name] = default
                        break
                    print(f"      Invalid {field_type}. Please try again.")
        
        print()
    
    return result


def _collect_url_decision(params: ElicitRequestURLParams) -> str:
    """Collect user decision for a URL elicitation request."""
    print(f"\n{'='*60}")
    print(f"MCP Server Request: {params.message}")
    print(f"{'='*60}")
    print(f"\nPlease open the following URL to continue:")
    print(f"  {params.url}")
    print(f"\nWarning: This will navigate to an external site.")
    print(f"Make sure you trust the domain before proceeding.")
    
    while True:
        try:
            decision = input(
                "\nDo you want to proceed? (yes/no/cancel): "
            ).strip().lower()
            
            if decision in ("yes", "y", "accept"):
                return "accept"
            elif decision in ("no", "n", "decline"):
                return "decline"
            elif decision in ("cancel", "c"):
                return "cancel"
            else:
                print("Please enter 'yes', 'no', or 'cancel'.")
        except KeyboardInterrupt:
            return "cancel"


async def handle_elicitation(
    context: ClientRequestContext,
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
    logger.info(
        "Elicitation request received: mode=%s, request_id=%s",
        params.mode,
        context.request_id,
    )
    
    try:
        if isinstance(params, ElicitRequestURLParams):
            logger.info(
                "URL elicitation request: message='%s', url='%s'",
                params.message,
                params.url,
            )
            action = _collect_url_decision(params)
            logger.info(
                "URL elicitation completed: action=%s (request_id=%s)",
                action,
                context.request_id,
            )
            return ElicitResult(action=action)
        
        if isinstance(params, ElicitRequestFormParams):
            schema = params.requestedSchema
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            
            logger.info(
                "Form elicitation request: message='%s', fields=%d, required=%d (request_id=%s)",
                params.message,
                len(properties),
                len(required),
                context.request_id,
            )
            logger.debug(
                "Form schema: %s",
                schema,
            )
            
            # Ask user for overall decision first
            print(f"\n{'='*60}")
            print(f"Server Request: {params.message}")
            print(f"{'='*60}")
            
            while True:
                try:
                    decision = input(
                        "\nDo you want to provide this information? (yes/no/cancel): "
                    ).strip().lower()
                    
                    if decision in ("no", "n", "decline"):
                        logger.info(
                            "User declined form elicitation (request_id=%s)",
                            context.request_id,
                        )
                        return ElicitResult(action="decline")
                    elif decision in ("cancel", "c"):
                        logger.info(
                            "User cancelled form elicitation (request_id=%s)",
                            context.request_id,
                        )
                        return ElicitResult(action="cancel")
                    elif decision in ("yes", "y", "accept"):
                        break
                    else:
                        print("Please enter 'yes', 'no', or 'cancel'.")
                except KeyboardInterrupt:
                    logger.info(
                        "User cancelled form elicitation via interrupt (request_id=%s)",
                        context.request_id,
                    )
                    return ElicitResult(action="cancel")
            
            # Collect form input
            content = _collect_form_input(params)
            logger.info(
                "Form elicitation completed: fields_provided=%d, action=accept (request_id=%s)",
                len(content),
                context.request_id,
            )
            # Log field names without values (privacy)
            logger.debug(
                "Form fields provided: %s (request_id=%s)",
                list(content.keys()),
                context.request_id,
            )
            return ElicitResult(action="accept", content=content)
        
        # Unknown elicitation type
        logger.error(
            "Unsupported elicitation type: %s (request_id=%s)",
            type(params).__name__,
            context.request_id,
        )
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
