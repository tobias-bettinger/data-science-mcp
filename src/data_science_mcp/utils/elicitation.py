"""Elicitation helpers with graceful fallback for clients that don't support it."""

from dataclasses import dataclass
from typing import Any

from fastmcp import Context


@dataclass
class ElicitResult:
    action: str  # "accept", "decline", "cancel", or "unsupported"
    data: Any = None


async def try_elicit(
    ctx: Context | None,
    message: str,
    response_type: type,
    default: Any = None,
) -> ElicitResult:
    """Try to elicit input from the user. Falls back gracefully if unsupported.

    If the client doesn't support elicitation or ctx is None, returns the default
    value with action="accept" (auto-accept suggested defaults).
    """
    if ctx is None:
        return ElicitResult(action="accept", data=default)

    try:
        result = await ctx.elicit(message=message, response_type=response_type)
        return ElicitResult(action=result.action, data=result.data)
    except Exception:
        # Client doesn't support elicitation — use defaults
        return ElicitResult(action="accept", data=default)
