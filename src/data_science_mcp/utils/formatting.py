"""Format results for LLM consumption."""

import json
from typing import Any


def format_result(data: Any) -> str:
    """Format a result dict/list as readable JSON for the LLM."""
    return json.dumps(data, indent=2, default=str)


def truncate_list(items: list, max_items: int = 50, message: str = "...truncated") -> list:
    """Truncate a list and append a truncation notice if needed."""
    if len(items) <= max_items:
        return items
    return items[:max_items] + [message]
