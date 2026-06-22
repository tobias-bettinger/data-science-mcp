"""SQL query tool — run read-only SQL across all of a session's datasets.

Every loaded dataset is registered as a table in a per-request in-memory SQLite
database, so the LLM can filter, aggregate, and JOIN across sheets/datasets with
plain SQL. The database is built fresh from the session's Redis-backed datasets on
each call (never persisted), which inherits the per-user isolation of the store.

Safety: data is loaded with full privileges, then a read-only authorizer is
installed before the user's query runs — only SELECT/READ/function calls are
permitted; INSERT, UPDATE, DROP, ATTACH, etc. are denied. (Python's sqlite3 also
disables extension loading by default.)
"""

import json
import sqlite3
import warnings

import pandas as pd

from data_science_mcp.store import Store
from data_science_mcp.utils.formatting import format_result

# Actions allowed once the data is loaded and the user's query runs.
_READ_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,  # WITH RECURSIVE CTEs
}


def _readonly_authorizer(action, arg1, arg2, db_name, source):
    """Permit read-only operations only; deny everything else."""
    return sqlite3.SQLITE_OK if action in _READ_ACTIONS else sqlite3.SQLITE_DENY


def _records(df: pd.DataFrame) -> list[dict]:
    """Convert a DataFrame to JSON-safe records (NaN→null, numpy/dates→native)."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _schema(loaded: dict[str, pd.DataFrame]) -> list[dict]:
    """Describe the available tables and their columns."""
    return [
        {
            "table": name,
            "rows": len(df),
            "columns": [{"name": c, "type": str(df[c].dtype)} for c in df.columns],
        }
        for name, df in loaded.items()
    ]


async def sql_query(
    store: Store,
    session_id: str,
    query: str,
    save_as: str = "",
    limit: int = 100,
) -> str:
    """Run a read-only SQL query across all datasets in the session.

    An empty query returns the available tables and their schema instead.
    """
    datasets = await store.list_datasets(session_id)
    if not datasets:
        return format_result({
            "error": "No datasets loaded. Load a file first (e.g. load_excel).",
        })

    loaded = {d["name"]: await store.load_dataset(session_id, d["name"]) for d in datasets}

    # Empty query → act as a schema browser.
    if not query.strip():
        return format_result({
            "message": "Available tables. Reference them by name; quote names with spaces (\"my table\").",
            "tables": _schema(loaded),
        })

    conn = sqlite3.connect(":memory:")
    try:
        # pandas warns about non-SQLAlchemy connections; harmless for sqlite3.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)

            # 1) Load data with full privileges (trusted).
            for name, df in loaded.items():
                df.to_sql(name, conn, index=False, if_exists="replace")

            # 2) Lock the connection down to read-only before running user SQL.
            conn.set_authorizer(_readonly_authorizer)

            try:
                result_df = pd.read_sql_query(query, conn)
            except Exception as e:
                return format_result({
                    "error": f"Query failed: {e}",
                    "hint": (
                        "Only read-only SELECT queries are allowed. Table names match the "
                        "loaded dataset names; quote names containing spaces."
                    ),
                    "tables": _schema(loaded),
                })
    finally:
        conn.close()

    total = len(result_df)
    preview = result_df.head(max(0, limit))

    saved_as = None
    if save_as.strip():
        metadata = {
            "source": "sql_query",
            "format": "derived",
            "query": query,
            "rows": total,
            "columns": len(result_df.columns),
            "column_names": result_df.columns.tolist(),
        }
        await store.save_dataset(session_id, save_as.strip(), result_df, metadata)
        saved_as = save_as.strip()

    response = {
        "query": query,
        "row_count": total,
        "columns": result_df.columns.tolist(),
        "preview": _records(preview),
        "preview_truncated": total > len(preview),
    }
    if saved_as:
        response["saved_as"] = saved_as
        response["next"] = (
            f"Explore the result with explore_dataset(dataset='{saved_as}') "
            f"or chart it with visualize(dataset='{saved_as}', ...)."
        )
    return format_result(response)
