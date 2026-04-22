"""Data loading tools — load CSV, JSON, Excel; list and drop datasets."""

from pathlib import Path

import pandas as pd

from data_science_mcp.store import Store
from data_science_mcp.utils.dtypes import build_column_summary
from data_science_mcp.utils.formatting import format_result


async def load_csv(
    store: Store,
    session_id: str,
    name: str,
    file_path: str,
    separator: str = ",",
    encoding: str = "utf-8",
) -> str:
    """Load a CSV file into the session as a named dataset."""
    path = Path(file_path)
    if not path.exists():
        return format_result({"error": f"File not found: {file_path}"})

    df = pd.read_csv(path, sep=separator, encoding=encoding)
    metadata = {
        "source": str(path),
        "format": "csv",
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
    }
    await store.save_dataset(session_id, name, df, metadata)
    return format_result({
        "status": "loaded",
        "name": name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_summary": build_column_summary(df),
    })


async def load_json(
    store: Store,
    session_id: str,
    name: str,
    file_path: str,
    orient: str = "records",
) -> str:
    """Load a JSON file into the session as a named dataset."""
    path = Path(file_path)
    if not path.exists():
        return format_result({"error": f"File not found: {file_path}"})

    df = pd.read_json(path, orient=orient)
    metadata = {
        "source": str(path),
        "format": "json",
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
    }
    await store.save_dataset(session_id, name, df, metadata)
    return format_result({
        "status": "loaded",
        "name": name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_summary": build_column_summary(df),
    })


async def load_excel(
    store: Store,
    session_id: str,
    name: str,
    file_path: str,
    sheet: str | int = 0,
) -> str:
    """Load an Excel file into the session as a named dataset."""
    path = Path(file_path)
    if not path.exists():
        return format_result({"error": f"File not found: {file_path}"})

    df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    metadata = {
        "source": str(path),
        "format": "excel",
        "sheet": str(sheet),
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
    }
    await store.save_dataset(session_id, name, df, metadata)
    return format_result({
        "status": "loaded",
        "name": name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_summary": build_column_summary(df),
    })


async def list_datasets(store: Store, session_id: str) -> str:
    """List all datasets in the current session."""
    datasets = await store.list_datasets(session_id)
    if not datasets:
        return format_result({"datasets": [], "message": "No datasets loaded"})
    return format_result({"datasets": datasets})


async def drop_dataset(store: Store, session_id: str, name: str) -> str:
    """Remove a dataset from the session."""
    dropped = await store.drop_dataset(session_id, name)
    if dropped:
        return format_result({"status": "dropped", "name": name})
    return format_result({"error": f"Dataset '{name}' not found"})
