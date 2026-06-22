"""Data loading tools — load CSV, JSON, Excel; list and drop datasets."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from fastmcp import Context

from data_science_mcp.store import Store
from data_science_mcp.utils.diagnosis import detect_csv_structure, diagnose_dataframe
from data_science_mcp.utils.dtypes import build_column_summary
from data_science_mcp.utils.elicitation import try_elicit
from data_science_mcp.utils.formatting import format_result


@dataclass
class CsvLoadConfig:
    skip_rows: int
    separator: str


async def load_csv(
    store: Store,
    session_id: str,
    name: str,
    file_path: str,
    separator: str = "auto",
    encoding: str = "utf-8",
    ctx: Context | None = None,
) -> str:
    """Load a CSV file into the session as a named dataset."""
    path = Path(file_path)
    if not path.exists():
        return format_result({"error": f"File not found: {file_path}"})

    # --- Stufe 1: Smart Load — analyze raw file structure ---
    structure = detect_csv_structure(file_path, encoding=encoding)
    if "error" in structure:
        return format_result({"error": structure["error"]})

    detected_sep = structure["separator"]
    skip_rows = structure["skip_rows"]
    issues = structure["issues"]

    # Use detected separator unless user explicitly specified one
    if separator == "auto":
        separator = detected_sep

    # If structural issues found, ask user via elicitation
    if issues:
        issue_desc = "\n".join(f"- {iss['description']}" for iss in issues)
        preview = "\n".join(structure["preview"][:8])

        result = await try_elicit(
            ctx,
            message=(
                f"Structural issues detected in the CSV file:\n\n"
                f"{issue_desc}\n\n"
                f"File preview (first lines):\n```\n{preview}\n```\n\n"
                f"Suggested settings: skip first {skip_rows} row(s), "
                f"separator: '{separator}'\n\n"
                f"Adjust if needed or accept to proceed."
            ),
            response_type=CsvLoadConfig,
            default=CsvLoadConfig(skip_rows=skip_rows, separator=separator),
        )

        if result.action == "accept" and result.data is not None:
            skip_rows = result.data.skip_rows
            separator = result.data.separator
        elif result.action in ("decline", "cancel"):
            return format_result({"status": "cancelled", "message": "Load cancelled by user"})

    # Parse CSV with resolved settings
    try:
        df = pd.read_csv(path, sep=separator, encoding=encoding, skiprows=skip_rows)
    except Exception as e:
        return format_result({"error": f"Failed to parse CSV: {e}"})

    # --- Stufe 2: Auto-Diagnose after loading ---
    warnings = diagnose_dataframe(df)

    metadata = {
        "source": str(path),
        "format": "csv",
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "load_settings": {
            "separator": separator,
            "skip_rows": skip_rows,
            "encoding": encoding,
        },
    }
    await store.save_dataset(session_id, name, df, metadata)

    result = {
        "status": "loaded",
        "name": name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_summary": build_column_summary(df),
    }
    if warnings:
        result["warnings"] = warnings
        result["recommendation"] = (
            "Data quality issues detected. Use 'prepare_dataset' to interactively "
            "clean the data, or proceed directly — training will apply automatic fixes."
        )

    return format_result(result)


async def load_json(
    store: Store,
    session_id: str,
    name: str,
    file_path: str,
    orient: str = "records",
    ctx: Context | None = None,
) -> str:
    """Load a JSON file into the session as a named dataset."""
    path = Path(file_path)
    if not path.exists():
        return format_result({"error": f"File not found: {file_path}"})

    try:
        df = pd.read_json(path, orient=orient)
    except Exception as e:
        return format_result({"error": f"Failed to parse JSON: {e}"})

    warnings = diagnose_dataframe(df)

    metadata = {
        "source": str(path),
        "format": "json",
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
    }
    await store.save_dataset(session_id, name, df, metadata)

    result = {
        "status": "loaded",
        "name": name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_summary": build_column_summary(df),
    }
    if warnings:
        result["warnings"] = warnings
        result["recommendation"] = (
            "Data quality issues detected. Use 'prepare_dataset' to interactively "
            "clean the data, or proceed directly — training will apply automatic fixes."
        )

    return format_result(result)


async def load_excel(
    store: Store,
    session_id: str,
    name: str,
    file_path: str,
    sheet: str | int = 0,
    ctx: Context | None = None,
) -> str:
    """Load an Excel file into the session as a named dataset."""
    path = Path(file_path)
    if not path.exists():
        return format_result({"error": f"File not found: {file_path}"})

    try:
        xl = pd.ExcelFile(path, engine="openpyxl")
        sheet_names = xl.sheet_names
        df = xl.parse(sheet_name=sheet)
    except Exception as e:
        return format_result({"error": f"Failed to parse Excel: {e}"})

    warnings = diagnose_dataframe(df)

    metadata = {
        "source": str(path),
        "format": "excel",
        "sheet": str(sheet),
        "available_sheets": sheet_names,
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
    }
    await store.save_dataset(session_id, name, df, metadata)

    result = {
        "status": "loaded",
        "name": name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_summary": build_column_summary(df),
    }
    if len(sheet_names) > 1:
        result["available_sheets"] = sheet_names
        result["note"] = (
            f"Workbook has {len(sheet_names)} sheets; loaded '{sheet}'. "
            f"Load another with sheet=<name>, or call list_excel_sheets for an overview."
        )
    if warnings:
        result["warnings"] = warnings
        result["recommendation"] = (
            "Data quality issues detected. Use 'prepare_dataset' to interactively "
            "clean the data, or proceed directly — training will apply automatic fixes."
        )

    return format_result(result)


async def list_excel_sheets(file_path: str) -> str:
    """List the sheets in an Excel workbook with their column headers."""
    path = Path(file_path)
    if not path.exists():
        return format_result({"error": f"File not found: {file_path}"})

    try:
        xl = pd.ExcelFile(path, engine="openpyxl")
    except Exception as e:
        return format_result({"error": f"Failed to open Excel file: {e}"})

    sheets = []
    for sheet_name in xl.sheet_names:
        try:
            header = xl.parse(sheet_name, nrows=0)  # header row only — cheap
            columns = header.columns.tolist()
        except Exception:
            columns = []
        sheets.append({
            "name": sheet_name,
            "n_columns": len(columns),
            "columns": columns,
        })

    return format_result({
        "file": str(path),
        "n_sheets": len(sheets),
        "sheets": sheets,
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
