"""Interactive dataset preparation with elicitations."""

import numpy as np
import pandas as pd
from fastmcp import Context

from data_science_mcp.store import Store
from data_science_mcp.utils.diagnosis import NA_MARKERS, diagnose_dataframe
from data_science_mcp.utils.dtypes import build_column_summary
from data_science_mcp.utils.elicitation import try_elicit
from data_science_mcp.utils.formatting import format_result


async def prepare_dataset(
    store: Store,
    session_id: str,
    dataset: str,
    ctx: Context,
) -> str:
    """Interactively clean and prepare a dataset using elicitations."""
    df = await store.load_dataset(session_id, dataset)
    warnings = diagnose_dataframe(df)

    if not warnings:
        return format_result({
            "status": "clean",
            "dataset": dataset,
            "message": "No issues detected — dataset is ready for analysis and training.",
        })

    changes_made = []

    # --- 1. Handle NA markers in string columns ---
    marker_warnings = [w for w in warnings if w["type"] == "na_markers"]
    if marker_warnings:
        affected = [w["column"] for w in marker_warnings]

        detail = "\n".join(
            f"  - {w['column']}: {w['count']} values ({w['pct']}%) — markers: {w['markers']}"
            for w in marker_warnings
        )

        result = await try_elicit(
            ctx,
            message=(
                f"The following columns contain values that look like missing data markers "
                f"(e.g. '.', '-', '...'):\n\n{detail}\n\n"
                f"Replace these markers with NaN (missing values)?"
            ),
            response_type=bool,
            default=True,
        )

        if result.action == "accept" and result.data:
            for col in affected:
                mask = df[col].isin(NA_MARKERS)
                count = int(mask.sum())
                df.loc[mask, col] = np.nan
                changes_made.append(f"Replaced {count} NA markers with NaN in '{col}'")

    # --- 2. Convert string columns that are actually numeric ---
    # Re-diagnose after marker replacement to get accurate numeric detection
    if changes_made:
        warnings = diagnose_dataframe(df)
    numeric_warnings = [w for w in warnings if w["type"] == "numeric_as_string"]
    if numeric_warnings:
        detail = "\n".join(
            f"  - {w['column']}: {w['convertible_pct']}% of values are numeric"
            for w in numeric_warnings
        )

        result = await try_elicit(
            ctx,
            message=(
                f"The following columns are stored as text but appear to contain numeric data:\n\n"
                f"{detail}\n\n"
                f"Convert these columns to numeric type? "
                f"(Non-numeric values will become NaN)"
            ),
            response_type=bool,
            default=True,
        )

        if result.action == "accept" and result.data:
            for w in numeric_warnings:
                col = w["column"]
                before_nulls = int(df[col].isna().sum())
                df[col] = pd.to_numeric(df[col].str.strip(), errors="coerce")
                after_nulls = int(df[col].isna().sum())
                new_nulls = after_nulls - before_nulls
                changes_made.append(
                    f"Converted '{col}' to numeric"
                    + (f" ({new_nulls} non-numeric values became NaN)" if new_nulls > 0 else "")
                )

    # --- 3. Handle completely empty columns ---
    empty_warnings = [w for w in warnings if w["type"] == "all_empty_columns"]
    if empty_warnings:
        empty_cols = empty_warnings[0]["columns"]

        result = await try_elicit(
            ctx,
            message=(
                f"The following columns are completely empty (all values are NaN):\n\n"
                f"  {', '.join(empty_cols)}\n\n"
                f"Drop these columns?"
            ),
            response_type=bool,
            default=True,
        )

        if result.action == "accept" and result.data:
            df = df.drop(columns=empty_cols)
            changes_made.append(f"Dropped {len(empty_cols)} empty column(s): {empty_cols}")

    # --- 4. Handle unnamed columns ---
    unnamed_warnings = [w for w in warnings if w["type"] == "unnamed_columns"]
    if unnamed_warnings:
        unnamed_cols = unnamed_warnings[0]["columns"]
        samples = {}
        for col in unnamed_cols:
            non_null = df[col].dropna().head(3).tolist()
            samples[col] = non_null if non_null else ["(all empty)"]

        sample_desc = "\n".join(f"  - {col}: {samples[col]}" for col in unnamed_cols)

        result = await try_elicit(
            ctx,
            message=(
                f"The following columns have auto-generated names (likely a parsing artifact):\n\n"
                f"{sample_desc}\n\n"
                f"Drop these columns?"
            ),
            response_type=bool,
            default=True,
        )

        if result.action == "accept" and result.data:
            df = df.drop(columns=unnamed_cols)
            changes_made.append(f"Dropped {len(unnamed_cols)} unnamed column(s)")

    # --- 5. Handle rows with excessive nulls ---
    null_per_row = df.isna().sum(axis=1)
    total_cols = len(df.columns)
    if total_cols > 0:
        high_null_threshold = max(0.5, 1.0 - 1.0 / total_cols)
        high_null_rows = int((null_per_row / total_cols >= high_null_threshold).sum())

        if high_null_rows > 0:
            pct = round(high_null_rows / len(df) * 100, 1)

            result = await try_elicit(
                ctx,
                message=(
                    f"{high_null_rows} row(s) ({pct}%) have more than "
                    f"{high_null_threshold:.0%} of their values missing.\n\n"
                    f"Drop these rows?"
                ),
                response_type=bool,
                default=True,
            )

            if result.action == "accept" and result.data:
                before = len(df)
                df = df[null_per_row / total_cols < high_null_threshold].reset_index(drop=True)
                changes_made.append(f"Dropped {before - len(df)} row(s) with excessive nulls")

    # --- Save cleaned dataset ---
    if changes_made:
        metadata = await store.get_dataset_metadata(session_id, dataset)
        metadata["rows"] = len(df)
        metadata["columns"] = len(df.columns)
        metadata["column_names"] = df.columns.tolist()
        metadata["prepared"] = True
        metadata["preparation_changes"] = changes_made
        await store.save_dataset(session_id, dataset, df, metadata)

    # Re-diagnose after changes
    remaining_warnings = diagnose_dataframe(df)

    return format_result({
        "status": "prepared" if changes_made else "unchanged",
        "dataset": dataset,
        "changes": changes_made if changes_made else ["No changes made"],
        "rows": len(df),
        "columns": len(df.columns),
        "column_summary": build_column_summary(df),
        "remaining_warnings": remaining_warnings if remaining_warnings else [],
    })
