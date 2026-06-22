"""Dataset diagnosis utilities — detect structural and quality issues."""

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

# Common markers that represent missing/suppressed values in statistical datasets
NA_MARKERS = {".", "-", "...", "x", "X", "/", "\u2013", "*", "n/a", "N/A", "na", "NA", "n.a."}


def detect_csv_structure(file_path: str, encoding: str = "utf-8") -> dict:
    """Analyze raw CSV file to detect header position, separator, and irregularities.

    Returns a dict with:
        - separator: detected separator character
        - skip_rows: number of metadata rows before the actual header
        - header_row: the detected header line content
        - total_lines: total number of lines in the file
        - preview: first 10 lines as raw strings
        - issues: list of detected problems
    """
    path = Path(file_path)
    raw_lines = path.read_text(encoding=encoding, errors="replace").splitlines()
    total_lines = len(raw_lines)

    if total_lines == 0:
        return {"error": "File is empty", "total_lines": 0}

    # Detect separator
    separator = _detect_separator(raw_lines)

    # Parse each line with the detected separator and count fields
    field_counts = []
    for line in raw_lines:
        fields = list(csv.reader(io.StringIO(line), delimiter=separator))
        count = len(fields[0]) if fields else 0
        field_counts.append(count)

    # Find the dominant field count (the "real" data width)
    if not field_counts:
        return {"error": "Could not parse file", "total_lines": total_lines}

    dominant_count = max(set(field_counts), key=field_counts.count)

    # Header is the first row that matches the dominant field count
    # AND has a reasonable number of non-empty fields (not just padding like "Title;;;;;")
    skip_rows = 0
    header_row = ""
    issues = []

    # Parse fields for non-empty counting
    min_fill_ratio = 0.3  # At least 30% of fields should be non-empty
    for i, (line, count) in enumerate(zip(raw_lines, field_counts)):
        if count == dominant_count:
            fields = list(csv.reader(io.StringIO(line), delimiter=separator))
            non_empty = sum(1 for f in fields[0] if f.strip()) if fields else 0
            fill_ratio = non_empty / count if count > 0 else 0
            if fill_ratio >= min_fill_ratio:
                skip_rows = i
                header_row = line
                break
    else:
        # Fallback: use first row with dominant count even if sparse
        for i, (line, count) in enumerate(zip(raw_lines, field_counts)):
            if count == dominant_count:
                skip_rows = i
                header_row = line
                break

    # Check for metadata rows before header
    if skip_rows > 0:
        issues.append({
            "type": "metadata_rows",
            "description": f"First {skip_rows} row(s) appear to be metadata (inconsistent column count)",
            "skip_rows": skip_rows,
            "preview": raw_lines[:skip_rows],
        })

    # Check for inconsistent row widths after header
    data_counts = field_counts[skip_rows:]
    inconsistent = [(i + skip_rows, c) for i, c in enumerate(data_counts) if c != dominant_count]
    if inconsistent:
        issues.append({
            "type": "inconsistent_columns",
            "description": f"{len(inconsistent)} row(s) have a different column count than expected ({dominant_count})",
            "expected_columns": dominant_count,
            "sample_rows": inconsistent[:5],
        })

    return {
        "separator": separator,
        "skip_rows": skip_rows,
        "header_row": header_row,
        "dominant_column_count": dominant_count,
        "total_lines": total_lines,
        "preview": raw_lines[:min(10, total_lines)],
        "issues": issues,
    }


def _detect_separator(lines: list[str]) -> str:
    """Guess the CSV separator from the first non-empty lines."""
    candidates = [";", ",", "\t", "|"]
    scores = {sep: 0 for sep in candidates}
    sample = [l for l in lines[:20] if l.strip()]

    for sep in candidates:
        counts = [l.count(sep) for l in sample]
        if counts and max(counts) > 0:
            # Prefer separators that give consistent counts
            most_common = max(set(counts), key=counts.count)
            consistency = counts.count(most_common) / len(counts)
            scores[sep] = most_common * consistency

    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else ","


def diagnose_dataframe(df: pd.DataFrame) -> list[dict]:
    """Analyze a loaded DataFrame for quality issues.

    Returns a list of warnings/issues found.
    """
    warnings = []

    for col in df.columns:
        series = df[col]

        # String columns that look numeric
        if pd.api.types.is_string_dtype(series):
            non_null = series.dropna()
            if len(non_null) == 0:
                warnings.append({
                    "type": "empty_column",
                    "column": col,
                    "description": f"Column '{col}' is entirely empty",
                })
                continue

            # Check for NA markers
            marker_mask = non_null.isin(NA_MARKERS)
            marker_count = int(marker_mask.sum())
            if marker_count > 0:
                found_markers = non_null[marker_mask].unique().tolist()
                warnings.append({
                    "type": "na_markers",
                    "column": col,
                    "markers": found_markers,
                    "count": marker_count,
                    "pct": round(marker_count / len(non_null) * 100, 1),
                    "description": (
                        f"Column '{col}' contains {marker_count} values that look like "
                        f"missing data markers: {found_markers}"
                    ),
                })

            # Check if column is actually numeric
            cleaned = non_null[~marker_mask]
            if len(cleaned) > 0:
                numeric = pd.to_numeric(cleaned.str.strip(), errors="coerce")
                convert_rate = numeric.notna().sum() / len(cleaned)
                if convert_rate >= 0.5:
                    warnings.append({
                        "type": "numeric_as_string",
                        "column": col,
                        "convertible_pct": round(float(convert_rate) * 100, 1),
                        "description": (
                            f"Column '{col}' is stored as text but {convert_rate:.0%} of "
                            f"values are numeric — likely needs conversion"
                        ),
                    })

        # Numeric columns: check for suspicious values
        elif pd.api.types.is_numeric_dtype(series):
            null_count = int(series.isna().sum())
            if null_count > 0:
                warnings.append({
                    "type": "numeric_nulls",
                    "column": col,
                    "null_count": null_count,
                    "null_pct": round(null_count / len(series) * 100, 1),
                    "description": f"Column '{col}' has {null_count} null values ({null_count/len(series):.1%})",
                })

    # Completely empty columns
    empty_cols = [col for col in df.columns if df[col].isna().all()]
    if empty_cols:
        warnings.append({
            "type": "all_empty_columns",
            "columns": empty_cols,
            "description": f"{len(empty_cols)} column(s) are completely empty: {empty_cols}",
        })

    # Unnamed/auto-generated column names
    unnamed = [col for col in df.columns if str(col).startswith("Unnamed:")]
    if unnamed:
        warnings.append({
            "type": "unnamed_columns",
            "columns": unnamed,
            "count": len(unnamed),
            "description": f"{len(unnamed)} column(s) have auto-generated names (likely parsing issue)",
        })

    return warnings
