"""Data exploration tools — statistics, missing values, outliers, correlations, patterns."""

import warnings

import numpy as np
import pandas as pd

from data_science_mcp.store import Store
from data_science_mcp.utils.dtypes import build_column_summary
from data_science_mcp.utils.formatting import format_result, truncate_list


async def describe(store: Store, session_id: str, dataset: str) -> str:
    """Summary statistics for a dataset: dtypes, shape, memory, per-column stats."""
    df = await store.load_dataset(session_id, dataset)
    try:
        numeric_desc = df.describe(include="number")
    except ValueError:
        numeric_desc = pd.DataFrame()
    try:
        categorical_desc = df.describe(include=["object", "category", "string"])
    except ValueError:
        categorical_desc = pd.DataFrame()

    result = {
        "dataset": dataset,
        "shape": {"rows": len(df), "columns": len(df.columns)},
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
        "dtypes": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
        "column_summary": build_column_summary(df),
    }
    if not numeric_desc.empty:
        result["numeric_statistics"] = {
            col: {stat: round(float(val), 4) for stat, val in numeric_desc[col].items()}
            for col in numeric_desc.columns
        }
    if not categorical_desc.empty:
        result["categorical_statistics"] = {
            col: {stat: str(val) for stat, val in categorical_desc[col].items()}
            for col in categorical_desc.columns
        }
    return format_result(result)


async def missing_values(store: Store, session_id: str, dataset: str) -> str:
    """Analyze missing/NaN values: counts, percentages, co-occurrence patterns."""
    df = await store.load_dataset(session_id, dataset)
    null_counts = df.isnull().sum()
    total = len(df)

    columns_with_nulls = []
    for col in df.columns:
        count = int(null_counts[col])
        if count > 0:
            columns_with_nulls.append({
                "column": col,
                "null_count": count,
                "null_pct": round(count / total * 100, 2),
            })

    # Detect co-occurrence: columns that are null together
    co_occurrence = []
    null_cols = [c["column"] for c in columns_with_nulls]
    if 1 < len(null_cols) <= 30:
        null_matrix = df[null_cols].isnull()
        for i, col_a in enumerate(null_cols):
            for col_b in null_cols[i + 1 :]:
                both_null = (null_matrix[col_a] & null_matrix[col_b]).sum()
                if both_null > 0:
                    a_null = int(null_counts[col_a])
                    overlap_pct = round(both_null / min(a_null, int(null_counts[col_b])) * 100, 1)
                    if overlap_pct > 50:
                        co_occurrence.append({
                            "columns": [col_a, col_b],
                            "both_null_count": int(both_null),
                            "overlap_pct": overlap_pct,
                        })

    # Rows with most nulls
    row_null_counts = df.isnull().sum(axis=1)
    rows_all_null = int((row_null_counts == len(df.columns)).sum())
    max_nulls_per_row = int(row_null_counts.max()) if total > 0 else 0

    return format_result({
        "dataset": dataset,
        "total_rows": total,
        "total_columns": len(df.columns),
        "complete_rows": int((row_null_counts == 0).sum()),
        "rows_with_all_null": rows_all_null,
        "max_nulls_in_single_row": max_nulls_per_row,
        "columns_with_nulls": columns_with_nulls,
        "co_occurrence_patterns": co_occurrence,
    })


async def detect_outliers(
    store: Store,
    session_id: str,
    dataset: str,
    method: str = "iqr",
    columns: list[str] | None = None,
    threshold: float = 1.5,
) -> str:
    """Detect outliers using IQR or z-score method."""
    df = await store.load_dataset(session_id, dataset)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if columns:
        numeric_cols = [c for c in columns if c in numeric_cols]

    outlier_summary = []
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) == 0:
            continue

        if method == "iqr":
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            outliers = series[(series < lower) | (series > upper)]
        elif method == "zscore":
            mean = series.mean()
            std = series.std()
            if std == 0:
                continue
            z = ((series - mean) / std).abs()
            outliers = series[z > threshold]
            lower = mean - threshold * std
            upper = mean + threshold * std
        else:
            return format_result({"error": f"Unknown method: {method}. Use 'iqr' or 'zscore'"})

        if len(outliers) > 0:
            outlier_summary.append({
                "column": col,
                "method": method,
                "threshold": threshold,
                "outlier_count": len(outliers),
                "outlier_pct": round(len(outliers) / len(series) * 100, 2),
                "bounds": {"lower": round(float(lower), 4), "upper": round(float(upper), 4)},
                "min_outlier": round(float(outliers.min()), 4),
                "max_outlier": round(float(outliers.max()), 4),
            })

    return format_result({
        "dataset": dataset,
        "method": method,
        "threshold": threshold,
        "columns_analyzed": len(numeric_cols),
        "columns_with_outliers": len(outlier_summary),
        "outliers": outlier_summary,
    })


async def correlations(
    store: Store,
    session_id: str,
    dataset: str,
    method: str = "pearson",
    min_abs_correlation: float = 0.3,
) -> str:
    """Compute correlations and highlight strong pairs."""
    df = await store.load_dataset(session_id, dataset)
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return format_result({"error": "No numeric columns found"})

    corr = numeric_df.corr(method=method)

    # Extract strong pairs (excluding self-correlations)
    strong_pairs = []
    cols = corr.columns.tolist()
    for i, col_a in enumerate(cols):
        for col_b in cols[i + 1 :]:
            val = corr.loc[col_a, col_b]
            if abs(val) >= min_abs_correlation:
                strong_pairs.append({
                    "feature_a": col_a,
                    "feature_b": col_b,
                    "correlation": round(float(val), 4),
                })

    strong_pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

    return format_result({
        "dataset": dataset,
        "method": method,
        "num_numeric_columns": len(cols),
        "min_abs_correlation_filter": min_abs_correlation,
        "strong_pairs": truncate_list(strong_pairs, max_items=50),
    })


async def value_counts(
    store: Store, session_id: str, dataset: str, column: str, top_n: int = 30
) -> str:
    """Distribution of values in a column."""
    df = await store.load_dataset(session_id, dataset)
    if column not in df.columns:
        return format_result({"error": f"Column '{column}' not found"})

    series = df[column]
    vc = series.value_counts(dropna=False).head(top_n)
    total = len(series)

    distribution = []
    for val, count in vc.items():
        distribution.append({
            "value": str(val) if pd.notna(val) else "NaN",
            "count": int(count),
            "pct": round(int(count) / total * 100, 2),
        })

    return format_result({
        "dataset": dataset,
        "column": column,
        "dtype": str(series.dtype),
        "total_values": total,
        "unique_values": int(series.nunique(dropna=False)),
        "distribution": distribution,
    })


async def detect_patterns(store: Store, session_id: str, dataset: str) -> str:
    """Auto-detect data quality patterns: constants, high-cardinality, duplicates, etc."""
    df = await store.load_dataset(session_id, dataset)
    findings = []

    for col in df.columns:
        series = df[col]
        n_unique = series.nunique()

        # Constant columns
        if n_unique <= 1:
            findings.append({
                "type": "constant_column",
                "column": col,
                "value": str(series.dropna().iloc[0]) if n_unique == 1 else "all null",
            })
            continue

        # High cardinality categoricals
        if pd.api.types.is_string_dtype(series) and n_unique > 100:
            findings.append({
                "type": "high_cardinality_categorical",
                "column": col,
                "unique_values": n_unique,
                "suggestion": "Consider encoding, grouping, or dropping",
            })

        # Potential dates stored as strings
        if pd.api.types.is_string_dtype(series) and n_unique > 10:
            sample = series.dropna().head(20)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # silence per-element format inference notices
                parsed = pd.to_datetime(sample, errors="coerce")
            if len(parsed) > 0 and parsed.notna().all():
                findings.append({
                    "type": "potential_date_column",
                    "column": col,
                    "sample": sample.head(3).tolist(),
                })

        # Potential numeric stored as string
        if pd.api.types.is_string_dtype(series):
            sample = series.dropna().head(50)
            try:
                pd.to_numeric(sample)
                findings.append({
                    "type": "potential_numeric_column",
                    "column": col,
                    "suggestion": "Column appears numeric but stored as string",
                })
            except (ValueError, TypeError):
                pass

    # Duplicate rows
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        findings.append({
            "type": "duplicate_rows",
            "count": dup_count,
            "pct": round(dup_count / len(df) * 100, 2),
        })

    # Class imbalance detection (for columns with few unique values)
    for col in df.columns:
        series = df[col]
        n_unique = series.nunique()
        if 2 <= n_unique <= 10:
            vc = series.value_counts(normalize=True)
            min_class_pct = vc.min()
            if min_class_pct < 0.05:
                findings.append({
                    "type": "class_imbalance",
                    "column": col,
                    "minority_class": str(vc.idxmin()),
                    "minority_pct": round(float(min_class_pct) * 100, 2),
                    "distribution": {str(k): round(float(v) * 100, 2) for k, v in vc.items()},
                })

    return format_result({
        "dataset": dataset,
        "total_findings": len(findings),
        "findings": findings,
    })
