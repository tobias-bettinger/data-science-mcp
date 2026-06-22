"""Smart dtype detection and coercion utilities."""

import pandas as pd


def build_column_summary(df: pd.DataFrame) -> list[dict]:
    """Build a per-column summary with dtype, nulls, and sample values."""
    summaries = []
    for col in df.columns:
        series = df[col]
        summary = {
            "name": col,
            "dtype": str(series.dtype),
            "null_count": int(series.isna().sum()),
            "null_pct": round(series.isna().mean() * 100, 2),
            "n_unique": int(series.nunique()),
        }
        non_null = series.dropna()
        if len(non_null) > 0:
            if pd.api.types.is_numeric_dtype(series):
                summary["min"] = float(non_null.min())
                summary["max"] = float(non_null.max())
                summary["mean"] = round(float(non_null.mean()), 4)
            else:
                summary["sample_values"] = non_null.head(3).tolist()
        summaries.append(summary)
    return summaries


def detect_task_type(series: pd.Series) -> str:
    """Detect whether target column is classification or regression."""
    if pd.api.types.is_string_dtype(series) or series.dtype.name == "category":
        return "classification"
    n_unique = series.nunique()
    if n_unique <= 20 and n_unique / len(series) < 0.05:
        return "classification"
    return "regression"
