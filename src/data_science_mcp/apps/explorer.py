"""Dataset Explorer — interactive UI for exploring loaded datasets."""

import numpy as np
import pandas as pd
from fastmcp.apps import FastMCPApp
from prefab_ui import PrefabApp
from prefab_ui.actions import SetState
from prefab_ui.actions.mcp import CallTool
from prefab_ui.components import (
    Badge,
    Card,
    CardContent,
    CardHeader,
    CardTitle,
    Column,
    DataTable,
    DataTableColumn,
    Grid,
    Heading,
    Metric,
    Row,
    Separator,
    Tab,
    Tabs,
    Text,
)
from prefab_ui.components import Histogram
from prefab_ui.components.charts import BarChart, ChartSeries, PieChart
from prefab_ui.components.div import Div
from prefab_ui.rx import RESULT

from data_science_mcp.apps.theme import (
    APP_THEME,
    CHART_FALLBACK_CSS,
    chart_color_vars,
    series_palette,
)
from data_science_mcp.store import Store

explorer_app = FastMCPApp("explorer")


def _get_deps():
    """Import lazily to avoid circular imports."""
    from data_science_mcp.server import _get_deps as server_get_deps
    return server_get_deps


# ── UI Entry Point ─────────────────────────────────────────────────


@explorer_app.ui
async def explore_dataset(dataset: str, file_path: str = "") -> PrefabApp:
    """Open an interactive visual dashboard for a dataset. Shows key metrics,
    column statistics, distribution charts, missing value analysis, and correlations.
    This is the PREFERRED tool for dataset exploration — use it instead of
    describe_dataset, missing_values, or detect_patterns.

    Args:
        dataset: Name to assign to the dataset (e.g. 'sales', 'energie').
        file_path: Optional — path to a CSV/JSON/Excel file. If provided and the
                   dataset isn't loaded yet, the file is loaded and prepared automatically.
    """
    store, session_id = await _get_deps()()

    # Auto-load from file if dataset doesn't exist yet
    existing = await store.list_datasets(session_id)
    if dataset not in [d["name"] for d in existing] and file_path:
        from data_science_mcp.tools import loading, preparation

        ext = file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
        if ext in ("xls", "xlsx"):
            await loading.load_excel(store, session_id, dataset, file_path)
        elif ext == "json":
            await loading.load_json(store, session_id, dataset, file_path)
        else:
            await loading.load_csv(store, session_id, dataset, file_path)

        # Auto-prepare (uses defaults since no ctx available)
        await preparation.prepare_dataset(store, session_id, dataset, ctx=None)

    df = await store.load_dataset(session_id, dataset)

    with Column(gap=6, cssClass="p-6") as view:
        Heading(f"Dataset Explorer: {dataset}")

        # ── Key Metrics Row ──
        _build_metrics_row(df)

        Separator()

        # ── Tabbed Content ──
        with Tabs(variant="default"):
            with Tab(title="Columns", value="columns"):
                _build_column_table(df)

            with Tab(title="Distributions", value="distributions"):
                _build_distributions(df)

            with Tab(title="Missing Values", value="missing"):
                _build_missing_values(df)

            with Tab(title="Correlations", value="correlations"):
                _build_correlations(df)

            with Tab(title="Dtypes", value="dtypes"):
                _build_dtype_breakdown(df)

    return PrefabApp(view=view, theme=APP_THEME, stylesheets=[CHART_FALLBACK_CSS])


# ── Backend Tools ──────────────────────────────────────────────────


@explorer_app.tool
async def column_detail(dataset: str, column: str) -> dict:
    """Get detailed statistics for a single column."""
    store, session_id = await _get_deps()()
    df = await store.load_dataset(session_id, dataset)

    if column not in df.columns:
        return {"error": f"Column '{column}' not found"}

    series = df[column]
    result = {
        "column": column,
        "dtype": str(series.dtype),
        "null_count": int(series.isna().sum()),
        "null_pct": round(series.isna().mean() * 100, 2),
        "n_unique": int(series.nunique()),
        "total": len(series),
    }

    if pd.api.types.is_numeric_dtype(series):
        desc = series.describe()
        result["stats"] = {k: round(float(v), 4) for k, v in desc.items()}
    else:
        vc = series.value_counts(dropna=False).head(10)
        result["top_values"] = [
            {"value": str(v) if pd.notna(v) else "NaN", "count": int(c)}
            for v, c in vc.items()
        ]

    return result


# ── UI Builder Helpers ─────────────────────────────────────────────


def _build_metrics_row(df: pd.DataFrame):
    """Top-level summary metrics."""
    n_rows, n_cols = df.shape
    mem_mb = round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
    n_numeric = len(df.select_dtypes(include="number").columns)
    n_string = len(df.select_dtypes(include=["object", "string"]).columns)
    total_nulls = int(df.isna().sum().sum())
    null_pct = round(total_nulls / (n_rows * n_cols) * 100, 1) if n_rows * n_cols > 0 else 0

    with Row(gap=4, cssClass="flex-wrap"):
        Metric(label="Rows", value=f"{n_rows:,}")
        Metric(label="Columns", value=str(n_cols))
        Metric(label="Memory", value=f"{mem_mb} MB")
        Metric(label="Numeric", value=str(n_numeric))
        Metric(label="Text/Cat.", value=str(n_string))
        Metric(
            label="Missing",
            value=f"{null_pct}%",
            description=f"{total_nulls:,} total null values",
            trend="down" if null_pct > 10 else None,
            trendSentiment="negative" if null_pct > 10 else None,
        )


def _build_column_table(df: pd.DataFrame):
    """Sortable table of all columns with key stats."""
    rows = []
    for col in df.columns:
        series = df[col]
        row = {
            "name": col,
            "dtype": str(series.dtype),
            "nulls": int(series.isna().sum()),
            "null_pct": round(series.isna().mean() * 100, 1),
            "unique": int(series.nunique()),
        }
        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                row["min"] = round(float(non_null.min()), 2)
                row["max"] = round(float(non_null.max()), 2)
                row["mean"] = round(float(non_null.mean()), 2)
            else:
                row["min"] = row["max"] = row["mean"] = "-"
        else:
            row["min"] = row["max"] = row["mean"] = "-"

        rows.append(row)

    DataTable(
        columns=[
            DataTableColumn(key="name", header="Column", sortable=True),
            DataTableColumn(key="dtype", header="Type", sortable=True),
            DataTableColumn(key="nulls", header="Nulls", sortable=True),
            DataTableColumn(key="null_pct", header="Null %", sortable=True, format="0.0"),
            DataTableColumn(key="unique", header="Unique", sortable=True),
            DataTableColumn(key="min", header="Min", sortable=True),
            DataTableColumn(key="max", header="Max", sortable=True),
            DataTableColumn(key="mean", header="Mean", sortable=True),
        ],
        rows=rows,
        search=True,
        paginated=len(rows) > 15,
        pageSize=15,
    )


def _build_distributions(df: pd.DataFrame):
    """Histograms for numeric columns, bar charts for categoricals."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    if not numeric_cols and not cat_cols:
        Text("No columns to visualize.")
        return

    if numeric_cols:
        Heading("Numeric Distributions", level=3)
        with Grid(columns=2, gap=4):
            for col in numeric_cols[:12]:
                values = df[col].dropna().tolist()
                if not values:
                    continue
                with Card():
                    with CardHeader():
                        CardTitle(col)
                    with CardContent():
                        Histogram(values=values, bins=20, height=200)

    if cat_cols:
        Heading("Categorical Distributions", level=3)
        with Grid(columns=2, gap=4):
            for col in cat_cols[:8]:
                vc = df[col].value_counts(dropna=False).head(10)
                data = [
                    {"value": str(v) if pd.notna(v) else "NaN", "count": int(c)}
                    for v, c in vc.items()
                ]
                if not data:
                    continue
                with Card():
                    with CardHeader():
                        CardTitle(col)
                    with CardContent():
                        with Div(style=chart_color_vars(["count"])):
                            BarChart(
                                data=data,
                                series=series_palette(["count"], labels=["Count"]),
                                xAxis="value",
                                height=200,
                                horizontal=True,
                            )


def _build_missing_values(df: pd.DataFrame):
    """Bar chart showing missing values per column."""
    null_counts = df.isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].sort_values(ascending=False)

    if len(cols_with_nulls) == 0:
        with Card():
            with CardContent():
                Text("No missing values found — dataset is complete.")
        return

    data = [
        {
            "column": col,
            "null_count": int(count),
            "null_pct": round(count / len(df) * 100, 1),
        }
        for col, count in cols_with_nulls.items()
    ]

    with Row(gap=4, cssClass="flex-wrap mb-4"):
        Metric(
            label="Columns with nulls",
            value=str(len(cols_with_nulls)),
            description=f"of {len(df.columns)} total",
        )
        Metric(
            label="Total missing",
            value=f"{int(null_counts.sum()):,}",
            description=f"{round(null_counts.sum() / (len(df) * len(df.columns)) * 100, 1)}% of all cells",
        )
        complete_rows = int((df.isna().sum(axis=1) == 0).sum())
        Metric(
            label="Complete rows",
            value=f"{complete_rows:,}",
            description=f"{round(complete_rows / len(df) * 100, 1)}% of rows",
        )

    with Div(style=chart_color_vars(["null_pct"])):
        BarChart(
            data=data,
            series=series_palette(["null_pct"], labels=["Missing %"]),
            xAxis="column",
            height=300,
            horizontal=True,
            showGrid=True,
        )

    Separator()

    Heading("Missing Values Detail", level=3)
    DataTable(
        columns=[
            DataTableColumn(key="column", header="Column", sortable=True),
            DataTableColumn(key="null_count", header="Count", sortable=True),
            DataTableColumn(key="null_pct", header="Percentage", sortable=True, format="0.0%"),
        ],
        rows=data,
        search=True,
    )


def _build_correlations(df: pd.DataFrame):
    """Top correlation pairs as a sorted table + bar chart."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        Text("Need at least 2 numeric columns for correlation analysis.")
        return

    corr = numeric_df.corr(method="pearson")
    pairs = []
    cols = corr.columns.tolist()
    for i, col_a in enumerate(cols):
        for col_b in cols[i + 1:]:
            val = corr.loc[col_a, col_b]
            if pd.notna(val):
                pairs.append({
                    "feature_a": col_a,
                    "feature_b": col_b,
                    "correlation": round(float(val), 4),
                    "abs_corr": round(abs(float(val)), 4),
                })

    pairs.sort(key=lambda x: x["abs_corr"], reverse=True)
    top_pairs = pairs[:20]

    if not top_pairs:
        Text("No valid correlations found.")
        return

    # Bar chart of top pairs
    chart_data = [
        {
            "pair": f"{p['feature_a']} ↔ {p['feature_b']}",
            "correlation": p["correlation"],
        }
        for p in top_pairs[:10]
    ]

    with Div(style=chart_color_vars(["correlation"])):
        BarChart(
            data=chart_data,
            series=series_palette(["correlation"], labels=["Pearson r"]),
            xAxis="pair",
            height=300,
            horizontal=True,
        )

    Separator()

    DataTable(
        columns=[
            DataTableColumn(key="feature_a", header="Feature A", sortable=True),
            DataTableColumn(key="feature_b", header="Feature B", sortable=True),
            DataTableColumn(key="correlation", header="Correlation", sortable=True),
            DataTableColumn(key="abs_corr", header="|r|", sortable=True),
        ],
        rows=top_pairs,
        search=True,
    )


def _build_dtype_breakdown(df: pd.DataFrame):
    """Pie chart of data type distribution."""
    dtype_counts = df.dtypes.astype(str).value_counts()
    pie_data = [
        {"dtype": str(dtype), "count": int(count)}
        for dtype, count in dtype_counts.items()
    ]

    with Row(gap=6):
        with Column(cssClass="flex-1"):
            with Div(style=chart_color_vars([r["dtype"] for r in pie_data])):
                PieChart(
                    data=pie_data,
                    dataKey="count",
                    nameKey="dtype",
                    height=300,
                    showLabel=True,
                )
        with Column(cssClass="flex-1"):
            DataTable(
                columns=[
                    DataTableColumn(key="dtype", header="Data Type", sortable=True),
                    DataTableColumn(key="count", header="Columns", sortable=True),
                ],
                rows=pie_data,
            )
