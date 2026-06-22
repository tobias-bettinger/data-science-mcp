"""Flexible visualization tool — LLM picks the chart type and columns."""

import numpy as np
import pandas as pd
from fastmcp.apps import FastMCPApp
from prefab_ui import PrefabApp
from prefab_ui.components import (
    Card,
    CardContent,
    CardHeader,
    CardTitle,
    Column,
    DataTable,
    DataTableColumn,
    Heading,
    Histogram,
    Metric,
    Muted,
    Row,
    Text,
)
from prefab_ui.components.charts import (
    AreaChart,
    BarChart,
    ChartSeries,
    LineChart,
    PieChart,
    ScatterChart,
)
from prefab_ui.components.div import Div

from data_science_mcp.apps.theme import (
    APP_THEME,
    CHART_FALLBACK_CSS,
    SHS_PALETTE,
    chart_color_vars,
    scatter_fill,
    series_palette,
)

visualize_app = FastMCPApp("visualize")


def _get_deps():
    from data_science_mcp.server import _get_deps as server_get_deps
    return server_get_deps


@visualize_app.ui
async def visualize(
    dataset: str,
    chart_type: str,
    columns: str,
    title: str = "",
    group_by: str = "",
    aggregation: str = "mean",
    top_n: int = 20,
    file_path: str = "",
) -> PrefabApp:
    """Render a chart for a dataset. The LLM should choose the chart type and columns
    based on what the user wants to see.

    Args:
        dataset: Name of the dataset (will auto-load from file_path if not yet loaded).
        chart_type: One of: bar, histogram, pie, scatter, line, area, table, metric.
        columns: Comma-separated column names to visualize. Meaning depends on chart_type:
                 - bar: "x_column,y_column" (y is measured, x is category)
                 - histogram: "column" (single numeric column)
                 - pie: "category_column" (counts per category) or "label_column,value_column"
                 - scatter: "x_column,y_column"
                 - line/area: "x_column,y1_column,y2_column,..." (multiple series supported)
                 - table: "col1,col2,col3" (columns to show, empty = all)
                 - metric: "column" (shows count, mean, min, max)
        title: Chart title (auto-generated if empty).
        group_by: Optional — group data by this column before plotting (for bar/line/area).
        aggregation: Aggregation for group_by: mean, sum, count, median, min, max.
        top_n: Limit categories/rows shown (default 20).
        file_path: Optional — auto-load file if dataset not yet loaded.
    """
    store, session_id = await _get_deps()()

    # Auto-load if needed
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
        await preparation.prepare_dataset(store, session_id, dataset, ctx=None)

    df = await store.load_dataset(session_id, dataset)
    cols = [c.strip() for c in columns.split(",") if c.strip()]

    builders = {
        "bar": _build_bar,
        "histogram": _build_histogram,
        "pie": _build_pie,
        "scatter": _build_scatter,
        "line": _build_line,
        "area": _build_area,
        "table": _build_table,
        "metric": _build_metric,
    }

    builder = builders.get(chart_type)
    if not builder:
        with Column(gap=4, cssClass="p-6") as view:
            Text(f"Unknown chart type '{chart_type}'. "
                 f"Supported: {', '.join(builders.keys())}")
        return PrefabApp(view=view, theme=APP_THEME, stylesheets=[CHART_FALLBACK_CSS])

    auto_title = title or _auto_title(chart_type, cols, group_by)

    with Column(gap=4, cssClass="p-6") as view:
        Heading(auto_title)
        builder(df, cols, group_by=group_by, aggregation=aggregation, top_n=top_n)

    return PrefabApp(view=view, theme=APP_THEME, stylesheets=[CHART_FALLBACK_CSS])


# ── Chart Builders ─────────────────────────────────────────────────


def _build_bar(df: pd.DataFrame, cols: list[str], *, group_by: str, aggregation: str, top_n: int):
    if len(cols) < 1:
        Text("Bar chart needs at least 1 column: x_column[,y_column]")
        return

    x_col = cols[0]
    y_cols = cols[1:] if len(cols) > 1 else None

    if y_cols and group_by:
        # Grouped aggregation
        agg_df = df.groupby(x_col)[y_cols].agg(aggregation).reset_index()
        data = agg_df.head(top_n).to_dict("records")
        series = series_palette(y_cols)
    elif y_cols:
        data = df[[x_col] + y_cols].dropna().head(top_n).to_dict("records")
        series = series_palette(y_cols)
    else:
        # Count per category
        vc = df[x_col].value_counts().head(top_n)
        data = [{"category": str(v), "count": int(c)} for v, c in vc.items()]
        x_col = "category"
        series = series_palette(["count"], labels=["Count"])

    _ensure_str_keys(data, x_col)
    keys = [s.data_key for s in series]
    with Div(style=chart_color_vars(keys)):
        BarChart(data=data, series=series, xAxis=x_col, height=350, horizontal=len(data) > 8)


def _build_histogram(df: pd.DataFrame, cols: list[str], *, group_by: str, aggregation: str, top_n: int):
    if not cols:
        Text("Histogram needs 1 numeric column.")
        return

    col = cols[0]
    if col not in df.columns:
        Text(f"Column '{col}' not found.")
        return

    values = df[col].dropna().tolist()
    if not values:
        Text(f"Column '{col}' has no non-null values.")
        return

    Histogram(values=values, bins=min(30, max(10, len(values) // 5)), height=350)

    with Row(gap=4, cssClass="mt-4"):
        s = pd.Series(values)
        Metric(label="Count", value=str(len(values)))
        Metric(label="Mean", value=f"{s.mean():,.2f}")
        Metric(label="Median", value=f"{s.median():,.2f}")
        Metric(label="Std", value=f"{s.std():,.2f}")


def _build_pie(df: pd.DataFrame, cols: list[str], *, group_by: str, aggregation: str, top_n: int):
    if not cols:
        Text("Pie chart needs 1 column (categories) or 2 columns (label, value).")
        return

    if len(cols) >= 2:
        label_col, value_col = cols[0], cols[1]
        pie_df = df[[label_col, value_col]].dropna().head(top_n)
        data = [{label_col: str(r[label_col]), value_col: float(r[value_col])}
                for _, r in pie_df.iterrows()]
        names = [r[label_col] for r in data]
        with Div(style=chart_color_vars(names)):
            PieChart(data=data, dataKey=value_col, nameKey=label_col, height=350, showLabel=True)
    else:
        col = cols[0]
        vc = df[col].value_counts().head(top_n)
        data = [{"category": str(v), "count": int(c)} for v, c in vc.items()]
        names = [r["category"] for r in data]
        with Div(style=chart_color_vars(names)):
            PieChart(data=data, dataKey="count", nameKey="category", height=350, showLabel=True)


def _build_scatter(df: pd.DataFrame, cols: list[str], *, group_by: str, aggregation: str, top_n: int):
    if len(cols) < 2:
        Text("Scatter chart needs 2 columns: x_column, y_column.")
        return

    x_col, y_col = cols[0], cols[1]
    plot_df = df[[x_col, y_col]].dropna()
    if len(plot_df) > 500:
        plot_df = plot_df.sample(500, random_state=42)

    data = scatter_fill(plot_df.to_dict("records"))
    with Div(style=chart_color_vars([y_col])):
        ScatterChart(
            data=data,
            series=series_palette([y_col]),
            xAxis=x_col,
            yAxis=y_col,
            height=350,
        )


def _build_line(df: pd.DataFrame, cols: list[str], *, group_by: str, aggregation: str, top_n: int):
    _build_line_or_area(df, cols, chart_cls=LineChart, group_by=group_by,
                        aggregation=aggregation, top_n=top_n)


def _build_area(df: pd.DataFrame, cols: list[str], *, group_by: str, aggregation: str, top_n: int):
    _build_line_or_area(df, cols, chart_cls=AreaChart, group_by=group_by,
                        aggregation=aggregation, top_n=top_n)


def _build_line_or_area(df, cols, *, chart_cls, group_by, aggregation, top_n):
    if len(cols) < 2:
        Text("Line/area chart needs at least 2 columns: x_column, y_column[, y2, ...]")
        return

    x_col = cols[0]
    y_cols = cols[1:]
    plot_df = df[[x_col] + y_cols].dropna().head(top_n * 10)
    data = plot_df.to_dict("records")
    _ensure_str_keys(data, x_col)
    series = series_palette(y_cols)
    with Div(style=chart_color_vars(y_cols)):
        chart_cls(data=data, series=series, xAxis=x_col, height=350)


def _build_table(df: pd.DataFrame, cols: list[str], *, group_by: str, aggregation: str, top_n: int):
    show_cols = cols if cols else df.columns.tolist()
    show_cols = [c for c in show_cols if c in df.columns]

    if group_by and group_by in df.columns:
        numeric = df[show_cols].select_dtypes(include="number").columns.tolist()
        if numeric:
            table_df = df.groupby(group_by)[numeric].agg(aggregation).reset_index()
            show_cols = [group_by] + numeric
        else:
            table_df = df[show_cols]
    else:
        table_df = df[show_cols]

    rows = []
    for _, row in table_df.head(top_n * 5).iterrows():
        rows.append({c: _fmt(row[c]) for c in show_cols})

    columns = [DataTableColumn(key=c, header=c, sortable=True) for c in show_cols]
    DataTable(columns=columns, rows=rows, search=True, paginated=len(rows) > 20, pageSize=20)


def _build_metric(df: pd.DataFrame, cols: list[str], *, group_by: str, aggregation: str, top_n: int):
    if not cols:
        cols = df.select_dtypes(include="number").columns.tolist()

    with Row(gap=4, cssClass="flex-wrap"):
        for col in cols:
            if col not in df.columns:
                continue
            s = df[col].dropna()
            if pd.api.types.is_numeric_dtype(s):
                Metric(label=col, value=f"{s.mean():,.2f}",
                       description=f"min {s.min():,.0f} — max {s.max():,.0f}")
            else:
                Metric(label=col, value=str(s.nunique()),
                       description=f"{len(s)} non-null, {s.nunique()} unique")


# ── Helpers ────────────────────────────────────────────────────────


def _auto_title(chart_type: str, cols: list[str], group_by: str) -> str:
    col_str = ", ".join(cols[:3])
    suffix = f" (by {group_by})" if group_by else ""
    return f"{chart_type.title()} — {col_str}{suffix}" if cols else chart_type.title()


def _ensure_str_keys(data: list[dict], key: str):
    """Ensure x-axis values are strings for chart labels."""
    for row in data:
        if key in row:
            row[key] = str(row[key])


def _fmt(val) -> str:
    if pd.isna(val):
        return ""
    if isinstance(val, float):
        return f"{val:,.2f}"
    return str(val)
