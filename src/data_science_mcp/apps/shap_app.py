"""SHAP Dashboard — interactive UI for SHAP-based model explanation."""

import numpy as np
import pandas as pd
from fastmcp.apps import FastMCPApp
from prefab_ui import PrefabApp
from prefab_ui.components import (
    Accordion,
    AccordionItem,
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
    Muted,
    Row,
    Separator,
    Tab,
    Tabs,
    Text,
)
from prefab_ui.components.charts import BarChart, ChartSeries, ScatterChart
from prefab_ui.components.div import Div

from data_science_mcp.apps.theme import (
    APP_THEME,
    CHART_FALLBACK_CSS,
    chart_color_vars,
    scatter_fill,
    series_palette,
)
from data_science_mcp.tools.shap_analysis import (
    _ensure_shap,
    _get_feature_names,
    _get_test_X,
)
from data_science_mcp.utils.serialization import deserialize_object

shap_app = FastMCPApp("shap")


def _get_deps():
    from data_science_mcp.server import _get_deps as server_get_deps
    return server_get_deps


# ── UI Entry Point ─────────────────────────────────────────────────


@shap_app.ui
async def shap_dashboard(model_name: str) -> PrefabApp:
    """Interactive SHAP dashboard showing feature importance, per-feature effects,
    instance explanations, and interaction analysis. Use this after training a model
    to visually understand what drives predictions.

    Args:
        model_name: Name of the trained model (e.g. 'energie__Stromverbrauch').
    """
    store, session_id = await _get_deps()()

    shap_values, explainer = await _ensure_shap(store, session_id, model_name)
    feature_names = await _get_feature_names(store, session_id, model_name)
    X_test = await _get_test_X(store, session_id, model_name)
    meta = await store.get_model_metadata(session_id, model_name)
    model = await store.load_model(session_id, model_name)

    # Normalize SHAP values for multi-class
    if isinstance(shap_values, list):
        sv = shap_values[0]
        base_value = (
            float(explainer.expected_value[0])
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else float(explainer.expected_value)
        )
    else:
        sv = shap_values
        base_value = (
            float(explainer.expected_value[0])
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else float(explainer.expected_value)
        )

    predictions = model.predict(X_test)

    with Column(gap=6, cssClass="p-6") as view:
        Heading(f"SHAP Analysis: {model_name}")

        # ── Model Info Row ──
        _build_model_info(meta, sv, predictions, base_value)

        Separator()

        with Tabs(variant="default"):
            with Tab(title="Feature Importance", value="importance"):
                _build_importance_tab(sv, feature_names)

            with Tab(title="Feature Effects", value="effects"):
                _build_effects_tab(sv, X_test, feature_names)

            with Tab(title="Instance Explanations", value="instances"):
                _build_instances_tab(sv, X_test, feature_names, predictions, base_value)

            with Tab(title="Interactions", value="interactions"):
                _build_interactions_tab(sv, X_test, feature_names)

    return PrefabApp(view=view, theme=APP_THEME, stylesheets=[CHART_FALLBACK_CSS])


# ── Builders ───────────────────────────────────────────────────────


def _build_model_info(meta: dict, sv: np.ndarray, predictions: np.ndarray, base_value: float):
    """Top-level model summary metrics."""
    metrics = meta.get("metrics", {})
    task = meta.get("task", "unknown")

    with Row(gap=4, cssClass="flex-wrap"):
        Metric(label="Task", value=task.title())
        Metric(label="Test Samples", value=str(sv.shape[0]))
        Metric(label="Features", value=str(sv.shape[1]))
        Metric(label="Base Value", value=f"{base_value:,.2f}",
               description="Average model output")

        if task == "regression":
            if "r2" in metrics:
                Metric(label="R²", value=f"{metrics['r2']:.4f}")
            if "rmse" in metrics:
                Metric(label="RMSE", value=f"{metrics['rmse']:,.2f}")
        else:
            if "accuracy" in metrics:
                Metric(label="Accuracy", value=f"{metrics['accuracy']:.4f}")
            if "f1_weighted" in metrics:
                Metric(label="F1", value=f"{metrics['f1_weighted']:.4f}")


def _build_importance_tab(sv: np.ndarray, feature_names: list[str]):
    """Global feature importance — horizontal bar chart + table."""
    mean_abs = np.mean(np.abs(sv), axis=0)
    mean_signed = np.mean(sv, axis=0)

    # Sort by importance
    order = np.argsort(mean_abs)[::-1]

    # Bar chart data
    chart_data = [
        {
            "feature": feature_names[i],
            "importance": round(float(mean_abs[i]), 6),
        }
        for i in order
    ]

    with Div(style=chart_color_vars(["importance"])):
        BarChart(
            data=chart_data,
            series=series_palette(["importance"], labels=["Mean |SHAP|"]),
            xAxis="feature",
            height=max(250, len(feature_names) * 35),
            horizontal=True,
        )

    Separator()
    Heading("Detail", level=3)

    # Table with signed direction
    table_rows = [
        {
            "rank": idx + 1,
            "feature": feature_names[i],
            "mean_abs_shap": round(float(mean_abs[i]), 6),
            "mean_shap": round(float(mean_signed[i]), 6),
            "direction": "↑ positive" if mean_signed[i] > 0 else "↓ negative",
            "std_shap": round(float(np.std(sv[:, i])), 6),
        }
        for idx, i in enumerate(order)
    ]

    DataTable(
        columns=[
            DataTableColumn(key="rank", header="#", sortable=True, width="50px"),
            DataTableColumn(key="feature", header="Feature", sortable=True),
            DataTableColumn(key="mean_abs_shap", header="Mean |SHAP|", sortable=True),
            DataTableColumn(key="mean_shap", header="Mean SHAP", sortable=True),
            DataTableColumn(key="direction", header="Direction", sortable=True),
            DataTableColumn(key="std_shap", header="Std SHAP", sortable=True),
        ],
        rows=table_rows,
    )


def _build_effects_tab(sv: np.ndarray, X_test: np.ndarray, feature_names: list[str]):
    """Per-feature scatter plots: feature value vs. SHAP value (beeswarm replacement)."""
    mean_abs = np.mean(np.abs(sv), axis=0)
    order = np.argsort(mean_abs)[::-1]

    # Show top features
    top_n = min(8, len(feature_names))
    Muted(f"Showing top {top_n} features by importance. "
          "Each dot = one test sample. X-axis = feature value, Y-axis = SHAP contribution.")

    with Grid(columns=2, gap=4):
        for rank, i in enumerate(order[:top_n]):
            feat_vals = X_test[:, i]
            shap_vals = sv[:, i]

            # Filter out NaN
            valid = ~(np.isnan(feat_vals) | np.isnan(shap_vals))
            feat_valid = feat_vals[valid]
            shap_valid = shap_vals[valid]

            if len(feat_valid) == 0:
                continue

            data = scatter_fill([
                {
                    "feature_value": round(float(fv), 4),
                    "shap_value": round(float(sv_val), 6),
                }
                for fv, sv_val in zip(feat_valid, shap_valid)
            ])

            # Correlation
            if len(feat_valid) > 5:
                corr = float(np.corrcoef(feat_valid, shap_valid)[0, 1])
                corr_str = f" (r={corr:.2f})"
            else:
                corr_str = ""

            with Card():
                with CardHeader():
                    CardTitle(f"#{rank + 1} {feature_names[i]}{corr_str}")
                with CardContent():
                    with Div(style=chart_color_vars(["shap_value"])):
                        ScatterChart(
                            data=data,
                            series=series_palette(["shap_value"], labels=["SHAP"]),
                            xAxis="feature_value",
                            yAxis="shap_value",
                            height=220,
                        )


def _build_instances_tab(
    sv: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    predictions: np.ndarray,
    base_value: float,
):
    """Waterfall-style explanations for individual predictions."""
    n_samples = sv.shape[0]

    # Pick interesting instances: highest, lowest, and median prediction
    pred_order = np.argsort(predictions)
    interesting = {
        "Highest prediction": int(pred_order[-1]),
        "Lowest prediction": int(pred_order[0]),
        "Median prediction": int(pred_order[len(pred_order) // 2]),
    }

    Muted("Waterfall breakdown for selected predictions. "
          "Bars show how each feature pushes the prediction up or down from the base value.")

    with Accordion(multiple=True, collapsible=True):
        for label, idx in interesting.items():
            pred_val = float(predictions[idx])
            instance_sv = sv[idx]

            # Sort contributions by absolute SHAP
            contrib_order = np.argsort(np.abs(instance_sv))[::-1]

            # Build waterfall data — features pushing up vs. down
            waterfall_data = []
            for fi in contrib_order:
                shap_val = float(instance_sv[fi])
                feat_val = float(X_test[idx, fi])
                waterfall_data.append({
                    "feature": f"{feature_names[fi]} = {feat_val:.2f}",
                    "pushes_up": round(max(0, shap_val), 6),
                    "pushes_down": round(min(0, shap_val), 6),
                })

            with AccordionItem(
                title=f"{label}: {pred_val:,.2f} (row {idx})",
                value=label,
            ):
                with Row(gap=4, cssClass="mb-4"):
                    Metric(label="Prediction", value=f"{pred_val:,.2f}")
                    Metric(label="Base Value", value=f"{base_value:,.2f}")
                    Metric(
                        label="Total SHAP",
                        value=f"{float(np.sum(instance_sv)):+,.2f}",
                        description="Sum of all feature contributions",
                    )

                with Div(style={"--color-pushes_up": "#5cb85c", "--color-pushes_down": "#c9302c"}):
                    BarChart(
                        data=waterfall_data,
                        series=[
                            ChartSeries(dataKey="pushes_up", label="↑ Increases", color="#5cb85c"),
                            ChartSeries(dataKey="pushes_down", label="↓ Decreases", color="#c9302c"),
                        ],
                        xAxis="feature",
                        height=max(200, len(waterfall_data) * 30),
                        horizontal=True,
                        stacked=True,
                    )


def _build_interactions_tab(sv: np.ndarray, X_test: np.ndarray, feature_names: list[str]):
    """Approximate interaction strength from SHAP value correlations."""
    n_features = len(feature_names)

    if n_features < 2:
        Text("Need at least 2 features for interaction analysis.")
        return

    Muted("Interaction strength estimated from the correlation between each feature's "
          "values and another feature's SHAP contributions. "
          "High values suggest the features work together to influence predictions.")

    # Compute pairwise interaction proxy:
    # |corr(feature_i_values, shap_j)| — how much feature i's value modulates feature j's effect
    pairs = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            feat_i = X_test[:, i]
            shap_j = sv[:, j]
            feat_j = X_test[:, j]
            shap_i = sv[:, i]

            valid_ij = ~(np.isnan(feat_i) | np.isnan(shap_j))
            valid_ji = ~(np.isnan(feat_j) | np.isnan(shap_i))

            corr_ij = abs(float(np.corrcoef(feat_i[valid_ij], shap_j[valid_ij])[0, 1])) if valid_ij.sum() > 5 else 0
            corr_ji = abs(float(np.corrcoef(feat_j[valid_ji], shap_i[valid_ji])[0, 1])) if valid_ji.sum() > 5 else 0

            interaction = max(corr_ij, corr_ji)
            if not np.isnan(interaction):
                pairs.append({
                    "feature_a": feature_names[i],
                    "feature_b": feature_names[j],
                    "interaction_strength": round(interaction, 4),
                })

    pairs.sort(key=lambda x: x["interaction_strength"], reverse=True)
    top_pairs = pairs[:15]

    if not top_pairs:
        Text("Could not compute interactions.")
        return

    # Bar chart
    chart_data = [
        {
            "pair": f"{p['feature_a']} × {p['feature_b']}",
            "strength": p["interaction_strength"],
        }
        for p in top_pairs[:10]
    ]

    with Div(style=chart_color_vars(["strength"])):
        BarChart(
            data=chart_data,
            series=series_palette(["strength"], labels=["Interaction Strength"]),
            xAxis="pair",
            height=300,
            horizontal=True,
        )

    Separator()

    DataTable(
        columns=[
            DataTableColumn(key="feature_a", header="Feature A", sortable=True),
            DataTableColumn(key="feature_b", header="Feature B", sortable=True),
            DataTableColumn(key="interaction_strength", header="Strength", sortable=True),
        ],
        rows=top_pairs,
        search=True,
    )
