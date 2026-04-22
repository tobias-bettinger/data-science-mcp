"""SHAP-based analysis tools — feature importance, interactions, root cause analysis."""

import numpy as np
import pandas as pd
import shap

from data_science_mcp.store import Store
from data_science_mcp.utils.formatting import format_result
from data_science_mcp.utils.serialization import deserialize_object


async def _ensure_shap(store: Store, session_id: str, model_name: str) -> tuple:
    """Compute and cache SHAP values if not already available."""
    try:
        shap_values = await store.load_shap_values(session_id, model_name)
        explainer = await store.load_shap_explainer(session_id, model_name)
        return shap_values, explainer
    except KeyError:
        pass

    model = await store.load_model(session_id, model_name)
    test_data_bytes = await store._sm.get(session_id, "model_test_data", model_name)
    if test_data_bytes is None:
        raise KeyError(f"Test data for model '{model_name}' not found. Re-train the model.")
    test_data = deserialize_object(test_data_bytes)

    X_test = test_data["X_test"]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    await store.save_shap(session_id, model_name, shap_values, explainer)
    return shap_values, explainer


async def _get_feature_names(store: Store, session_id: str, model_name: str) -> list[str]:
    meta = await store.get_model_metadata(session_id, model_name)
    return meta["feature_names"]


async def _get_test_X(store: Store, session_id: str, model_name: str) -> np.ndarray:
    test_data_bytes = await store._sm.get(session_id, "model_test_data", model_name)
    test_data = deserialize_object(test_data_bytes)
    return test_data["X_test"]


async def shap_summary(store: Store, session_id: str, model_name: str) -> str:
    """Global feature importance via mean absolute SHAP values with direction of effect."""
    shap_values, _ = await _ensure_shap(store, session_id, model_name)
    feature_names = await _get_feature_names(store, session_id, model_name)
    meta = await store.get_model_metadata(session_id, model_name)

    # Handle multi-class: shap_values is a list of arrays
    if isinstance(shap_values, list):
        # Average across classes for overall importance
        sv = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        mean_shap = np.mean(sv, axis=0)
        # Direction: use first class vs rest for binary, aggregate for multi
        direction = np.mean(shap_values[0], axis=0)
    else:
        mean_shap = np.mean(np.abs(shap_values), axis=0)
        direction = np.mean(shap_values, axis=0)

    features = sorted(
        [
            {
                "feature": name,
                "mean_abs_shap": round(float(imp), 6),
                "mean_shap": round(float(d), 6),
                "direction": "positive" if d > 0 else "negative",
            }
            for name, imp, d in zip(feature_names, mean_shap, direction)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    return format_result({
        "model_name": model_name,
        "task": meta["task"],
        "num_samples": int(shap_values[0].shape[0]) if isinstance(shap_values, list) else int(shap_values.shape[0]),
        "feature_importance": features,
    })


async def shap_feature_detail(
    store: Store, session_id: str, model_name: str, feature: str
) -> str:
    """Deep dive on one feature: value-SHAP relationship, percentile effects."""
    shap_values, _ = await _ensure_shap(store, session_id, model_name)
    feature_names = await _get_feature_names(store, session_id, model_name)
    X_test = await _get_test_X(store, session_id, model_name)

    if feature not in feature_names:
        return format_result({"error": f"Feature '{feature}' not found. Available: {feature_names}"})

    idx = feature_names.index(feature)

    # Get SHAP values for this feature
    if isinstance(shap_values, list):
        sv = shap_values[0][:, idx]  # first class for binary, primary class
    else:
        sv = shap_values[:, idx]

    feature_values = X_test[:, idx] if hasattr(X_test, "__getitem__") else X_test.iloc[:, idx]

    # Percentile analysis
    percentiles = [10, 25, 50, 75, 90]
    percentile_effects = []
    for p in percentiles:
        threshold = np.percentile(feature_values, p)
        mask = feature_values <= threshold
        if mask.sum() > 0:
            percentile_effects.append({
                "percentile": p,
                "feature_value_threshold": round(float(threshold), 4),
                "mean_shap_at_or_below": round(float(np.mean(sv[mask])), 6),
                "mean_shap_above": round(float(np.mean(sv[~mask])), 6) if (~mask).sum() > 0 else None,
            })

    # Correlation between feature value and SHAP value
    valid = ~(np.isnan(feature_values) | np.isnan(sv))
    if valid.sum() > 10:
        corr = float(np.corrcoef(feature_values[valid], sv[valid])[0, 1])
    else:
        corr = None

    return format_result({
        "model_name": model_name,
        "feature": feature,
        "mean_abs_shap": round(float(np.mean(np.abs(sv))), 6),
        "mean_shap": round(float(np.mean(sv)), 6),
        "std_shap": round(float(np.std(sv)), 6),
        "min_shap": round(float(np.min(sv)), 6),
        "max_shap": round(float(np.max(sv)), 6),
        "value_shap_correlation": round(corr, 4) if corr is not None else None,
        "percentile_effects": percentile_effects,
        "interpretation": (
            f"Higher values of '{feature}' tend to {'increase' if (corr or 0) > 0 else 'decrease'} "
            f"the prediction" if corr is not None else "Insufficient data for interpretation"
        ),
    })


async def shap_interactions(
    store: Store, session_id: str, model_name: str, top_n: int = 10
) -> str:
    """Top feature interaction pairs based on SHAP interaction values."""
    model = await store.load_model(session_id, model_name)
    X_test = await _get_test_X(store, session_id, model_name)
    feature_names = await _get_feature_names(store, session_id, model_name)

    explainer = shap.TreeExplainer(model)

    # Limit samples for interaction computation (expensive)
    max_samples = min(500, X_test.shape[0])
    X_sample = X_test[:max_samples]

    interaction_values = explainer.shap_interaction_values(X_sample)

    # Handle multi-class
    if isinstance(interaction_values, list):
        interaction_values = interaction_values[0]

    # Average absolute interaction values across samples
    mean_interactions = np.mean(np.abs(interaction_values), axis=0)

    # Extract top pairs
    pairs = []
    n_features = len(feature_names)
    for i in range(n_features):
        for j in range(i + 1, n_features):
            pairs.append({
                "feature_a": feature_names[i],
                "feature_b": feature_names[j],
                "mean_abs_interaction": round(float(mean_interactions[i, j]), 6),
            })

    pairs.sort(key=lambda x: x["mean_abs_interaction"], reverse=True)
    top_pairs = pairs[:top_n]

    return format_result({
        "model_name": model_name,
        "samples_used": max_samples,
        "top_interactions": top_pairs,
    })


async def shap_explain_instance(
    store: Store,
    session_id: str,
    model_name: str,
    row_index: int,
) -> str:
    """Explain a single prediction — waterfall-style SHAP breakdown."""
    shap_values, explainer = await _ensure_shap(store, session_id, model_name)
    feature_names = await _get_feature_names(store, session_id, model_name)
    X_test = await _get_test_X(store, session_id, model_name)
    meta = await store.get_model_metadata(session_id, model_name)

    max_idx = X_test.shape[0] - 1
    if row_index < 0 or row_index > max_idx:
        return format_result({"error": f"row_index must be 0-{max_idx}"})

    if isinstance(shap_values, list):
        sv = shap_values[0][row_index]
    else:
        sv = shap_values[row_index]

    feature_values = X_test[row_index]
    base_value = float(explainer.expected_value[0]) if isinstance(explainer.expected_value, (list, np.ndarray)) else float(explainer.expected_value)

    contributions = sorted(
        [
            {
                "feature": name,
                "feature_value": round(float(val), 4),
                "shap_value": round(float(s), 6),
                "direction": "increases prediction" if s > 0 else "decreases prediction",
            }
            for name, val, s in zip(feature_names, feature_values, sv)
        ],
        key=lambda x: abs(x["shap_value"]),
        reverse=True,
    )

    prediction = base_value + float(np.sum(sv))

    return format_result({
        "model_name": model_name,
        "row_index": row_index,
        "base_value": round(base_value, 6),
        "prediction": round(prediction, 6),
        "contributions": contributions,
    })


async def root_cause_analysis(
    store: Store,
    session_id: str,
    model_name: str,
    mode: str = "condition",
    condition: str | None = None,
    group_column: str | None = None,
    group_a: str | None = None,
    group_b: str | None = None,
    top_n: int = 10,
) -> str:
    """Analyze root causes using SHAP values.

    Two modes:
    - condition: filter by a condition on the target (e.g. "target > 100") and find
      which features drive those high/low predictions
    - subgroup: compare two subgroups and find which features explain the difference
    """
    shap_values, _ = await _ensure_shap(store, session_id, model_name)
    feature_names = await _get_feature_names(store, session_id, model_name)
    X_test = await _get_test_X(store, session_id, model_name)
    meta = await store.get_model_metadata(session_id, model_name)
    model = await store.load_model(session_id, model_name)

    if isinstance(shap_values, list):
        sv = shap_values[0]
    else:
        sv = shap_values

    predictions = model.predict(X_test)

    if mode == "condition" and condition:
        # Parse simple conditions like "> 100", "== 1", "< 50"
        condition = condition.strip()
        try:
            if condition.startswith(">="):
                mask = predictions >= float(condition[2:])
            elif condition.startswith("<="):
                mask = predictions <= float(condition[2:])
            elif condition.startswith(">"):
                mask = predictions > float(condition[1:])
            elif condition.startswith("<"):
                mask = predictions < float(condition[1:])
            elif condition.startswith("=="):
                val = condition[2:].strip()
                try:
                    mask = predictions == float(val)
                except ValueError:
                    mask = predictions.astype(str) == val
            elif condition.startswith("!="):
                val = condition[2:].strip()
                try:
                    mask = predictions != float(val)
                except ValueError:
                    mask = predictions.astype(str) != val
            else:
                return format_result({"error": f"Cannot parse condition: '{condition}'. Use >, <, >=, <=, ==, !="})
        except ValueError as e:
            return format_result({"error": f"Invalid condition value: {e}"})

        if mask.sum() == 0:
            return format_result({"error": "No samples match the condition"})

        # SHAP values for matching vs non-matching samples
        sv_match = sv[mask]
        sv_rest = sv[~mask]

        mean_shap_match = np.mean(sv_match, axis=0)
        mean_shap_rest = np.mean(sv_rest, axis=0) if (~mask).sum() > 0 else np.zeros_like(mean_shap_match)
        diff = mean_shap_match - mean_shap_rest

        drivers = sorted(
            [
                {
                    "feature": name,
                    "mean_shap_condition": round(float(m), 6),
                    "mean_shap_rest": round(float(r), 6),
                    "shap_difference": round(float(d), 6),
                    "abs_difference": round(float(abs(d)), 6),
                    "direction": "drives toward condition" if d > 0 else "drives away from condition",
                    "feature_mean_condition": round(float(np.mean(X_test[mask, i])), 4),
                    "feature_mean_rest": round(float(np.mean(X_test[~mask, i])), 4) if (~mask).sum() > 0 else None,
                }
                for i, (name, m, r, d) in enumerate(zip(feature_names, mean_shap_match, mean_shap_rest, diff))
            ],
            key=lambda x: x["abs_difference"],
            reverse=True,
        )[:top_n]

        return format_result({
            "model_name": model_name,
            "analysis_mode": "condition",
            "condition": condition,
            "samples_matching": int(mask.sum()),
            "samples_rest": int((~mask).sum()),
            "root_cause_drivers": drivers,
            "interpretation": (
                f"The top drivers for predictions matching '{condition}' are listed above. "
                f"Features with positive 'shap_difference' push predictions toward the condition, "
                f"while negative values pull away from it. "
                f"The 'feature_mean' values show how feature values differ between the two groups."
            ),
        })

    elif mode == "subgroup" and group_column and group_a is not None and group_b is not None:
        # Subgroup comparison requires the original dataset
        dataset = meta["dataset"]
        df = await store.load_dataset(session_id, dataset)

        if group_column not in df.columns:
            return format_result({"error": f"Column '{group_column}' not found in dataset"})

        # We need to match test set indices — use the test data size
        n_test = X_test.shape[0]
        n_total = len(df)
        # The test set is the last test_size fraction
        test_start = n_total - n_test
        df_test = df.iloc[test_start:].reset_index(drop=True)

        mask_a = df_test[group_column].astype(str) == str(group_a)
        mask_b = df_test[group_column].astype(str) == str(group_b)

        if mask_a.sum() == 0:
            return format_result({"error": f"No samples in group '{group_a}'"})
        if mask_b.sum() == 0:
            return format_result({"error": f"No samples in group '{group_b}'"})

        sv_a = sv[mask_a.values]
        sv_b = sv[mask_b.values]

        mean_a = np.mean(sv_a, axis=0)
        mean_b = np.mean(sv_b, axis=0)
        diff = mean_a - mean_b

        drivers = sorted(
            [
                {
                    "feature": name,
                    "mean_shap_group_a": round(float(a), 6),
                    "mean_shap_group_b": round(float(b), 6),
                    "shap_difference": round(float(d), 6),
                    "abs_difference": round(float(abs(d)), 6),
                    "favors": f"group_{group_a}" if d > 0 else f"group_{group_b}",
                    "feature_mean_group_a": round(float(np.mean(X_test[mask_a.values, i])), 4),
                    "feature_mean_group_b": round(float(np.mean(X_test[mask_b.values, i])), 4),
                }
                for i, (name, a, b, d) in enumerate(zip(feature_names, mean_a, mean_b, diff))
            ],
            key=lambda x: x["abs_difference"],
            reverse=True,
        )[:top_n]

        return format_result({
            "model_name": model_name,
            "analysis_mode": "subgroup_comparison",
            "group_column": group_column,
            "group_a": {"value": group_a, "samples": int(mask_a.sum())},
            "group_b": {"value": group_b, "samples": int(mask_b.sum())},
            "mean_prediction_a": round(float(np.mean(predictions[mask_a.values])), 4),
            "mean_prediction_b": round(float(np.mean(predictions[mask_b.values])), 4),
            "root_cause_drivers": drivers,
            "interpretation": (
                f"Comparing group '{group_a}' vs '{group_b}' on '{group_column}'. "
                f"Features with positive 'shap_difference' push predictions higher for group '{group_a}', "
                f"while negative values push higher for group '{group_b}'. "
                f"The 'feature_mean' values show the actual feature value differences between groups."
            ),
        })

    else:
        return format_result({
            "error": "Specify mode='condition' with a condition string, or mode='subgroup' with group_column, group_a, and group_b"
        })
