"""XGBoost training tools with auto-preprocessing."""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

from data_science_mcp.store import Store
from data_science_mcp.utils.diagnosis import NA_MARKERS
from data_science_mcp.utils.dtypes import detect_task_type
from data_science_mcp.utils.formatting import format_result


def _coerce_numeric_columns(df: pd.DataFrame, exclude: str = "") -> pd.DataFrame:
    """Try to convert string columns that contain mostly numeric values.

    Handles common statistical markers like '.', '-', '...' by replacing them with NaN.
    """
    df = df.copy()
    for col in df.columns:
        if col == exclude:
            continue
        if not pd.api.types.is_string_dtype(df[col]):
            continue
        cleaned = df[col].copy()
        cleaned = cleaned.replace(NA_MARKERS, np.nan)
        # Strip whitespace
        cleaned = cleaned.where(cleaned.isna(), cleaned.str.strip())
        try:
            converted = pd.to_numeric(cleaned, errors="coerce")
            # Accept if at least 50% of non-null values converted successfully
            original_non_null = cleaned.notna().sum()
            converted_non_null = converted.notna().sum()
            if original_non_null > 0 and converted_non_null / original_non_null >= 0.5:
                df[col] = converted
        except (ValueError, TypeError):
            pass
    return df


def _build_preprocessor(df: pd.DataFrame, target_col: str) -> tuple[ColumnTransformer, list[str]]:
    """Build a preprocessing pipeline for features."""
    feature_cols = [c for c in df.columns if c != target_col]
    numeric_cols = df[feature_cols].select_dtypes(include="number").columns.tolist()
    categorical_cols = df[feature_cols].select_dtypes(include=["object", "category", "string"]).columns.tolist()

    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            SimpleImputer(strategy="median"),
            numeric_cols,
        ))
    if categorical_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]),
            categorical_cols,
        ))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    ordered_features = numeric_cols + categorical_cols
    return preprocessor, ordered_features


async def train_xgboost(
    store: Store,
    session_id: str,
    dataset: str,
    target_column: str,
    task: str = "auto",
    test_size: float = 0.2,
    params: dict | None = None,
    model_name: str | None = None,
) -> str:
    """Train an XGBoost model on a dataset with auto-preprocessing."""
    df = await store.load_dataset(session_id, dataset)

    if target_column not in df.columns:
        return format_result({"error": f"Target column '{target_column}' not found"})

    # Coerce string columns that are actually numeric
    df = _coerce_numeric_columns(df, exclude=target_column)

    # Coerce target column separately
    if pd.api.types.is_string_dtype(df[target_column]):
        target_cleaned = df[target_column].replace(NA_MARKERS, np.nan)
        target_numeric = pd.to_numeric(target_cleaned.str.strip(), errors="coerce")
        non_null_ratio = target_numeric.notna().sum() / target_cleaned.notna().sum() if target_cleaned.notna().sum() > 0 else 0
        if non_null_ratio >= 0.5:
            df[target_column] = target_numeric

    # Drop rows where target is NaN
    target_nulls = df[target_column].isna().sum()
    df = df.dropna(subset=[target_column]).reset_index(drop=True)
    if len(df) == 0:
        return format_result({"error": f"No valid rows remaining after dropping NaN targets"})

    # Detect task type
    if task == "auto":
        task = detect_task_type(df[target_column])

    # Prepare target
    y = df[target_column].copy()
    label_encoder = None
    if task == "classification" and pd.api.types.is_string_dtype(y):
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y.astype(str)), index=y.index)

    # Build preprocessor (uses coerced dtypes)
    preprocessor, feature_names = _build_preprocessor(df, target_column)

    # Split
    feature_df = df[[c for c in df.columns if c != target_column]]
    X_train, X_test, y_train, y_test = train_test_split(
        feature_df, y, test_size=test_size, random_state=42
    )

    # Fit preprocessor and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Default params
    default_params = {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1, "random_state": 42}
    if params:
        default_params.update(params)

    # Train
    if task == "classification":
        n_classes = int(y.nunique())
        if n_classes == 2:
            model = xgb.XGBClassifier(
                **default_params, eval_metric="logloss", enable_categorical=False
            )
        else:
            model = xgb.XGBClassifier(
                **default_params, eval_metric="mlogloss", enable_categorical=False
            )
    else:
        model = xgb.XGBRegressor(
            **default_params, eval_metric="rmse", enable_categorical=False
        )

    model.fit(
        X_train_processed,
        y_train,
        eval_set=[(X_test_processed, y_test)],
        verbose=False,
    )

    # Evaluate
    y_pred = model.predict(X_test_processed)
    if task == "classification":
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        }
        if label_encoder:
            metrics["classes"] = label_encoder.classes_.tolist()
    else:
        metrics = {
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
            "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
            "r2": round(float(r2_score(y_test, y_pred)), 4),
        }

    # Feature importances
    importances = model.feature_importances_
    feature_importance = sorted(
        [
            {"feature": name, "importance": round(float(imp), 4)}
            for name, imp in zip(feature_names, importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Store model
    name = model_name or f"{dataset}__{target_column}"
    metadata = {
        "dataset": dataset,
        "target_column": target_column,
        "task": task,
        "feature_names": feature_names,
        "test_size": test_size,
        "params": default_params,
        "metrics": metrics,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    if label_encoder:
        metadata["label_classes"] = label_encoder.classes_.tolist()

    # Bundle preprocessor and label_encoder together
    preprocessing_bundle = {
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "feature_columns": [c for c in df.columns if c != target_column],
    }
    await store.save_model(session_id, name, model, metadata, preprocessing_bundle)

    # Also store the processed test set for SHAP analysis
    test_data = {
        "X_test": X_test_processed,
        "feature_names": feature_names,
    }
    from data_science_mcp.utils.serialization import serialize_object
    await store._sm.set(
        session_id, "model_test_data", name, serialize_object(test_data)
    )

    result = {
        "status": "trained",
        "model_name": name,
        "task": task,
        "metrics": metrics,
        "feature_importance": feature_importance,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    if target_nulls > 0:
        result["rows_dropped_nan_target"] = int(target_nulls)
    return format_result(result)


async def list_models(store: Store, session_id: str) -> str:
    """List all trained models in the current session."""
    models = await store.list_models(session_id)
    if not models:
        return format_result({"models": [], "message": "No models trained"})
    return format_result({"models": models})


async def predict(
    store: Store,
    session_id: str,
    model_name: str,
    dataset: str,
) -> str:
    """Run predictions on a dataset using a trained model."""
    model = await store.load_model(session_id, model_name)
    meta = await store.get_model_metadata(session_id, model_name)
    bundle = await store.load_preprocessor(session_id, model_name)
    df = await store.load_dataset(session_id, dataset)

    preprocessor = bundle["preprocessor"]
    label_encoder = bundle["label_encoder"]
    feature_columns = bundle["feature_columns"]

    # Ensure we use the same columns
    missing_cols = [c for c in feature_columns if c not in df.columns]
    if missing_cols:
        return format_result({"error": f"Missing columns in dataset: {missing_cols}"})

    X = preprocessor.transform(df[feature_columns])
    predictions = model.predict(X)

    if label_encoder:
        predictions = label_encoder.inverse_transform(predictions.astype(int))

    result = {
        "model_name": model_name,
        "dataset": dataset,
        "num_predictions": len(predictions),
        "predictions_sample": predictions[:20].tolist(),
    }
    if meta["task"] == "classification":
        unique, counts = np.unique(predictions, return_counts=True)
        result["prediction_distribution"] = {
            str(k): int(v) for k, v in zip(unique, counts)
        }
    else:
        result["prediction_stats"] = {
            "mean": round(float(np.mean(predictions)), 4),
            "std": round(float(np.std(predictions)), 4),
            "min": round(float(np.min(predictions)), 4),
            "max": round(float(np.max(predictions)), 4),
        }

    return format_result(result)
