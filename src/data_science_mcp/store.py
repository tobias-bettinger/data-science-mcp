"""Redis-backed store for datasets, models, and SHAP artifacts."""

import pandas as pd
import xgboost as xgb

from data_science_mcp.session import SessionManager
from data_science_mcp.utils.serialization import (
    deserialize_dataframe,
    deserialize_metadata,
    deserialize_model,
    deserialize_object,
    serialize_dataframe,
    serialize_metadata,
    serialize_model,
    serialize_object,
)

MAX_DATASET_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB

NS_DATASET = "datasets"
NS_DATASET_META = "datasets_meta"
NS_MODEL = "models"
NS_MODEL_META = "models_meta"
NS_SHAP = "shap"
NS_PREPROCESSOR = "preprocessors"


class Store:
    def __init__(self, session_manager: SessionManager):
        self._sm = session_manager

    # --- Datasets ---

    async def save_dataset(
        self, session_id: str, name: str, df: pd.DataFrame, metadata: dict
    ) -> None:
        data = serialize_dataframe(df)
        if len(data) > MAX_DATASET_SIZE_BYTES:
            raise ValueError(
                f"Dataset '{name}' is {len(data) / 1024 / 1024:.0f}MB, "
                f"exceeds {MAX_DATASET_SIZE_BYTES / 1024 / 1024:.0f}MB limit"
            )
        await self._sm.set(session_id, NS_DATASET, name, data)
        await self._sm.set(session_id, NS_DATASET_META, name, serialize_metadata(metadata))

    async def load_dataset(self, session_id: str, name: str) -> pd.DataFrame:
        data = await self._sm.get(session_id, NS_DATASET, name)
        if data is None:
            raise KeyError(f"Dataset '{name}' not found")
        return deserialize_dataframe(data)

    async def get_dataset_metadata(self, session_id: str, name: str) -> dict:
        data = await self._sm.get(session_id, NS_DATASET_META, name)
        if data is None:
            raise KeyError(f"Dataset '{name}' not found")
        return deserialize_metadata(data)

    async def list_datasets(self, session_id: str) -> list[dict]:
        names = await self._sm.list_keys(session_id, NS_DATASET_META)
        results = []
        for name in names:
            meta = await self.get_dataset_metadata(session_id, name)
            results.append({"name": name, **meta})
        return results

    async def drop_dataset(self, session_id: str, name: str) -> bool:
        d1 = await self._sm.delete(session_id, NS_DATASET, name)
        d2 = await self._sm.delete(session_id, NS_DATASET_META, name)
        return d1 or d2

    # --- Models ---

    async def save_model(
        self,
        session_id: str,
        name: str,
        model: xgb.XGBModel,
        metadata: dict,
        preprocessor: object | None = None,
    ) -> None:
        await self._sm.set(session_id, NS_MODEL, name, serialize_model(model))
        await self._sm.set(session_id, NS_MODEL_META, name, serialize_metadata(metadata))
        if preprocessor is not None:
            await self._sm.set(
                session_id, NS_PREPROCESSOR, name, serialize_object(preprocessor)
            )

    async def load_model(self, session_id: str, name: str) -> xgb.XGBModel:
        data = await self._sm.get(session_id, NS_MODEL, name)
        if data is None:
            raise KeyError(f"Model '{name}' not found")
        return deserialize_model(data)

    async def load_preprocessor(self, session_id: str, name: str) -> object | None:
        data = await self._sm.get(session_id, NS_PREPROCESSOR, name)
        if data is None:
            return None
        return deserialize_object(data)

    async def get_model_metadata(self, session_id: str, name: str) -> dict:
        data = await self._sm.get(session_id, NS_MODEL_META, name)
        if data is None:
            raise KeyError(f"Model '{name}' not found")
        return deserialize_metadata(data)

    async def list_models(self, session_id: str) -> list[dict]:
        names = await self._sm.list_keys(session_id, NS_MODEL_META)
        results = []
        for name in names:
            meta = await self.get_model_metadata(session_id, name)
            results.append({"name": name, **meta})
        return results

    # --- SHAP ---

    async def save_shap(
        self, session_id: str, model_name: str, shap_values: object, explainer: object
    ) -> None:
        await self._sm.set(
            session_id, NS_SHAP, f"{model_name}:values", serialize_object(shap_values)
        )
        await self._sm.set(
            session_id, NS_SHAP, f"{model_name}:explainer", serialize_object(explainer)
        )

    async def load_shap_values(self, session_id: str, model_name: str) -> object:
        data = await self._sm.get(session_id, NS_SHAP, f"{model_name}:values")
        if data is None:
            raise KeyError(f"SHAP values for model '{model_name}' not found")
        return deserialize_object(data)

    async def load_shap_explainer(self, session_id: str, model_name: str) -> object:
        data = await self._sm.get(session_id, NS_SHAP, f"{model_name}:explainer")
        if data is None:
            raise KeyError(f"SHAP explainer for model '{model_name}' not found")
        return deserialize_object(data)
