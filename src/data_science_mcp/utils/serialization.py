"""Serialization helpers for Redis storage."""

import io
import json
import pickle

import pandas as pd
import xgboost as xgb


def serialize_dataframe(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, engine="pyarrow")
    return buf.getvalue()


def deserialize_dataframe(data: bytes) -> pd.DataFrame:
    buf = io.BytesIO(data)
    return pd.read_parquet(buf, engine="pyarrow")


def serialize_model(model: xgb.XGBModel) -> bytes:
    buf = io.BytesIO()
    pickle.dump(model, buf)
    return buf.getvalue()


def deserialize_model(data: bytes) -> xgb.XGBModel:
    buf = io.BytesIO(data)
    return pickle.load(buf)  # noqa: S301


def serialize_object(obj: object) -> bytes:
    return pickle.dumps(obj)


def deserialize_object(data: bytes) -> object:
    return pickle.loads(data)  # noqa: S301


def serialize_metadata(meta: dict) -> bytes:
    return json.dumps(meta).encode()


def deserialize_metadata(data: bytes) -> dict:
    return json.loads(data.decode())
