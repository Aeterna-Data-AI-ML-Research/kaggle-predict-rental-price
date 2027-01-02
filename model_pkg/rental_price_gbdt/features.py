"""Feature pipeline for the Rental Price GBDT: 5-Fold Models + Honest OOF model.

Identical to the public notebook "5-fold LightGBM XGBoost CatBoost". Input is a
DataFrame with the competition's raw columns; output is the model frame.

Original-listing priors are group means / medians / counts of price in the
public original listings (Gyodi & Nawaro 2021, CC BY 4.0). They ship with the
model as small CSV tables in `priors/`, so inference needs no extra dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CAT_COLS = ["city", "day_type", "room_type"]
FEATURE_COLS = [
    "city", "day_type", "room_type", "person_capacity", "host_is_superhost",
    "multi", "biz", "cleanliness_rating", "guest_satisfaction_overall",
    "bedrooms", "dist", "metro_dist", "attr_index_norm", "rest_index_norm",
    "lng", "lat",
]
PRIOR_KEYS = {
    "city": ["city"],
    "city_day": ["city", "day_type"],
    "city_room": ["city", "room_type"],
    "city_room_day": ["city", "room_type", "day_type"],
    "city_bed": ["city", "bedrooms"],
}
EXTRA = [
    "bedrooms_per_person", "dist_plus_metro", "attr_rest", "rating_gap",
    "is_weekend", "is_entire", "log_dist", "log_metro",
]


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["bedrooms_per_person"] = out["bedrooms"] / out["person_capacity"].clip(lower=1)
    out["dist_plus_metro"] = out["dist"] + out["metro_dist"]
    out["attr_rest"] = out["attr_index_norm"] * out["rest_index_norm"]
    out["rating_gap"] = out["guest_satisfaction_overall"] - 10 * out["cleanliness_rating"]
    out["is_weekend"] = (out["day_type"] == "weekends").astype(np.int8)
    out["is_entire"] = (out["room_type"] == "Entire home/apt").astype(np.int8)
    out["log_dist"] = np.log1p(out["dist"].clip(lower=0))
    out["log_metro"] = np.log1p(out["metro_dist"].clip(lower=0))
    return out


def original_priors(orig: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build prior tables from the original listings (used once, at build time)."""
    tables = {}
    for name, cols in PRIOR_KEYS.items():
        g = orig.groupby(cols, dropna=False)["price"].agg(["mean", "median", "count"]).reset_index()
        tables[name] = g.rename(columns={
            "mean": f"orig_{name}_mean",
            "median": f"orig_{name}_median",
            "count": f"orig_{name}_count",
        })
    return tables


def load_priors(model_dir: Path) -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(Path(model_dir) / "priors" / f"{name}.csv") for name in PRIOR_KEYS}


def join_original_priors(df: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = df.copy()
    for name, cols in PRIOR_KEYS.items():
        out = out.merge(tables[name], on=cols, how="left")
    return out


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = FEATURE_COLS + EXTRA + [c for c in df.columns if c.startswith("orig_")]
    return df[cols].copy()


def build_features(df: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Raw competition rows -> model frame (categoricals still as strings)."""
    return model_frame(join_original_priors(add_basic_features(df), tables))


def as_lgb_frame(X: pd.DataFrame, categories: dict[str, list[str]], is_original: int | None = None) -> pd.DataFrame:
    """Categoricals with the exact category order used in training (LightGBM / XGBoost)."""
    out = X.copy()
    for c in CAT_COLS:
        out[c] = pd.Categorical(out[c].astype(str), categories=categories[c])
    if is_original is not None:
        out["is_original"] = is_original
    return out


def as_cat_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Categoricals as strings (CatBoost)."""
    out = X.copy()
    for c in CAT_COLS:
        out[c] = out[c].astype(str)
    return out


def load_json(path: Path):
    return json.loads(Path(path).read_text())
