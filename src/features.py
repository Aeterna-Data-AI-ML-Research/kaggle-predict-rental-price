from __future__ import annotations

import numpy as np
import pandas as pd

from src.paths import CAT_COLS, FEATURE_COLS


NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]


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
    """Target means from original listings only. Safe to join onto competition rows."""
    keys = {
        "city": ["city"],
        "city_day": ["city", "day_type"],
        "city_room": ["city", "room_type"],
        "city_room_day": ["city", "room_type", "day_type"],
        "city_bed": ["city", "bedrooms"],
    }
    tables = {}
    for name, cols in keys.items():
        g = orig.groupby(cols, dropna=False)["price"].agg(["mean", "median", "count"]).reset_index()
        g = g.rename(
            columns={
                "mean": f"orig_{name}_mean",
                "median": f"orig_{name}_median",
                "count": f"orig_{name}_count",
            }
        )
        tables[name] = g
    return tables


def join_original_priors(df: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = df.copy()
    joins = {
        "city": ["city"],
        "city_day": ["city", "day_type"],
        "city_room": ["city", "room_type"],
        "city_room_day": ["city", "room_type", "day_type"],
        "city_bed": ["city", "bedrooms"],
    }
    for name, cols in joins.items():
        out = out.merge(tables[name], on=cols, how="left")
    return out


def model_frame(df: pd.DataFrame, extra_num: list[str] | None = None) -> pd.DataFrame:
    cols = list(FEATURE_COLS)
    if extra_num:
        cols.extend(extra_num)
    extra_basic = [
        "bedrooms_per_person",
        "dist_plus_metro",
        "attr_rest",
        "rating_gap",
        "is_weekend",
        "is_entire",
        "log_dist",
        "log_metro",
    ]
    for c in extra_basic:
        if c in df.columns and c not in cols:
            cols.append(c)
    return df[cols].copy()
