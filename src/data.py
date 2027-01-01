from __future__ import annotations

import pandas as pd

from src.paths import CAT_COLS, FEATURE_COLS, ORIGINAL, TARGET, TEST, TRAIN


def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN)


def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST)


def load_original() -> pd.DataFrame:
    df = pd.read_csv(ORIGINAL)
    keep = [c for c in FEATURE_COLS + [TARGET] if c in df.columns]
    out = df[keep].copy()
    out["person_capacity"] = out["person_capacity"].astype(int)
    out["cleanliness_rating"] = out["cleanliness_rating"].astype(int)
    out["guest_satisfaction_overall"] = out["guest_satisfaction_overall"].astype(int)
    out["bedrooms"] = out["bedrooms"].astype(int)
    out["host_is_superhost"] = out["host_is_superhost"].astype(int)
    out["multi"] = out["multi"].astype(int)
    out["biz"] = out["biz"].astype(int)
    return out


def encode_categoricals(df: pd.DataFrame, categories: dict[str, list] | None = None):
    out = df.copy()
    cats = {}
    for col in CAT_COLS:
        if categories is None:
            values = sorted(out[col].astype(str).unique())
        else:
            values = categories[col]
        cats[col] = values
        out[col] = pd.Categorical(out[col].astype(str), categories=values)
    return out, cats
