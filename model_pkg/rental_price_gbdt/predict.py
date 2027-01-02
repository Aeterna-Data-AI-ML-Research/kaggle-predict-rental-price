"""Inference for the Rental Price Gamma GBDT model (no training, no pickle).

    import sys; sys.path.insert(0, MODEL_DIR)
    from predict import RentalPriceModel
    model = RentalPriceModel(MODEL_DIR)
    prices = model.predict(test_df)                 # blended price predictions
    parts = model.predict(test_df, per_model=True)  # dict of the four models

Each family has five fold models, trained on KFold(5, shuffle=True,
random_state=42). Test predictions average the five folds; `oof_predict`
reproduces the out-of-fold CV on train.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features import as_cat_frame, as_lgb_frame, build_features, load_json, load_priors

FAMILIES = ["lgb_gamma", "xgb_gamma", "cat_tweedie", "lgb_gamma_orig"]


class RentalPriceModel:
    def __init__(self, model_dir):
        import catboost
        import lightgbm
        import xgboost

        self.dir = Path(model_dir)
        self.meta = load_json(self.dir / "metadata.json")
        self.categories = self.meta["categories"]
        self.weights = self.meta["blend_weights"]
        self.priors = load_priors(self.dir)
        n = self.meta["n_splits"]
        self.models = {
            "lgb_gamma": [lightgbm.Booster(model_file=str(self.dir / "lgb_gamma" / f"fold{k}.txt")) for k in range(n)],
            "lgb_gamma_orig": [lightgbm.Booster(model_file=str(self.dir / "lgb_gamma_orig" / f"fold{k}.txt")) for k in range(n)],
            "xgb_gamma": [],
            "cat_tweedie": [],
        }
        for k in range(n):
            b = xgboost.Booster()
            b.load_model(str(self.dir / "xgb_gamma" / f"fold{k}.ubj"))
            self.models["xgb_gamma"].append(b)
            c = catboost.CatBoostRegressor()
            c.load_model(str(self.dir / "cat_tweedie" / f"fold{k}.cbm"))
            self.models["cat_tweedie"].append(c)

    def _frames(self, df: pd.DataFrame):
        X = build_features(df, self.priors)
        return {
            "lgb_gamma": as_lgb_frame(X, self.categories),
            "xgb_gamma": as_lgb_frame(X, self.categories),
            "lgb_gamma_orig": as_lgb_frame(X, self.categories, is_original=0),
            "cat_tweedie": as_cat_frame(X),
        }

    def _one(self, family: str, k: int, X: pd.DataFrame) -> np.ndarray:
        import xgboost

        m = self.models[family][k]
        if family == "xgb_gamma":
            p = m.predict(xgboost.DMatrix(X, enable_categorical=True))
        else:
            p = m.predict(X)
        return np.clip(np.asarray(p, dtype=np.float64), 1.0, None)

    def predict(self, df: pd.DataFrame, per_model: bool = False):
        frames = self._frames(df)
        n = self.meta["n_splits"]
        parts = {f: np.mean([self._one(f, k, frames[f]) for k in range(n)], axis=0) for f in FAMILIES}
        return parts if per_model else self._blend(parts)

    def oof_predict(self, train_df: pd.DataFrame, folds: np.ndarray, per_model: bool = False):
        """Out-of-fold predictions: fold k's model scores only fold k's rows."""
        frames = self._frames(train_df)
        parts = {f: np.zeros(len(train_df)) for f in FAMILIES}
        for k in range(self.meta["n_splits"]):
            va = folds == k
            for f in FAMILIES:
                parts[f][va] = self._one(f, k, frames[f].loc[va])
        return parts if per_model else self._blend(parts)

    def _blend(self, parts: dict) -> np.ndarray:
        return np.clip(sum(self.weights[f] * parts[f] for f in FAMILIES), 1.0, None)
