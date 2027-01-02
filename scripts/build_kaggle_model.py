"""Train and package the Rental Price Gamma GBDT Kaggle Model.

Same features, parameters and frozen folds as the public notebook. Writes native
model files (no pickle), prior tables, metadata and the model card to
models/kaggle_model/, then reloads everything through predict.py and checks
that the packaged model reproduces the in-memory predictions.

Usage: python scripts/build_kaggle_model.py
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import catboost
import lightgbm
import numpy as np
import pandas as pd
import xgboost
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from scipy.optimize import nnls
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "model_pkg" / "rental_price_gbdt"
OUT = ROOT / "models" / "kaggle_model"
sys.path.insert(0, str(PKG))
from features import CAT_COLS, FEATURE_COLS, as_cat_frame, as_lgb_frame, build_features, original_priors  # noqa: E402

SEED, N_SPLITS, TARGET, ORIG_WEIGHT, ORIG_CAP = 42, 5, "price", 0.25, 5600.0


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    orig = pd.read_csv(ROOT / "external" / "original" / "rental_prices_original.csv")
    orig = orig[[c for c in FEATURE_COLS + [TARGET] if c in orig.columns]].copy()
    orig["bedrooms"] = orig["bedrooms"].astype(int)

    if OUT.exists():
        shutil.rmtree(OUT)
    for d in ["priors", "lgb_gamma", "xgb_gamma", "cat_tweedie", "lgb_gamma_orig"]:
        (OUT / d).mkdir(parents=True)

    tables = original_priors(orig)
    for name, t in tables.items():
        t.to_csv(OUT / "priors" / f"{name}.csv", index=False)
    tables = {name: pd.read_csv(OUT / "priors" / f"{name}.csv") for name in tables}  # use the shipped copy

    X, X_test = build_features(train, tables), build_features(test, tables)
    y = train[TARGET].to_numpy(float)
    categories = {c: sorted(set(X[c].astype(str)) | set(X_test[c].astype(str))) for c in CAT_COLS}
    XL, XLt = as_lgb_frame(X, categories), as_lgb_frame(X_test, categories)
    XC, XCt = as_cat_frame(X), as_cat_frame(X_test)
    orig_rows = orig[orig[TARGET] <= ORIG_CAP].reset_index(drop=True)
    XO = as_lgb_frame(build_features(orig_rows, tables), categories, is_original=1)
    yo = orig_rows[TARGET].to_numpy(float)
    XLf, XLtf = as_lgb_frame(X, categories, 0), as_lgb_frame(X_test, categories, 0)

    fams = ["lgb_gamma", "xgb_gamma", "cat_tweedie", "lgb_gamma_orig"]
    oof = {f: np.zeros(len(y)) for f in fams}
    pred = {f: np.zeros(len(X_test)) for f in fams}
    iters = {f: [] for f in fams}
    folds = np.empty(len(y), dtype=np.int8)
    for k, (tr, va) in enumerate(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(X)):
        folds[va] = k
        m = LGBMRegressor(objective="gamma", n_estimators=4000, learning_rate=0.05, num_leaves=63,
                          min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                          random_state=SEED, n_jobs=-1, verbose=-1)
        m.fit(XL.iloc[tr], y[tr], eval_set=[(XL.iloc[va], y[va])], categorical_feature=CAT_COLS,
              callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
        m.booster_.save_model(str(OUT / "lgb_gamma" / f"fold{k}.txt"), num_iteration=m.best_iteration_)
        oof["lgb_gamma"][va], iters["lgb_gamma"] = m.predict(XL.iloc[va]), iters["lgb_gamma"] + [m.best_iteration_]
        pred["lgb_gamma"] += m.predict(XLt) / N_SPLITS

        m = XGBRegressor(objective="reg:gamma", n_estimators=4000, learning_rate=0.03, max_depth=8,
                         min_child_weight=8, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                         tree_method="hist", enable_categorical=True, random_state=SEED, n_jobs=-1,
                         early_stopping_rounds=150)
        m.fit(XL.iloc[tr], y[tr], eval_set=[(XL.iloc[va], y[va])], verbose=False)
        m.get_booster()[: m.best_iteration + 1].save_model(str(OUT / "xgb_gamma" / f"fold{k}.ubj"))
        oof["xgb_gamma"][va], iters["xgb_gamma"] = m.predict(XL.iloc[va]), iters["xgb_gamma"] + [m.best_iteration + 1]
        pred["xgb_gamma"] += m.predict(XLt) / N_SPLITS

        m = CatBoostRegressor(loss_function="Tweedie:variance_power=1.9", iterations=2500, learning_rate=0.05,
                              depth=8, l2_leaf_reg=3, random_seed=SEED, od_type="Iter", od_wait=80,
                              verbose=False, allow_writing_files=False)
        m.fit(Pool(XC.iloc[tr], y[tr], cat_features=CAT_COLS),
              eval_set=Pool(XC.iloc[va], y[va], cat_features=CAT_COLS), use_best_model=True)
        m.save_model(str(OUT / "cat_tweedie" / f"fold{k}.cbm"))
        oof["cat_tweedie"][va], iters["cat_tweedie"] = m.predict(XC.iloc[va]), iters["cat_tweedie"] + [m.get_best_iteration() + 1]
        pred["cat_tweedie"] += m.predict(XCt) / N_SPLITS

        m = LGBMRegressor(objective="gamma", n_estimators=4000, learning_rate=0.05, num_leaves=63,
                          min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          random_state=SEED, n_jobs=-1, verbose=-1)
        m.fit(pd.concat([XLf.iloc[tr], XO], ignore_index=True), np.r_[y[tr], yo],
              sample_weight=np.r_[np.ones(len(tr)), np.full(len(yo), ORIG_WEIGHT)],
              eval_set=[(XLf.iloc[va], y[va])], categorical_feature=CAT_COLS,
              callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
        m.booster_.save_model(str(OUT / "lgb_gamma_orig" / f"fold{k}.txt"), num_iteration=m.best_iteration_)
        oof["lgb_gamma_orig"][va], iters["lgb_gamma_orig"] = m.predict(XLf.iloc[va]), iters["lgb_gamma_orig"] + [m.best_iteration_]
        pred["lgb_gamma_orig"] += m.predict(XLtf) / N_SPLITS
        print(f"fold {k}: " + " ".join(f"{f} {rmse(y[va], oof[f][va]):.3f}" for f in fams), flush=True)

    for f in fams:
        oof[f], pred[f] = np.clip(oof[f], 1, None), np.clip(pred[f], 1, None)
    # Non-negative blend weights on OOF (no intercept). Chosen on all OOF rows, so the
    # blend CV below is slightly optimistic; the nested figure is reported alongside it.
    Aoof = np.column_stack([oof[f] for f in fams])
    w, _ = nnls(Aoof, y)
    blend = Aoof @ w
    nested = np.zeros(len(y))
    for k in range(N_SPLITS):
        wk, _ = nnls(Aoof[folds != k], y[folds != k])
        nested[folds == k] = Aoof[folds == k] @ wk
    cv = {f: rmse(y, oof[f]) for f in fams}
    cv["blend_in_sample_weights"] = rmse(y, blend)
    cv["blend_nested_weights"] = rmse(y, nested)
    print("CV", json.dumps(cv, indent=1), "weights", dict(zip(fams, w.round(4))), flush=True)

    meta = {
        "name": "Rental Price Gamma GBDT",
        "competition": "playground-predict-rental-price",
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_splits": N_SPLITS,
        "folds": "sklearn KFold(n_splits=5, shuffle=True, random_state=42) over train.csv row order",
        "target": TARGET,
        "metric": "RMSE",
        "categories": categories,
        "feature_columns": list(X.columns),
        "families": {
            "lgb_gamma": "LightGBM, Gamma loss (log link)",
            "xgb_gamma": "XGBoost, reg:gamma",
            "cat_tweedie": "CatBoost, Tweedie variance_power=1.9",
            "lgb_gamma_orig": f"LightGBM Gamma + original listings as extra rows (weight {ORIG_WEIGHT}, price <= {ORIG_CAP:g}, is_original flag)",
        },
        "best_iterations": iters,
        "blend_weights": dict(zip(fams, [float(v) for v in w])),
        "cv_rmse": cv,
        "library_versions": {"lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__,
                             "catboost": catboost.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "post_processing": "predictions floored at 1.0; no other adjustment",
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=1))
    for fname in ["features.py", "predict.py", "README.md", "LICENSE"]:
        src = PKG / fname
        if src.exists():
            shutil.copy(src, OUT / fname)

    # Round trip: load the package exactly as a user would and compare.
    sys.path.insert(0, str(OUT))
    from predict import RentalPriceModel

    model = RentalPriceModel(OUT)
    parts_t = model.predict(test, per_model=True)
    parts_o = model.oof_predict(train, folds, per_model=True)
    for f in fams:
        dt, do = np.abs(parts_t[f] - pred[f]).max(), np.abs(parts_o[f] - oof[f]).max()
        print(f"round trip {f:15s} max |diff| test {dt:.2e} oof {do:.2e}", flush=True)
        assert dt < 1e-3 and do < 1e-3, f  # float32 accumulation order differs slightly
    print(f"packaged blend OOF RMSE {rmse(y, model.oof_predict(train, folds)):.5f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
