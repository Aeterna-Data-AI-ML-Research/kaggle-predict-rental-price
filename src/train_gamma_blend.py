"""5-fold Gamma/Tweedie GBDT blend on the frozen folds.

Keeps only the loss change that already beat the current L2 blend on LightGBM.
Feature extras from public notebooks did not beat gamma_base, so they stay out.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

from src.baseline_lgb import prepare
from src.cv import N_SPLITS, SEED, frozen_folds
from src.metrics import rmse
from src.paths import CAT_COLS, ID_COL, LOGS, OOF, SUBMISSIONS, TARGET

LGB_GAMMA = {
    "objective": "gamma",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
    "seed": SEED,
    "n_jobs": -1,
}
XGB_GAMMA = {
    "objective": "reg:gamma",
    "eval_metric": "rmse",
    "learning_rate": 0.03,
    "max_depth": 8,
    "min_child_weight": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 2.0,
    "tree_method": "hist",
    "enable_categorical": True,
    "seed": SEED,
    "nthread": -1,
}


def _dirs() -> None:
    for p in (OOF, SUBMISSIONS, LOGS):
        p.mkdir(parents=True, exist_ok=True)


def save_preds(name, train_ids, test_ids, folds, y, oof, test_pred) -> float:
    cv = rmse(y, oof)
    pd.DataFrame({ID_COL: train_ids, "fold": folds, "pred": oof, TARGET: y}).to_csv(
        OOF / f"{name}_oof.csv", index=False
    )
    pd.DataFrame({ID_COL: test_ids, "pred": test_pred}).to_csv(OOF / f"{name}_test.csv", index=False)
    print(f"{name} OOF RMSE {cv:.5f}", flush=True)
    return cv


def train_lgb(x_train, x_test, y, folds, train_ids, test_ids):
    oof = np.zeros(len(y))
    test_pred = np.zeros(len(x_test))
    for fold in range(N_SPLITS):
        tr, va = folds != fold, folds == fold
        dtr = lgb.Dataset(x_train.loc[tr], y[tr], categorical_feature=CAT_COLS, free_raw_data=False)
        dva = lgb.Dataset(x_train.loc[va], y[va], categorical_feature=CAT_COLS, free_raw_data=False)
        model = lgb.train(
            LGB_GAMMA,
            dtr,
            num_boost_round=4000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        oof[va] = np.clip(model.predict(x_train.loc[va], num_iteration=model.best_iteration), 1.0, None)
        test_pred += np.clip(model.predict(x_test, num_iteration=model.best_iteration), 1.0, None) / N_SPLITS
        print(f"lgb_gamma fold {fold} {rmse(y[va], oof[va]):.5f} iter {model.best_iteration}", flush=True)
    return save_preds("lgb_gamma", train_ids, test_ids, folds, y, oof, test_pred), oof, test_pred


def train_xgb(x_train, x_test, y, folds, train_ids, test_ids):
    oof = np.zeros(len(y))
    test_pred = np.zeros(len(x_test))
    dte = xgb.DMatrix(x_test, enable_categorical=True)
    for fold in range(N_SPLITS):
        tr, va = folds != fold, folds == fold
        dtr = xgb.DMatrix(x_train.loc[tr], label=y[tr], enable_categorical=True)
        dva = xgb.DMatrix(x_train.loc[va], label=y[va], enable_categorical=True)
        model = xgb.train(
            XGB_GAMMA,
            dtr,
            num_boost_round=5000,
            evals=[(dva, "valid")],
            early_stopping_rounds=150,
            verbose_eval=False,
        )
        oof[va] = np.clip(model.predict(dva, iteration_range=(0, model.best_iteration + 1)), 1.0, None)
        test_pred += np.clip(model.predict(dte, iteration_range=(0, model.best_iteration + 1)), 1.0, None) / N_SPLITS
        print(f"xgb_gamma fold {fold} {rmse(y[va], oof[va]):.5f} iter {model.best_iteration}", flush=True)
    return save_preds("xgb_gamma", train_ids, test_ids, folds, y, oof, test_pred), oof, test_pred


def train_cat(x_train, x_test, y, folds, train_ids, test_ids, loss: str, name: str):
    x_cb = x_train.copy()
    x_te = x_test.copy()
    for c in CAT_COLS:
        x_cb[c] = x_cb[c].astype(str)
        x_te[c] = x_te[c].astype(str)
    oof = np.zeros(len(y))
    test_pred = np.zeros(len(x_test))
    for fold in range(N_SPLITS):
        tr, va = folds != fold, folds == fold
        model = CatBoostRegressor(
            loss_function=loss,
            iterations=2500,
            learning_rate=0.05,
            depth=8,
            l2_leaf_reg=3,
            random_seed=SEED,
            od_type="Iter",
            od_wait=80,
            verbose=False,
        )
        model.fit(
            Pool(x_cb.loc[tr], y[tr], cat_features=CAT_COLS),
            eval_set=Pool(x_cb.loc[va], y[va], cat_features=CAT_COLS),
            use_best_model=True,
        )
        oof[va] = np.clip(model.predict(x_cb.loc[va]), 1.0, None)
        test_pred += np.clip(model.predict(x_te), 1.0, None) / N_SPLITS
        print(f"{name} fold {fold} {rmse(y[va], oof[va]):.5f} iter {model.get_best_iteration()}", flush=True)
    return save_preds(name, train_ids, test_ids, folds, y, oof, test_pred), oof, test_pred


def blend(y, oofs: dict[str, np.ndarray], tests: dict[str, np.ndarray]):
    names = list(oofs)
    best = (1e9, None)
    grid = np.linspace(0.0, 1.0, 11)
    if len(names) == 3:
        a, b, c = names
        for wa in grid:
            for wb in grid:
                wc = 1.0 - wa - wb
                if wc < -1e-9:
                    continue
                wc = max(wc, 0.0)
                pred = wa * oofs[a] + wb * oofs[b] + wc * oofs[c]
                score = rmse(y, pred)
                if score < best[0]:
                    best = (score, {a: float(wa), b: float(wb), c: float(wc)})
    else:
        raise ValueError(names)
    weights = best[1]
    oof = sum(weights[n] * oofs[n] for n in names)
    test_pred = sum(weights[n] * tests[n] for n in names)
    return best[0], weights, oof, test_pred


def main() -> None:
    _dirs()
    x_train, x_test, extra, y, train_ids, test_ids = prepare(True)
    folds = frozen_folds(len(x_train))
    results = {}
    oofs, tests = {}, {}

    cv, oof, te = train_lgb(x_train, x_test, y, folds, train_ids, test_ids)
    results["lgb_gamma"] = cv
    oofs["lgb_gamma"], tests["lgb_gamma"] = oof, te

    cv, oof, te = train_xgb(x_train, x_test, y, folds, train_ids, test_ids)
    results["xgb_gamma"] = cv
    oofs["xgb_gamma"], tests["xgb_gamma"] = oof, te

    cv, oof, te = train_cat(x_train, x_test, y, folds, train_ids, test_ids, "RMSE", "cat_rmse")
    results["cat_rmse"] = cv
    oofs["cat_rmse"], tests["cat_rmse"] = oof, te

    cv, oof, te = train_cat(
        x_train, x_test, y, folds, train_ids, test_ids, "Tweedie:variance_power=1.9", "cat_tweedie"
    )
    results["cat_tweedie"] = cv
    oofs["cat_tweedie"], tests["cat_tweedie"] = oof, te

    cat_name = "cat_tweedie" if results["cat_tweedie"] <= results["cat_rmse"] else "cat_rmse"
    members = {"lgb_gamma": oofs["lgb_gamma"], "xgb_gamma": oofs["xgb_gamma"], cat_name: oofs[cat_name]}
    member_tests = {"lgb_gamma": tests["lgb_gamma"], "xgb_gamma": tests["xgb_gamma"], cat_name: tests[cat_name]}
    blend_cv, weights, blend_oof, blend_test = blend(y, members, member_tests)
    results["blend"] = blend_cv
    results["blend_weights"] = weights
    results["cat_member"] = cat_name
    print(f"blend {blend_cv:.5f} weights {weights} cat={cat_name}", flush=True)

    pd.DataFrame({ID_COL: test_ids, TARGET: blend_test}).to_csv(SUBMISSIONS / "gamma_blend.csv", index=False)
    pd.DataFrame({ID_COL: train_ids, "pred": blend_oof, TARGET: y}).to_csv(OOF / "gamma_blend_oof.csv", index=False)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
        "n_features": int(x_train.shape[1]),
        "extra_original_cols": extra,
        "baseline_notebook_cv": 102.68219,
    }
    (LOGS / "gamma_blend.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
