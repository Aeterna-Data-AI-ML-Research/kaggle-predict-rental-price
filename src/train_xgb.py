"""5-fold XGBoost on the same frozen folds as the LightGBM baseline."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb

from src.baseline_lgb import prepare
from src.cv import N_SPLITS, SEED, frozen_folds
from src.metrics import rmse
from src.paths import ID_COL, LOGS, OOF, SUBMISSIONS, TARGET


XGB_PARAMS = {
    "objective": "reg:squarederror",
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


def train_cv(use_original: bool, log_target: bool, name: str) -> dict:
    for p in (OOF, SUBMISSIONS, LOGS):
        p.mkdir(parents=True, exist_ok=True)
    x_train, x_test, extra, y, train_ids, test_ids = prepare(use_original)
    folds = frozen_folds(len(x_train))
    oof = np.zeros(len(x_train), dtype=np.float64)
    test_pred = np.zeros(len(x_test), dtype=np.float64)
    fold_scores = []
    y_fit = np.log1p(y) if log_target else y

    for fold in range(N_SPLITS):
        tr = folds != fold
        va = folds == fold
        dtr = xgb.DMatrix(x_train.loc[tr], label=y_fit[tr], enable_categorical=True)
        dva = xgb.DMatrix(x_train.loc[va], label=y_fit[va], enable_categorical=True)
        dte = xgb.DMatrix(x_test, enable_categorical=True)
        model = xgb.train(
            XGB_PARAMS,
            dtr,
            num_boost_round=5000,
            evals=[(dva, "valid")],
            early_stopping_rounds=150,
            verbose_eval=False,
        )
        pred_va = model.predict(dva, iteration_range=(0, model.best_iteration + 1))
        pred_te = model.predict(dte, iteration_range=(0, model.best_iteration + 1))
        if log_target:
            pred_va = np.expm1(pred_va)
            pred_te = np.expm1(pred_te)
        pred_va = np.clip(pred_va, 1.0, None)
        pred_te = np.clip(pred_te, 1.0, None)
        oof[va] = pred_va
        test_pred += pred_te / N_SPLITS
        score = rmse(y[va], pred_va)
        fold_scores.append(score)
        print(f"{name} fold {fold} RMSE {score:.5f} best_iter {model.best_iteration}")
        model.save_model(str(OOF / f"{name}_fold{fold}.json"))

    cv = rmse(y, oof)
    print(f"{name} OOF RMSE {cv:.5f} fold_mean {np.mean(fold_scores):.5f} fold_std {np.std(fold_scores):.5f}")
    pd.DataFrame({ID_COL: train_ids, "fold": folds, "pred": oof, TARGET: y}).to_csv(
        OOF / f"{name}_oof.csv", index=False
    )
    pd.DataFrame({ID_COL: test_ids, "pred": test_pred}).to_csv(OOF / f"{name}_test.csv", index=False)
    sub_path = SUBMISSIONS / f"{name}.csv"
    pd.DataFrame({ID_COL: test_ids, TARGET: test_pred}).to_csv(sub_path, index=False)
    result = {
        "name": name,
        "use_original": use_original,
        "log_target": log_target,
        "cv_rmse": cv,
        "fold_scores": fold_scores,
        "n_features": int(x_train.shape[1]),
        "extra_original_cols": extra,
        "submission": str(sub_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (LOGS / f"{name}.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    results = [
        train_cv(False, False, "xgb_raw"),
        train_cv(True, False, "xgb_orig"),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
