"""5-fold LightGBM baseline. Saves OOF, test preds, and a submission."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.cv import N_SPLITS, SEED, frozen_folds
from src.data import encode_categoricals, load_original, load_test, load_train
from src.features import add_basic_features, join_original_priors, model_frame, original_priors
from src.metrics import rmse
from src.paths import CAT_COLS, ID_COL, LOGS, OOF, SUBMISSIONS, TARGET


LGB_PARAMS = {
    "objective": "regression",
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


def _ensure_dirs() -> None:
    for p in (OOF, SUBMISSIONS, LOGS):
        p.mkdir(parents=True, exist_ok=True)


def prepare(use_original: bool):
    train = add_basic_features(load_train())
    test = add_basic_features(load_test())
    extra: list[str] = []
    if use_original:
        tables = original_priors(load_original())
        train = join_original_priors(train, tables)
        test = join_original_priors(test, tables)
        extra = [c for c in train.columns if c.startswith("orig_")]
        extra = [c for c in extra if c in train.columns]
    cats = {c: sorted(set(train[c].astype(str)) | set(test[c].astype(str))) for c in CAT_COLS}
    train, _ = encode_categoricals(train, cats)
    test, _ = encode_categoricals(test, cats)
    x_train = model_frame(train, extra)
    x_test = model_frame(test, extra)
    y = train[TARGET].to_numpy()
    return x_train, x_test, extra, y, train[ID_COL].to_numpy(), test[ID_COL].to_numpy()


def train_cv(use_original: bool, log_target: bool, name: str) -> dict:
    _ensure_dirs()
    x_train, x_test, extra, y, train_ids, test_ids = prepare(use_original)
    folds = frozen_folds(len(x_train))
    oof = np.zeros(len(x_train), dtype=np.float64)
    test_pred = np.zeros(len(x_test), dtype=np.float64)
    fold_scores = []

    y_fit = np.log1p(y) if log_target else y

    for fold in range(N_SPLITS):
        tr = folds != fold
        va = folds == fold
        dtr = lgb.Dataset(x_train.loc[tr], y_fit[tr], categorical_feature=CAT_COLS, free_raw_data=False)
        dva = lgb.Dataset(x_train.loc[va], y_fit[va], categorical_feature=CAT_COLS, free_raw_data=False)
        model = lgb.train(
            LGB_PARAMS,
            dtr,
            num_boost_round=4000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        pred_va = model.predict(x_train.loc[va], num_iteration=model.best_iteration)
        pred_te = model.predict(x_test, num_iteration=model.best_iteration)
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
        model.save_model(str(OOF / f"{name}_fold{fold}.txt"))

    cv = rmse(y, oof)
    print(f"{name} OOF RMSE {cv:.5f} fold_mean {np.mean(fold_scores):.5f} fold_std {np.std(fold_scores):.5f}")

    oof_df = pd.DataFrame({ID_COL: train_ids, "fold": folds, "pred": oof, TARGET: y})
    test_df = pd.DataFrame({ID_COL: test_ids, "pred": test_pred})
    oof_df.to_csv(OOF / f"{name}_oof.csv", index=False)
    test_df.to_csv(OOF / f"{name}_test.csv", index=False)
    sub = pd.DataFrame({ID_COL: test_ids, TARGET: test_pred})
    sub_path = SUBMISSIONS / f"{name}.csv"
    sub.to_csv(sub_path, index=False)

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
        train_cv(use_original=False, log_target=False, name="lgb_raw"),
        train_cv(use_original=False, log_target=True, name="lgb_log"),
        train_cv(use_original=True, log_target=True, name="lgb_log_orig"),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
