"""More diverse level-1 models for the ours-only stack.

- anchor: LightGBM trained on the original listings ONLY (no competition rows),
  predicting competition rows; the stack rescales it. It cannot see any
  competition label, so it is leak-free by construction. Idea: monya1's
  original-only anchor models. Code written from scratch.
- tweedie: Tweedie LightGBM with original rows at other powers (1.45, 1.7).
- xgb_raw_rows: XGBoost depth 7 on raw columns only (no priors), with original
  rows (weight 0.3). Idea: Abishek Sridharan's xgb_num_real.
Usage: python -m src.exp_bank4 anchor tweedie xgb_raw_rows
"""
from __future__ import annotations

import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.cv import N_SPLITS, frozen_folds
from src.exp_next import LGB_GAMMA, base_frames_cached, cv_lgb, original_frame, save
from src.metrics import rmse
from src.paths import CAT_COLS


def frames():
    x_tr, x_te, extra, y = base_frames_cached()
    xo, yo = original_frame(extra)
    return x_tr, x_te, xo, yo, y


def anchor():
    a, b, c, yo, y = frames()
    for name, p in [("anchor_lgb_gamma", LGB_GAMMA),
                    ("anchor_lgb_tw17", dict(LGB_GAMMA, objective="tweedie", tweedie_variance_power=1.7))]:
        t0 = time.time()
        p = dict(p, learning_rate=0.03)
        # rounds by 5-fold CV on the original rows themselves (no competition labels)
        cvr = lgb.cv(p, lgb.Dataset(c, yo, categorical_feature=CAT_COLS), 4000, nfold=5, stratified=False, seed=0,
                     callbacks=[lgb.early_stopping(100, verbose=False)])
        rounds = len(next(iter(cvr.values())))
        m = lgb.train(p, lgb.Dataset(c, yo, categorical_feature=CAT_COLS), rounds)
        oof, test = np.clip(m.predict(a), 1, None), np.clip(m.predict(b), 1, None)
        save(name, oof, test)
        print(f"{name} single {rmse(y, oof):.4f} rounds {rounds} ({time.time() - t0:.0f}s)", flush=True)


def tweedie():
    a, b, c, yo, y = frames()
    a, b, c = a.copy(), b.copy(), c.copy()
    a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    folds = frozen_folds(len(y))
    for pw in (1.45, 1.7):
        name = f"lgb_tw{pw}_rows"
        p = dict(LGB_GAMMA, objective="tweedie", tweedie_variance_power=pw)
        oof, test = cv_lgb(a, y, b, p, folds, c, yo, 0.25, tag=name)
        save(name, oof, test)
        print(f"{name} single {rmse(y, oof):.4f}", flush=True)


RAW = ["dist", "metro_dist", "attr_index_norm", "rest_index_norm", "lng", "lat", "person_capacity", "bedrooms",
       "cleanliness_rating", "guest_satisfaction_overall"]


def xgb_raw_rows():
    a, b, c, yo, y = frames()
    keep = [k for k in a.columns if k in RAW or k in CAT_COLS or not k.startswith("orig_")]
    keep = [k for k in keep if not k.startswith("orig_")]
    a, b, c = a[keep].copy(), b[keep].copy(), c[keep].copy()
    a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    folds = frozen_folds(len(y))
    p = dict(objective="reg:gamma", eta=0.03, max_depth=7, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
             tree_method="hist", enable_categorical=True, max_cat_to_onehot=1, nthread=4, eval_metric="rmse")
    oof, test = np.zeros(len(y)), np.zeros(len(b))
    dte = xgb.DMatrix(b, enable_categorical=True)
    for f in range(N_SPLITS):
        tr, va = folds != f, folds == f
        X = pd.concat([a.loc[tr], c], ignore_index=True)
        W = np.r_[np.ones(tr.sum()), np.full(len(yo), 0.3)]
        dtr = xgb.DMatrix(X, np.r_[y[tr], yo], weight=W, enable_categorical=True)
        dva = xgb.DMatrix(a.loc[va], y[va], enable_categorical=True)
        m = xgb.train(p, dtr, 5000, evals=[(dva, "va")], early_stopping_rounds=150, verbose_eval=False)
        it = (0, m.best_iteration + 1)
        oof[va] = np.clip(m.predict(dva, iteration_range=it), 1, None)
        test += np.clip(m.predict(dte, iteration_range=it), 1, None) / N_SPLITS
        print(f"  xgb_raw fold {f} {rmse(y[va], oof[va]):.4f} it {it[1]}", flush=True)
    save("xgb_gamma_raw_rows", oof, test)
    print(f"xgb_gamma_raw_rows single {rmse(y, oof):.4f}", flush=True)


EXPS = {"anchor": anchor, "tweedie": tweedie, "xgb_raw_rows": xgb_raw_rows}
if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("====", k, flush=True)
        EXPS[k]()
