"""Retrain the stack's key bank models on another 5-fold split (3-split averaging).

Idea: Abishek Sridharan's 3-split OOF bank (splits 42, 7, 2027). Every row then
has one honest OOF prediction per split; a nested stack is fit per split on that
split's folds, and the three stack OOFs are averaged.

Usage: RENT_SPLIT=7 python -m src.exp_split lgb cat b2 city te
Files are saved as oof/exp/<name>__s<seed>_{oof,test}.npy.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from src.cv import N_SPLITS, SEED, frozen_folds
from src.exp_next import HONEST, LGB_GAMMA, base_frames_cached, cv_lgb, original_frame, save
from src.metrics import rmse
from src.paths import CAT_COLS

assert SEED != 42 or HONEST, "set RENT_SPLIT to a seed other than 42 (or RENT_HONEST=1)"


def with_orig():
    x_tr, x_te, extra, y = base_frames_cached()
    xo, yo = original_frame(extra)
    a, b, c = x_tr.copy(), x_te.copy(), xo.copy()
    a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    return a, b, c, yo, y


def lgb_rows():
    a, b, c, yo, y = with_orig()
    folds = frozen_folds(len(y))
    for w in (0.25, 1.0):
        oof, test = cv_lgb(a, y, b, LGB_GAMMA, folds, c, yo, w, tag=f"s{SEED} w{w}")
        save(f"lgb_gamma_orig_w{w}", oof, test)
        print(f"lgb_gamma_orig_w{w} s{SEED} {rmse(y, oof):.4f}", flush=True)


def cat_rows():
    a, b, c, yo, y = with_orig()
    folds = frozen_folds(len(y))
    for d in (a, b, c):
        for col in CAT_COLS:
            d[col] = d[col].astype(str)
    oof = np.zeros(len(y)); test = np.zeros(len(b))
    for f in range(N_SPLITS):
        tr, va = folds != f, folds == f
        X = pd.concat([a.loc[tr], c], ignore_index=True)
        W = np.r_[np.ones(tr.sum()), np.full(len(yo), 0.25)]
        m = CatBoostRegressor(loss_function="Tweedie:variance_power=1.9", iterations=3000, learning_rate=0.05,
                              depth=8, l2_leaf_reg=3, random_seed=42, od_type="Iter", od_wait=100,
                              verbose=False, thread_count=10)
        if HONEST:  # pick iterations on an 8% inner holdout of competition rows, then refit on the whole part
            n = int(tr.sum()); hold = np.r_[np.random.default_rng(f).random(n) < 0.08, np.zeros(len(yo), bool)]
            Yf = np.r_[y[tr], yo]
            m.fit(Pool(X[~hold], Yf[~hold], weight=W[~hold], cat_features=CAT_COLS),
                  eval_set=Pool(X[hold], Yf[hold], cat_features=CAT_COLS), use_best_model=True)
            it = max(int(m.get_best_iteration() * 1.08), 10)
            m = CatBoostRegressor(loss_function="Tweedie:variance_power=1.9", iterations=it, learning_rate=0.05,
                                  depth=8, l2_leaf_reg=3, random_seed=42, verbose=False, thread_count=10)
            m.fit(Pool(X, Yf, weight=W, cat_features=CAT_COLS))
        else:
            m.fit(Pool(X, np.r_[y[tr], yo], weight=W, cat_features=CAT_COLS),
                  eval_set=Pool(a.loc[va], y[va], cat_features=CAT_COLS), use_best_model=True)
        oof[va] = np.clip(m.predict(a.loc[va]), 1, None)
        test += np.clip(m.predict(b), 1, None) / N_SPLITS
        print(f"  cat s{SEED} fold {f} {rmse(y[va], oof[va]):.4f}", flush=True)
    save("cat_tweedie_orig_w0.25", oof, test)
    print(f"cat_tweedie_orig_w0.25 s{SEED} {rmse(y, oof):.4f}", flush=True)


def b2():
    from src.exp_bank2 import run
    run("b2_lgb_counts", ["counts"])
    run("b2_lgb_place", ["place"])
    run("b2_lgb_all", ["counts", "place", "digits"])


def city():
    from src.exp_bank3 import exp_city
    exp_city()


def te():
    from src.exp_bank3 import exp_te
    exp_te()


EXPS = {"lgb": lgb_rows, "cat": cat_rows, "b2": b2, "city": city, "te": te}

if __name__ == "__main__":
    for k in sys.argv[1:]:
        t0 = time.time()
        print(f"==== {k} split {SEED}", flush=True)
        EXPS[k]()
        print(f"==== {k} done {time.time() - t0:.0f}s", flush=True)
