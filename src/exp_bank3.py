"""Model types our OOF bank lacked (ideas credited; code written from scratch).

- bands: soft price-band classifier. LightGBM multiclass over K quantile bands
  of price; prediction = sum of band probabilities x band mean price
  (band edges and means from the training part only). Idea: monya1.
- city: city specialists. One Gamma LightGBM per city (+ that city's original
  rows, weight 0.25). Idea: monya1.
- te: cross-fitted target encoding of exact values (coordinates, distances,
  indexes), inner 5-fold inside the training part, then Gamma LightGBM.
  Idea: GenerateRealData / Abishek Sridharan.

All on the frozen KF42 folds, original rows weight 0.25 with is_original flag.
Usage: python -m src.exp_bank3 <exp> [...]
"""
from __future__ import annotations

import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.cv import N_SPLITS, frozen_folds
from src.exp_next import HONEST, LGB_GAMMA, base_frames_cached, cv_lgb, honest_rounds, log_result, original_frame, save
from src.metrics import rmse
from src.paths import CAT_COLS


def frames():
    x_tr, x_te, extra, y = base_frames_cached()
    xo, yo = original_frame(extra)
    a, b, c = x_tr.copy(), x_te.copy(), xo.copy()
    a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    return a, b, c, yo, y


def finish(name, y, oof, test, t0, **meta):
    save(name, oof, test)
    rec = {"name": name, "single": rmse(y, oof), "secs": round(time.time() - t0), **meta}
    log_result(rec)
    print(f"{name:30s} single {rec['single']:.4f} ({rec['secs']}s)", flush=True)


def exp_bands(K=24):
    t0 = time.time()
    a, b, c, yo, y = frames()
    folds = frozen_folds(len(y))
    oof = np.zeros(len(y)); test = np.zeros(len(b))
    p = dict(LGB_GAMMA, objective="multiclass", num_class=K, metric="multi_logloss", learning_rate=0.08,
             num_leaves=31, min_data_in_leaf=80)
    for f in range(N_SPLITS):
        tr, va = folds != f, folds == f
        edges = np.quantile(y[tr], np.linspace(0, 1, K + 1)[1:-1])
        lab = lambda v: np.searchsorted(edges, v, side="right")
        means = np.array([y[tr][lab(y[tr]) == k].mean() for k in range(K)])
        X = pd.concat([a.loc[tr], c], ignore_index=True)
        L = np.r_[lab(y[tr]), lab(yo)]
        W = np.r_[np.ones(tr.sum()), np.full(len(yo), 0.25)]
        m = lgb.train(p, lgb.Dataset(X, L, weight=W, categorical_feature=CAT_COLS), 3000,
                      valid_sets=[lgb.Dataset(a.loc[va], lab(y[va]), categorical_feature=CAT_COLS)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(a.loc[va], num_iteration=m.best_iteration) @ means
        test += m.predict(b, num_iteration=m.best_iteration) @ means / N_SPLITS
        print(f"  bands{K} fold {f} {rmse(y[va], oof[va]):.4f} it {m.best_iteration}", flush=True)
    finish(f"b3_lgb_bands{K}", y, oof, test, t0, K=K)


def exp_city():
    t0 = time.time()
    a, b, c, yo, y = frames()
    folds = frozen_folds(len(y))
    oof = np.zeros(len(y)); test = np.zeros(len(b))
    p = dict(LGB_GAMMA, num_leaves=31, min_data_in_leaf=30)
    for city in a["city"].cat.categories:
        ia, ib, ic = (a["city"] == city).to_numpy(), (b["city"] == city).to_numpy(), (c["city"] == city).to_numpy()
        if ia.sum() == 0:
            continue
        aa, bb, cc = a.loc[ia].reset_index(drop=True), b.loc[ib].reset_index(drop=True), c.loc[ic].reset_index(drop=True)
        o, t = cv_lgb(aa, y[ia], bb, p, folds[ia], cc, yo[ic], 0.25, tag=f"city {city}")
        oof[ia], test[ib] = o, t
        print(f"  city {city}: rows {ia.sum()} rmse {rmse(y[ia], o):.3f}", flush=True)
    finish("b3_lgb_city", y, oof, test, t0)


TE_KEYS = [["lng"], ["lat"], ["lng", "lat"], ["dist"], ["metro_dist"], ["attr_index_norm"],
           ["rest_index_norm"], ["city", "room_type", "bedrooms", "person_capacity"]]


def _te(fit_df, fit_y, use_df, keys, prior, m=20.0):
    k_fit = fit_df[keys].astype(str).agg("|".join, axis=1)
    k_use = use_df[keys].astype(str).agg("|".join, axis=1)
    g = pd.DataFrame({"k": k_fit.to_numpy(), "v": fit_y}).groupby("k")["v"].agg(["sum", "count"])
    enc = (g["sum"] + m * prior) / (g["count"] + m)
    return k_use.map(enc).fillna(prior).to_numpy()


def exp_te():
    t0 = time.time()
    a, b, c, yo, y = frames()
    folds = frozen_folds(len(y))
    ly = np.log(y)
    oof = np.zeros(len(y)); test = np.zeros(len(b))
    rng = np.random.default_rng(42)
    for f in range(N_SPLITS):
        tr, va = np.flatnonzero(folds != f), folds == f
        A_tr, A_va, B_, C_ = a.iloc[tr].copy(), a.loc[va].copy(), b.copy(), c.copy()
        prior = ly[tr].mean()
        inner = rng.integers(0, 5, len(tr))
        for keys in TE_KEYS:
            col = "te_" + "_".join(keys)
            v = np.zeros(len(tr))
            for j in range(5):  # cross-fitted inside the training part
                v[inner == j] = _te(A_tr.iloc[inner != j], ly[tr][inner != j], A_tr.iloc[inner == j], keys, prior)
            A_tr[col] = v
            for D in (A_va, B_, C_):
                D[col] = _te(A_tr, ly[tr], D, keys, prior)
        X = pd.concat([A_tr, C_], ignore_index=True)
        W = np.r_[np.ones(len(tr)), np.full(len(yo), 0.25)]
        if HONEST:
            Yf = np.r_[y[tr], yo]
            r = honest_rounds(LGB_GAMMA, X, Yf, W, 4000, seed=f, n_real=len(tr))
            m = lgb.train(LGB_GAMMA, lgb.Dataset(X, Yf, weight=W, categorical_feature=CAT_COLS), r)
            m.best_iteration = r
        else:
            m = lgb.train(LGB_GAMMA, lgb.Dataset(X, np.r_[y[tr], yo], weight=W, categorical_feature=CAT_COLS), 4000,
                          valid_sets=[lgb.Dataset(A_va, y[va], categorical_feature=CAT_COLS)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = np.clip(m.predict(A_va, num_iteration=m.best_iteration), 1, None)
        test += np.clip(m.predict(B_, num_iteration=m.best_iteration), 1, None) / N_SPLITS
        print(f"  te fold {f} {rmse(y[va], oof[va]):.4f} it {m.best_iteration}", flush=True)
    finish("b3_lgb_te", y, oof, test, t0)


EXPS = {"bands": exp_bands, "bands36": lambda: exp_bands(36), "city": exp_city, "te": exp_te}

if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("====", k, flush=True)
        EXPS[k]()
