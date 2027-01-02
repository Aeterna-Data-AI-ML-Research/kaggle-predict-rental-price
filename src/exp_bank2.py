"""Stronger level-1 models for the OOF bank v2 (public, credited ideas).

- place: position in the city (rank percentiles, offsets from the city median)
- counts: how often each raw value appears in train + test
- digits: trailing digits of distances / indexes / coordinates
- refit: rounds chosen on an 8% inner holdout of the training part (never the
  scored fold), then refit on the whole training part, mean of 3 seeds

Baseline: Gamma LightGBM + original rows w 0.25 = 101.971 (early stopping on the
scored fold). Usage: python -m src.exp_bank2 <exp> [...]
"""
from __future__ import annotations

import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.cv import N_SPLITS, frozen_folds
from src.data import load_original, load_test, load_train
from src.exp_next import LGB_GAMMA, base_frames_cached, cv_lgb, log_result, original_frame, save
from src.metrics import rmse
from src.paths import CAT_COLS

NUM = ["dist", "metro_dist", "attr_index_norm", "rest_index_norm", "lng", "lat"]
ALL_RAW = NUM + ["person_capacity", "bedrooms", "cleanliness_rating", "guest_satisfaction_overall"]


def raw_frames():
    tr, te = load_train(), load_test()
    o = load_original()
    o = o[o["price"] <= 5600].reset_index(drop=True)
    return tr, te, o


def extra_features(df, ref, kinds):
    """Features for df; counts use the competition train + test pool `ref`."""
    out = pd.DataFrame(index=df.index)
    if "counts" in kinds:
        for c in ALL_RAW:
            vc = ref[c].round(6).value_counts()
            out[f"cnt_{c}"] = df[c].round(6).map(vc).fillna(0).to_numpy()
        key = ref["lng"].round(6).astype(str) + "_" + ref["lat"].round(6).astype(str)
        vc = key.value_counts()
        out["cnt_lnglat"] = (df["lng"].round(6).astype(str) + "_" + df["lat"].round(6).astype(str)).map(vc).fillna(0).to_numpy()
    if "place" in kinds:
        for c in ["lng", "lat", "dist", "metro_dist", "attr_index_norm", "rest_index_norm"]:
            g = ref.groupby("city")[c]
            med, lo, hi = g.median(), g.quantile(0.01), g.quantile(0.99)
            cm, cl, ch = df["city"].map(med), df["city"].map(lo), df["city"].map(hi)
            out[f"pos_{c}"] = ((df[c] - cl) / (ch - cl + 1e-9)).to_numpy()
            if c in ("lng", "lat"):
                out[f"off_{c}"] = (df[c] - cm).to_numpy()
        out["off_r"] = np.hypot(out["off_lng"] * np.cos(np.radians(df["lat"].to_numpy())), out["off_lat"])
        out["off_ang"] = np.arctan2(out["off_lat"], out["off_lng"])
    if "digits" in kinds:
        for c in NUM:
            txt = df[c].map(lambda x: repr(float(x)))
            nd = txt.map(lambda t: len(t.split(".")[1].rstrip("0")) if "." in t else 0).to_numpy()
            iv = np.round(np.abs(df[c].to_numpy(float)) * 10.0 ** nd).astype(np.int64)
            out[f"ndec_{c}"] = nd
            out[f"d1_{c}"] = iv % 10
            out[f"d2_{c}"] = iv % 100
    return out


def frames(kinds):
    x_tr, x_te, extra, y = base_frames_cached()
    tr, te, o = raw_frames()
    ref = pd.concat([tr, te], ignore_index=True)
    xo, yo = original_frame(extra)
    a = pd.concat([x_tr.reset_index(drop=True), extra_features(tr, ref, kinds)], axis=1)
    b = pd.concat([x_te.reset_index(drop=True), extra_features(te, ref, kinds)], axis=1)
    c = pd.concat([xo.reset_index(drop=True), extra_features(o, ref, kinds)], axis=1)
    a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    return a, b, c, yo, y


def cv_refit(a, y, b, params, folds, c, yo, w=0.25, seeds=(0, 1, 2), tag=""):
    """Rounds from an 8% inner holdout of the training part; refit on all of it."""
    oof = np.zeros(len(y)); test = np.zeros(len(b))
    rng = np.random.default_rng(0)
    for f in range(N_SPLITS):
        tr_idx = np.flatnonzero(folds != f); va = folds == f
        inner = rng.random(len(tr_idx)) < 0.08
        fit_i, hold_i = tr_idx[~inner], tr_idx[inner]
        X = pd.concat([a.iloc[fit_i], c], ignore_index=True)
        W = np.r_[np.ones(len(fit_i)), np.full(len(yo), w)]
        m = lgb.train(params, lgb.Dataset(X, np.r_[y[fit_i], yo], weight=W, categorical_feature=CAT_COLS), 5000,
                      valid_sets=[lgb.Dataset(a.iloc[hold_i], y[hold_i], categorical_feature=CAT_COLS)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        rounds = int(m.best_iteration * 1.08)
        Xf = pd.concat([a.iloc[tr_idx], c], ignore_index=True)
        Wf = np.r_[np.ones(len(tr_idx)), np.full(len(yo), w)]
        for s in seeds:
            p = dict(params, seed=1000 + s)
            mf = lgb.train(p, lgb.Dataset(Xf, np.r_[y[tr_idx], yo], weight=Wf, categorical_feature=CAT_COLS), rounds)
            oof[va] += np.clip(mf.predict(a.loc[va]), 1, None) / len(seeds)
            test += np.clip(mf.predict(b), 1, None) / len(seeds) / N_SPLITS
        print(f"  {tag} fold {f} {rmse(y[va], oof[va]):.4f} rounds {rounds}", flush=True)
    return oof, test


def run(name, kinds, refit=False, params=None):
    t0 = time.time()
    a, b, c, yo, y = frames(kinds)
    folds = frozen_folds(len(y))
    params = params or LGB_GAMMA
    if refit:
        oof, test = cv_refit(a, y, b, params, folds, c, yo, tag=name)
    else:
        oof, test = cv_lgb(a, y, b, params, folds, c, yo, 0.25, tag=name)
    save(name, oof, test)
    rec = {"name": name, "single": rmse(y, oof), "kinds": kinds, "refit": refit, "secs": round(time.time() - t0)}
    log_result(rec)
    print(f"{name:34s} single {rec['single']:.4f}  ({rec['secs']}s)", flush=True)


EXPS = {
    "counts": lambda: run("b2_lgb_counts", ["counts"]),
    "place": lambda: run("b2_lgb_place", ["place"]),
    "digits": lambda: run("b2_lgb_digits", ["digits"]),
    "all": lambda: run("b2_lgb_all", ["counts", "place", "digits"]),
    "refit": lambda: run("b2_lgb_refit", [], refit=True),
    "refit_deep": lambda: run("b2_lgb_refit_deep", [], refit=True,
                              params=dict(LGB_GAMMA, num_leaves=127, learning_rate=0.03, min_data_in_leaf=60)),
    "refit_place": lambda: run("b2_lgb_refit_place", ["place"], refit=True,
                               params=dict(LGB_GAMMA, num_leaves=127, learning_rate=0.03, min_data_in_leaf=60)),
}

if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("====", k, flush=True)
        EXPS[k]()
