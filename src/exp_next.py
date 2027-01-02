"""Next-step experiments on the frozen KF42 folds (January 2 plan).

Each model writes oof/exp/<name>_oof.npy and _test.npy, then gets three scores:
its own CV, v9 stack + this column, and nested residual gain over the v9 stack.

Usage: python -m src.exp_next <experiment> [...]
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import lightgbm as lgb
import os

import numpy as np
import pandas as pd

from src.baseline_lgb import prepare
from src.cv import N_SPLITS, frozen_folds
from src.data import encode_categoricals, load_original
from src.features import add_basic_features, join_original_priors, model_frame, original_priors
from src.metrics import rmse
from src.paths import CAT_COLS, LOGS, OOF

EXP = OOF / "exp"
EXP.mkdir(parents=True, exist_ok=True)
LOG = LOGS / "exp_next.json"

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
    "seed": 42,
    "n_jobs": 10,
}


def log_result(rec: dict) -> None:
    data = json.loads(LOG.read_text()) if LOG.exists() else {}
    rec["at"] = datetime.now(timezone.utc).isoformat()
    data[rec["name"]] = rec
    LOG.write_text(json.dumps(data, indent=2))


HONEST = os.environ.get("RENT_HONEST") == "1"  # early stopping on an inner holdout, never on the scored fold


def _split_name(name):
    from src.cv import SEED
    name = f"{name}__h" if HONEST else name
    return name if SEED == 42 else f"{name}__s{SEED}"


def honest_rounds(params, X, Y, W, rounds, seed=0, frac=0.08, cat=None, n_real=None):
    """Rounds picked on an inner holdout of the training part (competition rows only), times 1.08 for the refit."""
    cat = CAT_COLS if cat is None else cat
    n_real = len(Y) if n_real is None else n_real
    hold = np.zeros(len(Y), bool)
    hold[:n_real] = np.random.default_rng(seed).random(n_real) < frac
    m = lgb.train(params, lgb.Dataset(X[~hold], Y[~hold], weight=W[~hold], categorical_feature=cat), rounds,
                  valid_sets=[lgb.Dataset(X[hold], Y[hold], categorical_feature=cat)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return max(int(m.best_iteration * 1.08), 10)


def save(name, oof, test):
    name = _split_name(name)
    np.save(EXP / f"{name}_oof.npy", oof)
    np.save(EXP / f"{name}_test.npy", test)


def load(name):
    return np.load(EXP / f"{name}_oof.npy"), np.load(EXP / f"{name}_test.npy")


def score_and_log(name, oof, test, **meta):
    from src.stack_lib import report

    save(name, oof, test)
    rec = report(name, oof, test)
    rec.update(meta)
    log_result(rec)
    return rec


# ---------------------------------------------------------------- features
def base_frames():
    x_tr, x_te, extra, y, _, _ = prepare(True)
    return x_tr, x_te, extra, y


def original_frame(extra, cap=5600.0):
    """Original listings in the same model frame, with competition-category codes."""
    orig = load_original()
    orig = orig[orig["price"] <= cap].reset_index(drop=True)
    tables = original_priors(load_original())
    o = join_original_priors(add_basic_features(orig), tables)
    x_tr, _, _, _ = base_frames_cached()
    cats = {c: list(x_tr[c].cat.categories) for c in CAT_COLS}
    o, _ = encode_categoricals(o, cats)
    return model_frame(o, extra), o["price"].to_numpy(float)


_CACHE = {}


def base_frames_cached():
    if "b" not in _CACHE:
        _CACHE["b"] = base_frames()
    return _CACHE["b"]


def sefa_feats(x):
    x = x.copy()
    x["beds_x_cap"] = x["bedrooms"] * 10 + x["person_capacity"]
    x["attr_rest_ratio"] = x["attr_index_norm"] / (x["rest_index_norm"] + 1.0)
    return x


# ---------------------------------------------------------------- trainer
def cv_lgb(x_tr, y, x_te, params, folds, extra_x=None, extra_y=None, extra_w=0.5, rounds=4000, tag=""):
    oof = np.zeros(len(y))
    test = np.zeros(len(x_te))
    for f in range(N_SPLITS):
        tr, va = folds != f, folds == f
        X, Y, W = x_tr.loc[tr], y[tr], np.ones(tr.sum())
        if extra_x is not None:
            X = pd.concat([X, extra_x], ignore_index=True)
            Y = np.r_[Y, extra_y]
            W = np.r_[W, np.full(len(extra_y), extra_w)]
        dtr = lgb.Dataset(X, Y, weight=W, categorical_feature=CAT_COLS, free_raw_data=False)
        if HONEST:
            X = X.reset_index(drop=True)
            r = honest_rounds(params, X, Y, W, rounds, seed=f, n_real=int(tr.sum()))
            m = lgb.train(params, dtr, num_boost_round=r)
            m.best_iteration = r
        else:
            dva = lgb.Dataset(x_tr.loc[va], y[va], categorical_feature=CAT_COLS, free_raw_data=False)
            m = lgb.train(
                params, dtr, num_boost_round=rounds, valid_sets=[dva],
                callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
            )
        oof[va] = np.clip(m.predict(x_tr.loc[va], num_iteration=m.best_iteration), 1.0, None)
        test += np.clip(m.predict(x_te, num_iteration=m.best_iteration), 1.0, None) / N_SPLITS
        print(f"  {tag} fold {f} {rmse(y[va], oof[va]):.4f} it {m.best_iteration}", flush=True)
    return oof, test


# ---------------------------------------------------------------- experiments
def exp_orig_rows():
    """Step 1: original listings as extra training rows."""
    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    xo, yo = original_frame(extra)
    variants = []
    # baseline, refit here so every comparison shares code
    variants.append(("lgb_gamma_ref", x_tr, x_te, None, None, 0.0))
    for w in (0.25, 0.5, 1.0):
        a, b, c = x_tr.copy(), x_te.copy(), xo.copy()
        a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
        variants.append((f"lgb_gamma_orig_w{w}", a, b, c, yo, w))
    a, b, c = sefa_feats(x_tr), sefa_feats(x_te), sefa_feats(xo)
    a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    variants.append(("lgb_gamma_orig_w0.5_sefa", a, b, c, yo, 0.5))
    variants.append(("lgb_gamma_sefa_noorig", sefa_feats(x_tr), sefa_feats(x_te), None, None, 0.0))
    for name, a, b, c, yy, w in variants:
        t0 = time.time()
        oof, test = cv_lgb(a, y, b, LGB_GAMMA, folds, c, yy, w, tag=name)
        score_and_log(name, oof, test, weight=w, secs=round(time.time() - t0))


def exp_huber():
    """Huber LightGBM with original rows (Sefa's 'Zenodo Huber')."""
    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    xo, yo = original_frame(extra)
    a, b, c = x_tr.copy(), x_te.copy(), xo.copy()
    a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    for alpha in (60.0, 150.0):
        p = dict(LGB_GAMMA, objective="huber", alpha=alpha, learning_rate=0.05)
        oof, test = cv_lgb(a, y, b, p, folds, c, yo, 0.5, tag=f"huber{alpha}")
        score_and_log(f"lgb_huber{int(alpha)}_orig", oof, test)


def exp_seeds(n_seeds=5):
    """Seed-averaged LightGBM Gamma (feature_fraction/bagging vary by seed)."""
    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    best = json.loads(LOG.read_text()) if LOG.exists() else {}
    use_orig = False
    cand = {k: v for k, v in best.items() if k.startswith("lgb_gamma_orig")}
    ref = best.get("lgb_gamma_ref", {}).get("single", 1e9)
    if cand:
        k, v = min(cand.items(), key=lambda kv: kv[1]["single"])
        use_orig = v["single"] < ref
        w = v.get("weight", 0.5)
        sefa = "sefa" in k
    a, b = (sefa_feats(x_tr), sefa_feats(x_te)) if use_orig and sefa else (x_tr, x_te)
    c = yo = None
    if use_orig:
        xo, yo = original_frame(extra)
        c = sefa_feats(xo) if sefa else xo.copy()
        a, b = a.copy(), b.copy()
        a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    oofs, tests = [], []
    for s in range(n_seeds):
        p = dict(LGB_GAMMA, seed=1000 + s, learning_rate=0.03, feature_fraction=0.7)
        o, t = cv_lgb(a, y, b, p, folds, c, yo, w if use_orig else 0.5, tag=f"seed{s}")
        oofs.append(o)
        tests.append(t)
        print(f"  seed {s} single {rmse(y, o):.4f}  avg so far {rmse(y, np.mean(oofs, 0)):.4f}", flush=True)
    name = "lgb_gamma_seeds" + ("_orig" if use_orig else "")
    score_and_log(name, np.mean(oofs, 0), np.mean(tests, 0), n_seeds=n_seeds, orig=use_orig)


EXPERIMENTS = {"orig": exp_orig_rows, "huber": exp_huber, "seeds": exp_seeds}

if __name__ == "__main__":
    for key in sys.argv[1:]:
        print(f"==== {key}", flush=True)
        EXPERIMENTS[key]()
