"""New levers from public best practice (January 2, second round).

Every new column is scored against the v12 base stack (exp_final_candidate.matrix,
nested ridge alpha 10000, CV 100.844): its own CV and v12 + column.

Ideas (sources: NVIDIA / Deotte Playground write-ups, TabArena):
- ratio target: predict price / original prior, multiply back (Deotte "ratio" target)
- XGBoost and CatBoost with original rows (only LightGBM had them)
- diverse non-GBDT members: ExtraTrees, per-city KNN
- level-2 alternatives to ridge: hill climbing, LightGBM stacker

Usage: python -m src.exp_levers <experiment> [...]
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

from src.cv import N_SPLITS, frozen_folds
from src.exp_final_candidate import matrix
from src.exp_next import (
    LGB_GAMMA, base_frames_cached, cv_lgb, load, log_result, original_frame, save,
)
from src.metrics import rmse
from src.paths import CAT_COLS
from src.stack_lib import nested_ridge, target

_BASE = {}


def base():
    if "m" not in _BASE:
        _BASE["m"] = matrix()
    return _BASE["m"]


def score(name, oof, test, **meta):
    y, folds = target()
    _, A, T = base()
    save(name, oof, test)
    b, _ = nested_ridge(A, T, y, folds)
    s, _ = nested_ridge(np.column_stack([A, oof]), np.column_stack([T, test]), y, folds)
    rec = {"name": name, "single": rmse(y, oof), "v12": rmse(y, b), "v12_col": rmse(y, s)}
    rec.update(meta)
    print(f"{name:30s} single {rec['single']:.4f} | v12 {rec['v12']:.4f} -> +col {rec['v12_col']:.4f}", flush=True)
    log_result(rec)
    return rec


def with_orig(x_tr, x_te, extra):
    xo, yo = original_frame(extra)
    a, b, c = x_tr.copy(), x_te.copy(), xo.copy()
    a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    return a, b, c, yo


# ------------------------------------------------------------ ratio target
def exp_ratio():
    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    a, b, c, yo = with_orig(x_tr, x_te, extra)
    for prior in ("orig_city_room_day_mean", "orig_city_bed_mean"):
        pa, pb, pc = a[prior].to_numpy(), b[prior].to_numpy(), c[prior].to_numpy()
        # gamma has a log link: init_score=log(prior) is the ratio model
        oof = np.zeros(len(y)); test = np.zeros(len(b))
        import lightgbm as lgb
        for f in range(N_SPLITS):
            tr, va = folds != f, folds == f
            X = pd.concat([a.loc[tr], c], ignore_index=True)
            Y = np.r_[y[tr], yo]
            W = np.r_[np.ones(tr.sum()), np.full(len(yo), 0.25)]
            I = np.log(np.r_[pa[tr], pc])
            dtr = lgb.Dataset(X, Y, weight=W, init_score=I, categorical_feature=CAT_COLS)
            dva = lgb.Dataset(a.loc[va], y[va], init_score=np.log(pa[va]), categorical_feature=CAT_COLS)
            m = lgb.train(LGB_GAMMA, dtr, 4000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            oof[va] = np.exp(m.predict(a.loc[va], num_iteration=m.best_iteration, raw_score=True)) * pa[va]
            test += np.exp(m.predict(b, num_iteration=m.best_iteration, raw_score=True)) * pb / N_SPLITS
            print(f"  ratio {prior} fold {f} {rmse(y[va], oof[va]):.4f} it {m.best_iteration}", flush=True)
        score(f"lgb_ratio_{prior}", oof, test)


# ------------------------------------------------------------ xgb / cat with original rows
def exp_xgb_orig():
    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    a, b, c, yo = with_orig(x_tr, x_te, extra)
    p = {"objective": "reg:gamma", "eval_metric": "rmse", "learning_rate": 0.03, "max_depth": 8,
         "min_child_weight": 8, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0,
         "tree_method": "hist", "seed": 42, "nthread": 10}
    oof = np.zeros(len(y)); test = np.zeros(len(b))
    dte = xgb.DMatrix(b, enable_categorical=True)
    for f in range(N_SPLITS):
        tr, va = folds != f, folds == f
        X = pd.concat([a.loc[tr], c], ignore_index=True)
        W = np.r_[np.ones(tr.sum()), np.full(len(yo), 0.25)]
        dtr = xgb.DMatrix(X, np.r_[y[tr], yo], weight=W, enable_categorical=True)
        dva = xgb.DMatrix(a.loc[va], y[va], enable_categorical=True)
        m = xgb.train(p, dtr, 6000, evals=[(dva, "va")], early_stopping_rounds=150, verbose_eval=False)
        it = (0, m.best_iteration + 1)
        oof[va] = np.clip(m.predict(dva, iteration_range=it), 1, None)
        test += np.clip(m.predict(dte, iteration_range=it), 1, None) / N_SPLITS
        print(f"  xgb_orig fold {f} {rmse(y[va], oof[va]):.4f} it {it[1]}", flush=True)
    score("xgb_gamma_orig_w0.25", oof, test)


def exp_cat_orig():
    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    a, b, c, yo = with_orig(x_tr, x_te, extra)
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
        m.fit(Pool(X, np.r_[y[tr], yo], weight=W, cat_features=CAT_COLS),
              eval_set=Pool(a.loc[va], y[va], cat_features=CAT_COLS), use_best_model=True)
        oof[va] = np.clip(m.predict(a.loc[va]), 1, None)
        test += np.clip(m.predict(b), 1, None) / N_SPLITS
        print(f"  cat_orig fold {f} {rmse(y[va], oof[va]):.4f} it {m.get_best_iteration()}", flush=True)
    score("cat_tweedie_orig_w0.25", oof, test)


# ------------------------------------------------------------ non-GBDT diversity
def _numeric(x):
    x = x.copy()
    for col in CAT_COLS:
        x[col] = x[col].cat.codes
    return x.fillna(0).to_numpy(float)


def exp_extratrees():
    from sklearn.ensemble import ExtraTreesRegressor
    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    A, B = _numeric(x_tr), _numeric(x_te)
    oof = np.zeros(len(y)); test = np.zeros(len(B))
    for f in range(N_SPLITS):
        tr, va = folds != f, folds == f
        m = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5, n_jobs=10, random_state=42)
        m.fit(A[tr], y[tr])
        oof[va] = m.predict(A[va]); test += m.predict(B) / N_SPLITS
        print(f"  et fold {f} {rmse(y[va], oof[va]):.4f}", flush=True)
    score("extratrees_l20", oof, test)


def exp_knn():
    """Per-city KNN on standardised location + listing features, log-price mean with smearing."""
    from sklearn.neighbors import KNeighborsRegressor
    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    cols = ["lng", "lat", "person_capacity", "bedrooms", "is_entire", "is_weekend", "dist", "metro_dist",
            "attr_index_norm", "rest_index_norm", "guest_satisfaction_overall"]
    wts = np.array([4, 4, 2, 2, 3, 1, 1, 1, 1, 1, 0.5])
    city_tr, city_te = x_tr["city"].cat.codes.to_numpy(), x_te["city"].cat.codes.to_numpy()
    A, B = x_tr[cols].to_numpy(float), x_te[cols].to_numpy(float)
    ly = np.log(y)
    for k in (50,):
        oof = np.zeros(len(y)); test = np.zeros(len(B))
        for f in range(N_SPLITS):
            tr, va = folds != f, folds == f
            for cc in np.unique(city_tr):
                it, iv, ie = tr & (city_tr == cc), va & (city_tr == cc), city_te == cc
                mu, sd = A[it].mean(0), A[it].std(0) + 1e-9
                Z = lambda M: (M - mu) / sd * wts
                m = KNeighborsRegressor(n_neighbors=k, weights="distance", n_jobs=10).fit(Z(A[it]), ly[it])
                smear = np.mean(np.exp(ly[it] - m.predict(Z(A[it]))))  # in-sample smear (approx)
                smear = min(smear, 1.3)
                oof[iv] = np.exp(m.predict(Z(A[iv])))
                test[ie] += np.exp(m.predict(Z(B[ie]))) / N_SPLITS
            # rescale fold by train-mean ratio instead of in-sample smear
            print(f"  knn{k} fold {f} {rmse(y[va], oof[va]):.4f}", flush=True)
        # global calibration of the log-mean bias, fitted per fold on train rows
        score(f"knn{k}_city", oof, test)


# ------------------------------------------------------------ level-2 alternatives
def exp_hill():
    """Hill climbing (greedy forward selection with replacement) vs ridge, nested."""
    y, folds = target()
    names, A, T = base()
    out = np.zeros(len(y))
    for k in range(5):
        tr, va = folds != k, folds == k
        Atr, ytr = A[tr], y[tr]
        cur = np.zeros(tr.sum()); cnt = 0; w = np.zeros(A.shape[1])
        for step in range(60):
            best, bj = None, -1
            for j in range(A.shape[1]):
                s = rmse(ytr, (cur * cnt + Atr[:, j]) / (cnt + 1))
                if best is None or s < best:
                    best, bj = s, j
            if cnt and best >= rmse(ytr, cur) - 1e-5:
                break
            cur = (cur * cnt + Atr[:, bj]) / (cnt + 1); cnt += 1; w[bj] += 1
        out[va] = A[va] @ (w / w.sum())
        print(f"  hill outer {k}: {cnt} picks, fold {rmse(y[va], out[va]):.4f}", flush=True)
    print(f"hill climbing nested {rmse(y, out):.4f}", flush=True)
    log_result({"name": "hill_climb_v12", "nested": rmse(y, out)})


def exp_lgb_l2():
    """LightGBM level-2 on (ridge OOF anchor + raw features), nested: learns where ridge is off."""
    import lightgbm as lgb
    y, folds = target()
    names, A, T = base()
    x_tr, x_te, extra, _ = base_frames_cached()
    # inner-nested ridge anchor: for each outer fold, ridge fitted on other folds only
    anc, anc_t = nested_ridge(A, T, y, folds)
    X = x_tr.copy(); X["anchor"] = anc
    Xt = x_te.copy(); Xt["anchor"] = anc_t
    p = dict(LGB_GAMMA, learning_rate=0.02, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.7)
    oof = np.zeros(len(y)); test = np.zeros(len(Xt))
    for f in range(N_SPLITS):
        tr, va = folds != f, folds == f
        dtr = lgb.Dataset(X.loc[tr], y[tr], init_score=np.log(anc[tr]), categorical_feature=CAT_COLS)
        dva = lgb.Dataset(X.loc[va], y[va], init_score=np.log(anc[va]), categorical_feature=CAT_COLS)
        m = lgb.train(p, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = np.exp(m.predict(X.loc[va], num_iteration=m.best_iteration, raw_score=True)) * anc[va]
        test += np.exp(m.predict(Xt, num_iteration=m.best_iteration, raw_score=True)) * anc_t / N_SPLITS
        print(f"  l2 fold {f} {rmse(y[va], oof[va]):.4f} (anchor {rmse(y[va], anc[va]):.4f}) it {m.best_iteration}", flush=True)
    print(f"lgb level-2 over ridge: {rmse(y, anc):.4f} -> {rmse(y, oof):.4f}", flush=True)
    log_result({"name": "lgb_l2_v12", "anchor": rmse(y, anc), "l2": rmse(y, oof)})
    save("lgb_l2_v12", oof, test)


EXPERIMENTS = {
    "ratio": exp_ratio, "xgb_orig": exp_xgb_orig, "cat_orig": exp_cat_orig,
    "et": exp_extratrees, "knn": exp_knn, "hill": exp_hill, "l2": exp_lgb_l2,
}

if __name__ == "__main__":
    for key in sys.argv[1:]:
        print(f"==== {key}", flush=True)
        t0 = time.time()
        EXPERIMENTS[key]()
        print(f"==== {key} done in {time.time() - t0:.0f}s", flush=True)
