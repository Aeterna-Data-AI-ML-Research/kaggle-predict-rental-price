"""Screen public-notebook ideas on the frozen 5-fold CV.

Only techniques that improve OOF RMSE are candidates for the public notebook.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.cv import N_SPLITS, SEED, frozen_folds
from src.data import encode_categoricals, load_original, load_test, load_train
from src.features import add_basic_features, join_original_priors, model_frame, original_priors
from src.metrics import rmse
from src.paths import CAT_COLS, ID_COL, LOGS, OOF, TARGET

LGB_L2 = {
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
LGB_GAMMA = {**LGB_L2, "objective": "gamma", "metric": "rmse"}
LGB_TWEEDIE = {**LGB_L2, "objective": "tweedie", "tweedie_variance_power": 1.5, "metric": "rmse"}


def haversine_km(lat, lng, center):
    c_lat, c_lng = np.radians(center[0]), np.radians(center[1])
    phi, lam = np.radians(lat), np.radians(lng)
    h = np.sin((phi - c_lat) / 2.0) ** 2 + np.cos(phi) * np.cos(c_lat) * np.sin((lam - c_lng) / 2.0) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def add_forensic_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leak-free geometry and metro-pin features from public notebooks."""
    both = pd.concat(
        [train.assign(_split="train"), test.assign(_split="test")],
        ignore_index=True,
    )
    all_df = both.copy()

    centers = {}
    for city, grp in all_df.groupby("city", sort=False):
        u = grp[["lat", "lng", "dist"]].drop_duplicates()
        la_u, ln_u, d_u = u["lat"].to_numpy(), u["lng"].to_numpy(), u["dist"].to_numpy()
        res = least_squares(
            lambda p, la=la_u, ln=ln_u, d=d_u: haversine_km(la, ln, p) - d,
            [np.median(la_u), np.median(ln_u)],
            loss="soft_l1",
            f_scale=0.002,
            max_nfev=150,
        )
        centers[city] = res.x

    north = np.zeros(len(all_df))
    east = np.zeros(len(all_df))
    hav = np.zeros(len(all_df))
    for city, grp in all_df.groupby("city", sort=False):
        clat, clng = centers[city]
        idx = grp.index.to_numpy()
        la, ln = grp["lat"].to_numpy(), grp["lng"].to_numpy()
        north[idx] = (la - clat) * 111.2
        east[idx] = (ln - clng) * 111.2 * np.cos(np.radians(clat))
        hav[idx] = haversine_km(la, ln, (clat, clng))
    all_df["north_km"] = north
    all_df["east_km"] = east
    all_df["hav_dist"] = hav
    all_df["dist_hav_gap_m"] = (hav - all_df["dist"].to_numpy()) * 1000.0
    all_df["bearing"] = np.arctan2(east, north)

    pin = ["city", "lat", "lng"]
    g_pin = all_df.groupby(pin, sort=False)["metro_dist"]
    all_df["pin_count_log"] = np.log1p(g_pin.transform("size").to_numpy())
    p_med = g_pin.transform("median").to_numpy()
    p_max = g_pin.transform("max").to_numpy()
    p_min = g_pin.transform("min").to_numpy()
    all_df["pin_metro_med"] = p_med
    all_df["pin_metro_spread"] = p_max - p_min
    all_df["metro_minus_pin_med"] = all_df["metro_dist"].to_numpy() - p_med
    all_df["metro_over_bound"] = ((p_max - p_min) > 0.145).astype(np.float32)
    all_df["metro_end3"] = (np.rint(all_df["metro_dist"] * 1000).astype(np.int64) % 1000).astype(np.int32)

    all_df["capacity_per_bedroom"] = all_df["person_capacity"] / all_df["bedrooms"].clip(lower=1)
    all_df["beds_x_cap"] = all_df["bedrooms"] * all_df["person_capacity"]
    all_df["attr_rest_ratio"] = all_df["attr_index_norm"] / all_df["rest_index_norm"].clip(lower=1e-6)

    for col in ("lat", "lng", "dist", "metro_dist", "attr_index_norm", "rest_index_norm"):
        gc = all_df.groupby("city", sort=False)[col]
        std = gc.transform("std").clip(lower=1e-6)
        all_df[f"{col}_city_z"] = (all_df[col] - gc.transform("mean")) / std
        all_df[f"{col}_city_rank"] = gc.rank(pct=True)
        vc = all_df[col].value_counts()
        all_df[f"{col}_freq"] = np.log1p(all_df[col].map(vc).to_numpy(dtype=np.float64))

    feat_cols = [
        "north_km",
        "east_km",
        "hav_dist",
        "dist_hav_gap_m",
        "bearing",
        "pin_count_log",
        "pin_metro_med",
        "pin_metro_spread",
        "metro_minus_pin_med",
        "metro_over_bound",
        "metro_end3",
        "capacity_per_bedroom",
        "beds_x_cap",
        "attr_rest_ratio",
    ]
    for col in ("lat", "lng", "dist", "metro_dist", "attr_index_norm", "rest_index_norm"):
        feat_cols += [f"{col}_city_z", f"{col}_city_rank", f"{col}_freq"]

    train_out = train.copy()
    test_out = test.copy()
    train_part = all_df.loc[all_df["_split"] == "train", feat_cols].reset_index(drop=True)
    test_part = all_df.loc[all_df["_split"] == "test", feat_cols].reset_index(drop=True)
    for c in feat_cols:
        train_out[c] = train_part[c].to_numpy()
        test_out[c] = test_part[c].to_numpy()
    return train_out, test_out


GEO_COLS = ["north_km", "east_km", "hav_dist", "dist_hav_gap_m", "bearing"]
METRO_COLS = [
    "pin_count_log",
    "pin_metro_med",
    "pin_metro_spread",
    "metro_minus_pin_med",
    "metro_over_bound",
    "metro_end3",
]
RATIO_COLS = ["capacity_per_bedroom", "beds_x_cap", "attr_rest_ratio"]
CITY_COLS = []
for col in ("lat", "lng", "dist", "metro_dist", "attr_index_norm", "rest_index_norm"):
    CITY_COLS += [f"{col}_city_z", f"{col}_city_rank", f"{col}_freq"]


def prepare_base():
    train = add_basic_features(load_train())
    test = add_basic_features(load_test())
    tables = original_priors(load_original())
    train = join_original_priors(train, tables)
    test = join_original_priors(test, tables)
    train, test = add_forensic_features(train, test)
    return train, test


def feature_matrix(df: pd.DataFrame, extra: list[str], cats: dict | None):
    orig_cols = [c for c in df.columns if c.startswith("orig_")]
    X = model_frame(df, extra_num=orig_cols + extra)
    X, cats = encode_categoricals(X, cats)
    return X, cats


def fit_lgb(X, y, folds, params, extra_name, clip_q=None):
    oof = np.zeros(len(y))
    for fold in range(N_SPLITS):
        tr = np.flatnonzero(folds != fold)
        va = np.flatnonzero(folds == fold)
        y_tr = y[tr].copy()
        if clip_q is not None:
            cap = np.quantile(y_tr, clip_q)
            y_tr = np.clip(y_tr, None, cap)
        dtr = lgb.Dataset(X.iloc[tr], label=y_tr, categorical_feature=CAT_COLS, free_raw_data=False)
        dva = lgb.Dataset(X.iloc[va], label=y[va], categorical_feature=CAT_COLS, free_raw_data=False)
        model = lgb.train(
            params,
            dtr,
            num_boost_round=4000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        oof[va] = np.clip(model.predict(X.iloc[va], num_iteration=model.best_iteration), 1.0, None)
        print(f"  {extra_name} fold {fold}: {rmse(y[va], oof[va]):.5f} iter {model.best_iteration}", flush=True)
    score = rmse(y, oof)
    print(f"{extra_name} OOF {score:.5f}", flush=True)
    return oof, score


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    OOF.mkdir(parents=True, exist_ok=True)
    train, test = prepare_base()
    y = train[TARGET].to_numpy()
    folds = frozen_folds(len(train))
    _, cats = feature_matrix(train, [], None)

    experiments = [
        ("l2_base", LGB_L2, [], None),
        ("gamma_base", LGB_GAMMA, [], None),
        ("tweedie_base", LGB_TWEEDIE, [], None),
        ("gamma_geo", LGB_GAMMA, GEO_COLS, None),
        ("gamma_metro", LGB_GAMMA, METRO_COLS, None),
        ("gamma_ratio", LGB_GAMMA, RATIO_COLS, None),
        ("gamma_city", LGB_GAMMA, CITY_COLS, None),
        ("gamma_geo_metro_ratio", LGB_GAMMA, GEO_COLS + METRO_COLS + RATIO_COLS, None),
        ("gamma_clip999", LGB_GAMMA, [], 0.999),
        ("l2_clip999", LGB_L2, [], 0.999),
    ]

    results = []
    oofs = {}
    for name, params, extra, clip_q in experiments:
        print(f"\n===== {name} extra={len(extra)} clip={clip_q} =====", flush=True)
        X, _ = feature_matrix(train, extra, cats)
        oof, score = fit_lgb(X, y, folds, params, name, clip_q=clip_q)
        oofs[name] = oof
        results.append({"name": name, "cv_rmse": score, "n_extra": len(extra), "clip_q": clip_q})
        pd.DataFrame({ID_COL: train[ID_COL], "pred": oof, TARGET: y}).to_csv(OOF / f"{name}_oof.csv", index=False)

    # Combine the best two OOFs if both exist.
    ranked = sorted(results, key=lambda r: r["cv_rmse"])
    if len(ranked) >= 2:
        a, b = ranked[0]["name"], ranked[1]["name"]
        best = (1e9, 0.5)
        for w in np.linspace(0, 1, 21):
            pred = w * oofs[a] + (1 - w) * oofs[b]
            score = rmse(y, pred)
            if score < best[0]:
                best = (score, float(w))
        results.append(
            {
                "name": f"blend_{a}_{b}",
                "cv_rmse": best[0],
                "weight_first": best[1],
                "members": [a, b],
            }
        )
        print(f"best pair blend {a}/{b} {best}", flush=True)

    out = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
        "ranked": sorted(results, key=lambda r: r["cv_rmse"]),
    }
    (LOGS / "exp_public_ideas.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["ranked"], indent=2), flush=True)


if __name__ == "__main__":
    main()
