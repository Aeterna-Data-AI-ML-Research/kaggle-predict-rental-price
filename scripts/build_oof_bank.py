"""Package our level-1 KF42 OOF / test predictions as a public Kaggle dataset.

Checks before writing:
- alignment: row count, finite values, and (for CSV sources) id order and fold
  ids against the frozen KFold(5, shuffle=True, random_state=42) folds;
- near duplicates (corr > 0.99999 with an earlier column) are dropped;
- nested-stack leak scan: a column that is an exact per-fold linear mix of the
  other columns (residual ~0 inside every fold, but not globally) is refused.
  That is the grd_stack pattern that inflated our stack CV by about 0.37.

Only level-1 models go in. No stacks or blends, no competition rows or labels.

Usage: python scripts/build_oof_bank.py
"""
from __future__ import annotations

import json
import sys
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
OOF, EXP = ROOT / "oof", ROOT / "oof" / "exp"
OUT = ROOT / "kaggle_push" / "oof_bank"

PRI = "raw features + 8 ratios/logs + original-listing price priors"
RAW = "raw features + 8 ratios/logs (no priors)"
ROWS = "original listings added as training rows (price <= 5600, is_original flag)"
BANK = [
    # name, source, family, loss / target, features, note
    ("lgb_gamma", "csv:lgb_gamma", "LightGBM", "Gamma", PRI, ""),
    ("lgb_l2", "csv:lgb_raw", "LightGBM", "squared error", RAW, ""),
    ("lgb_log", "csv:lgb_log", "LightGBM", "squared error on log1p(price), expm1 back", RAW, "no smearing correction"),
    ("lgb_log_priors", "csv:lgb_log_orig", "LightGBM", "squared error on log1p(price), expm1 back", PRI, "no smearing correction"),
    ("xgb_gamma", "csv:xgb_gamma", "XGBoost", "reg:gamma", PRI, ""),
    ("xgb_l2", "csv:xgb_raw", "XGBoost", "squared error", RAW, ""),
    ("xgb_l2_priors", "csv:xgb_orig", "XGBoost", "squared error", PRI, ""),
    ("cat_tweedie", "csv:cat_tweedie", "CatBoost", "Tweedie variance_power=1.9", PRI, ""),
    ("cat_rmse", "csv:cat_rmse", "CatBoost", "RMSE", PRI, ""),
    ("lgb_gamma_rows_w025", "npy:lgb_gamma_orig_w0.25", "LightGBM", "Gamma", PRI, ROWS + ", weight 0.25"),
    ("lgb_gamma_rows_w05", "npy:lgb_gamma_orig_w0.5", "LightGBM", "Gamma", PRI, ROWS + ", weight 0.5"),
    ("lgb_gamma_rows_w1", "npy:lgb_gamma_orig_w1.0", "LightGBM", "Gamma", PRI, ROWS + ", weight 1.0"),
    ("lgb_gamma_rows_w05_sefa", "npy:lgb_gamma_orig_w0.5_sefa", "LightGBM", "Gamma", PRI + " + beds_x_cap, attr_rest_ratio", ROWS + ", weight 0.5"),
    ("lgb_gamma_sefa", "npy:lgb_gamma_sefa_noorig", "LightGBM", "Gamma", PRI + " + beds_x_cap, attr_rest_ratio", ""),
    ("lgb_gamma_rows_seeds5", "npy:lgb_gamma_seeds_orig", "LightGBM", "Gamma", PRI, ROWS + ", weight 0.25; 5 seeds, lr 0.03"),
    ("lgb_huber60_rows", "npy:lgb_huber60_orig", "LightGBM", "Huber alpha=60", PRI, ROWS + ", weight 0.5"),
    ("lgb_huber150_rows", "npy:lgb_huber150_orig", "LightGBM", "Huber alpha=150", PRI, ROWS + ", weight 0.5"),
    ("lgb_gamma_ratio_rows", "npy:lgb_ratio_orig_city_room_day_mean", "LightGBM", "Gamma on price / prior (init_score = log prior)", PRI, ROWS + ", weight 0.25"),
    ("xgb_gamma_rows_w025", "npy:xgb_gamma_orig_w0.25", "XGBoost", "reg:gamma", PRI, ROWS + ", weight 0.25"),
    ("cat_tweedie_rows_w025", "npy:cat_tweedie_orig_w0.25", "CatBoost", "Tweedie variance_power=1.9", PRI, ROWS + ", weight 0.25"),
    ("extratrees_l20", "npy:extratrees_l20", "ExtraTrees", "squared error, min_samples_leaf 20", PRI, ""),
    ("knn50_city", "npy:knn50_city", "KNN", "mean of log price, k=50, per city", "weighted location + listing features", "neighbour model: see README leak notes"),
    ("mlp_gamma", "npy:nn_gamma_mlp", "MLP", "Gamma deviance", PRI + ", quantile-transformed, embeddings", "3 seeds"),
    ("nn_two_domain", "npy:nn_two_domain", "MLP", "Gamma deviance, competition head + original head", PRI, "original rows weight 0.5"),
    ("ga2m_pairs", "npy:ga2m_pair_a3.0", "GA2M (ridge)", "ridge on log price, smearing", "binned mains + all pairwise crosses + city x lng x lat grid", ""),
    # v2: model types the v1 bank lacked (ideas credited in the README; code written from scratch)
    ("lgb_gamma_counts_rows", "npy:b2_lgb_counts", "LightGBM", "Gamma", PRI + " + value counts over train+test", ROWS + ", weight 0.25"),
    ("lgb_gamma_place_rows", "npy:b2_lgb_place", "LightGBM", "Gamma", PRI + " + position in the city (percentile, offset from city median)", ROWS + ", weight 0.25"),
    ("lgb_gamma_counts_place_digits_rows", "npy:b2_lgb_all", "LightGBM", "Gamma", PRI + " + value counts + position in the city + trailing digits", ROWS + ", weight 0.25"),
    ("lgb_gamma_place_refit3_rows", "npy:b2_lgb_refit_place", "LightGBM", "Gamma", PRI + " + position in the city", ROWS + ", weight 0.25; 127 leaves; rounds from an 8% inner holdout, refit on the full training part, 3 seeds"),
    ("lgb_gamma_city_specialists", "npy:b3_lgb_city", "LightGBM", "Gamma", PRI, "one model per city, with that city's original rows (weight 0.25)"),
    ("lgb_gamma_target_enc_rows", "npy:b3_lgb_te", "LightGBM", "Gamma", PRI + " + cross-fitted target encoding (log price) of exact coordinates, distances, indexes", ROWS + ", weight 0.25; encoding fit inside the training part only (inner 5-fold)"),
    # v3
    ("anchor_lgb_gamma", "npy:anchor_lgb_gamma", "LightGBM", "Gamma", PRI, "trained on the original listings only, no competition rows or labels: one model, so OOF and test come from the same model"),
]

# v3: the same 8 models retrained on two more fold splits, KFold(5, shuffle=True, random_state=s).
# Stack each split on its own folds, then average the split stacks (see README).
SPLIT_SEEDS = (7, 2027)
SPLIT_MODELS = {
    "lgb_gamma_rows_w025": "lgb_gamma_orig_w0.25", "lgb_gamma_rows_w1": "lgb_gamma_orig_w1.0",
    "cat_tweedie_rows_w025": "cat_tweedie_orig_w0.25", "lgb_gamma_counts_rows": "b2_lgb_counts",
    "lgb_gamma_place_rows": "b2_lgb_place", "lgb_gamma_counts_place_digits_rows": "b2_lgb_all",
    "lgb_gamma_city_specialists": "b3_lgb_city", "lgb_gamma_target_enc_rows": "b3_lgb_te",
}


sys.path.insert(0, str(Path(__file__).resolve().parent))
from oof_bank_metadata import write_metadata  # noqa: E402


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["id", "price"])
    test_ids = pd.read_csv(ROOT / "data" / "test.csv", usecols=["id"])["id"].to_numpy()
    y, ids = train["price"].to_numpy(float), train["id"].to_numpy()
    folds = np.empty(len(y), dtype=np.int8)
    for k, (_, va) in enumerate(KFold(5, shuffle=True, random_state=42).split(y)):
        folds[va] = k

    cols, rows = {}, []
    for name, src, fam, loss, feats, note in BANK:
        kind, key = src.split(":")
        if kind == "csv":
            o = pd.read_csv(OOF / f"{key}_oof.csv")
            t = pd.read_csv(OOF / f"{key}_test.csv")
            assert np.array_equal(o["id"].to_numpy(), ids), name
            assert np.array_equal(o["fold"].to_numpy(), folds), f"{name}: folds differ"
            assert np.array_equal(t["id"].to_numpy(), test_ids), name
            oo, tt = o["pred"].to_numpy(float), t["pred"].to_numpy(float)
        else:
            oo, tt = np.load(EXP / f"{key}_oof.npy").astype(float).ravel(), np.load(EXP / f"{key}_test.npy").astype(float).ravel()
        assert oo.shape == (len(y),) and tt.shape == (len(test_ids),), name
        assert np.isfinite(oo).all() and np.isfinite(tt).all(), name
        dup = [n for n, (p, _) in cols.items() if np.corrcoef(p, oo)[0, 1] > 0.99999]
        if dup:
            print(f"skip {name}: duplicate of {dup[0]}")
            continue
        cols[name] = (oo, tt)
        rows.append({"name": name, "family": fam, "loss_or_target": loss, "features": feats, "note": note,
                     "oof_rmse": round(rmse(y, oo), 4)})
        print(f"{name:26s} OOF RMSE {rmse(y, oo):.4f}", flush=True)

    # Leak scan: is any column an exact per-fold linear mix of the others?
    names = list(cols)
    A = np.column_stack([cols[n][0] for n in names])
    flagged = []
    for j, n in enumerate(names):
        others = np.delete(A, j, axis=1)
        glob = (A[:, j] - LinearRegression().fit(others, A[:, j]).predict(others)).std()
        per = max((A[folds == k, j] - LinearRegression().fit(others[folds == k], A[folds == k, j])
                   .predict(others[folds == k])).std() for k in range(5))
        rows[j]["leak_scan_per_fold_resid"] = round(float(per), 4)
        if per < 0.05 and glob > 0.2:
            flagged.append(n)
        print(f"leak scan {n:26s} global resid {glob:7.3f}  worst per-fold resid {per:7.3f}")
    assert not flagged, f"nested-stack pattern found: {flagged}"

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    np.save(OUT / "folds.npy", folds)
    np.save(OUT / "train_ids.npy", ids)
    np.save(OUT / "test_ids.npy", test_ids)
    for n, (oo, tt) in cols.items():
        np.save(OUT / f"oof_{n}.npy", oo)
        np.save(OUT / f"test_{n}.npy", tt)
    pd.DataFrame(rows).to_csv(OUT / "models.csv", index=False)
    for sd in SPLIT_SEEDS:
        fs = np.empty(len(y), dtype=np.int8)
        for k, (_, va) in enumerate(KFold(5, shuffle=True, random_state=sd).split(y)):
            fs[va] = k
        np.save(OUT / f"s{sd}_folds.npy", fs)
        for name, key in SPLIT_MODELS.items():
            oo = np.load(EXP / f"{key}__s{sd}_oof.npy").astype(float).ravel()
            tt = np.load(EXP / f"{key}__s{sd}_test.npy").astype(float).ravel()
            assert oo.shape == (len(y),) and tt.shape == (len(test_ids),) and np.isfinite(oo).all(), (name, sd)
            np.save(OUT / f"s{sd}_oof_{name}.npy", oo)
            np.save(OUT / f"s{sd}_test_{name}.npy", tt)
            print(f"split {sd} {name:34s} OOF RMSE {rmse(y, oo):.4f}")
    shutil.copy(ROOT / "model_pkg" / "oof_bank" / "README.md", OUT / "README.md")
    write_metadata(OUT)
    print("wrote", OUT, len(cols), "models")


if __name__ == "__main__":
    main()
