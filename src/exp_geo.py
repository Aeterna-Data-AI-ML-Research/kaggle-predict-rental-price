"""Original-listing location memory features (leak-free: original prices only).

30% of competition rows sit on the exact (lng, lat) of an original listing. For
every row we add, from the original listings only:
- mean log price / count of original listings at the exact same coordinates
  (and same coordinates + room type),
- mean log price / count at the same exact lng, and the same exact lat,
- mean log price of the k = 5 / 20 / 100 geographically nearest original
  listings in the same city (and k = 20 with the same room type).
For the original rows themselves (used as extra training rows) every statistic
is leave-one-out, so a row never sees its own price.
Idea: the public "similar listings" / neighbourhood notebooks (chovyxu,
avikdas567 spatial kriging). Code written from scratch.
Usage: python -m src.exp_geo
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.cv import frozen_folds
from src.data import load_original, load_test, load_train
from src.exp_next import LGB_GAMMA, base_frames_cached, cv_lgb, original_frame, save
from src.metrics import rmse


def orig_raw():
    o = load_original()
    return o[o["price"] <= 5600].reset_index(drop=True)


def group_stats(keys_df, keys_o, lp, self_idx=None):
    """Mean log price and count of original rows sharing the key; LOO when self_idx given."""
    ko = keys_o.reset_index(drop=True)
    g = pd.DataFrame({"k": ko, "v": lp}).groupby("k")["v"].agg(["sum", "count"])
    s = keys_df.map(g["sum"]).fillna(0).to_numpy()
    n = keys_df.map(g["count"]).fillna(0).to_numpy()
    if self_idx is not None:
        s, n = s - lp, n - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return m, n


def knn_stats(df, o, lp, ks=(5, 20, 100), same_room=False, self_rows=False):
    out = {f"knn{k}{'_room' if same_room else ''}": np.full(len(df), np.nan) for k in ks}
    groups = ["city", "room_type"] if same_room else ["city"]
    for key, od in o.groupby(groups, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        mask = np.ones(len(df), bool)
        for g, v in zip(groups, key):
            mask &= (df[g] == v).to_numpy()
        if not mask.any():
            continue
        tree = BallTree(np.radians(od[["lat", "lng"]].to_numpy()), metric="haversine")
        kmax = min(max(ks) + int(self_rows), len(od))
        dist, idx = tree.query(np.radians(df.loc[mask, ["lat", "lng"]].to_numpy()), k=kmax)
        vals = lp[od.index.to_numpy()][idx]
        if self_rows:
            vals = vals[:, 1:]  # drop the row itself (distance 0, first hit)
        for k in ks:
            out[f"knn{k}{'_room' if same_room else ''}"][mask] = vals[:, :k].mean(1)
    return out


def geo_features(df, o, self_rows=False):
    lp = np.log(o["price"].to_numpy(float))
    r5 = lambda d: d["lng"].round(5).astype(str) + "_" + d["lat"].round(5).astype(str)
    feats = {}
    sid = np.arange(len(df)) if self_rows else None
    for name, kd, ko in [
        ("xy", r5(df), r5(o)),
        ("xy_room", r5(df) + "_" + df["room_type"].astype(str), r5(o) + "_" + o["room_type"].astype(str)),
        ("x", df["lng"].round(6).astype(str), o["lng"].round(6).astype(str)),
        ("y", df["lat"].round(6).astype(str), o["lat"].round(6).astype(str)),
    ]:
        m, n = group_stats(kd.reset_index(drop=True), ko, lp, sid)
        feats[f"geo_{name}_lp"], feats[f"geo_{name}_n"] = m, n
    feats.update({f"geo_{k}": v for k, v in knn_stats(df, o, lp, self_rows=self_rows).items()})
    feats.update({f"geo_{k}": v for k, v in knn_stats(df, o, lp, ks=(20,), same_room=True, self_rows=self_rows).items()})
    return pd.DataFrame(feats)


def main():
    t0 = time.time()
    tr, te, o = load_train(), load_test(), orig_raw()
    x_tr, x_te, extra, y = base_frames_cached()
    xo, yo = original_frame(extra)
    assert len(xo) == len(o) and np.allclose(yo, o["price"].to_numpy(float))
    gtr, gte, go = geo_features(tr, o), geo_features(te, o), geo_features(o, o, self_rows=True)
    print("exact-coordinate share train", np.isfinite(gtr["geo_xy_lp"]).mean().round(3),
          "test", np.isfinite(gte["geo_xy_lp"]).mean().round(3), f"({time.time() - t0:.0f}s)", flush=True)
    a = pd.concat([x_tr.reset_index(drop=True), gtr], axis=1)
    b = pd.concat([x_te.reset_index(drop=True), gte], axis=1)
    c = pd.concat([xo.reset_index(drop=True), go], axis=1)
    a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
    for d in (a, b, c):
        pd.to_pickle if False else None
    pd.to_pickle((a, b, c, yo), "oof/exp/geo_frames.pkl")
    folds = frozen_folds(len(y))
    oof, test = cv_lgb(a, y, b, LGB_GAMMA, folds, c, yo, 0.25, tag="geo")
    save("lgb_gamma_geo_rows", oof, test)
    print(f"lgb_gamma_geo_rows single {rmse(y, oof):.4f} (ref lgb_gamma_rows_w025 101.971)", flush=True)


if __name__ == "__main__":
    main()
