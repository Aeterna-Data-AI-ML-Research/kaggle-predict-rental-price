"""Additive group residual corrections, fitted out of fold.

Idea from Roman M; constant-penalty ridge fit from goodpjw2008.
Residuals come only from rows outside the scored fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


GEO_ROUND = dict(lng=3, lat=3, metro_dist=3, dist=3, attr_index_norm=2, rest_index_norm=2)


def _code(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if len(cols) == 1:
        return pd.factorize(frame[cols[0]])[0]
    return pd.factorize(pd.MultiIndex.from_frame(frame[cols]))[0]


def prepare_groups(df: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray, list[str]]:
    d = df.copy()
    d["host"] = d["multi"] + 2 * d["biz"]
    d["cap"] = d["person_capacity"]
    d["room"] = d["room_type"]
    d["rate"] = d["guest_satisfaction_overall"]
    for k, r in GEO_ROUND.items():
        d[k] = d[k].round(r)
    families = [
        "rate",
        "city rate",
        "city room rate",
        "city host rate",
        "city room bedrooms rate",
        "cap bedrooms rate",
    ]
    for k in GEO_ROUND:
        families += [k, f"city {k}", f"city room {k}", f"city bedrooms {k}", f"city room bedrooms {k}"]
    groups = {f: _code(d, f.split()) for f in families}
    flat = _code(d, ["city", "room", "cap", "bedrooms"])
    return groups, flat, families


def fit_effects(resid: np.ndarray, w: np.ndarray, groups: list[np.ndarray], penalty: float = 1000.0, rounds: int = 6):
    size = [int(g.max()) + 1 for g in groups]
    weight = [np.bincount(g, w, m) for g, m in zip(groups, size)]
    effects = [np.zeros(m) for m in size]
    left = resid.copy()
    for _ in range(rounds):
        for i, g in enumerate(groups):
            left += effects[i][g]
            effects[i] = np.bincount(g, w * left, size[i]) / (weight[i] + penalty)
            left -= effects[i][g]
    return effects


def group_correct(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    oof: np.ndarray,
    test_pred: np.ndarray,
    folds: np.ndarray,
    penalty: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return corrected OOF, corrected test, and the multiplicative effect."""
    all_df = pd.concat([train, test], ignore_index=True)
    groups, flat, families = prepare_groups(all_df)
    n = len(train)
    effect = np.zeros(len(all_df))
    for k in range(6):
        if k < 5:
            fit = np.flatnonzero(folds != k)
            use = np.flatnonzero(folds == k)
            ref = oof[fit]
        else:
            fit = np.arange(n)
            use = np.arange(n, len(all_df))
            ref = oof
        resid = np.clip(y[fit] / np.clip(ref, 1.0, None) - 1.0, -0.65, 0.9)
        w = np.clip(ref / 250.0, 0.4, 3.5) ** 0.15
        w /= w.mean()
        f = flat[fit]
        m = int(flat.max()) + 1
        resid = resid - (np.bincount(f, w * resid, m) / np.maximum(np.bincount(f, w, m), 1e-9))[f]
        fitted = fit_effects(resid, w, [groups[q][fit] for q in families], penalty=penalty)
        pad = np.zeros(len(all_df))
        e = sum(np.r_[u, pad][groups[q][use]] for u, q in zip(fitted, families))
        effect[use] = e - e.mean()
    oof_corr = np.clip(oof * (1.0 + effect[:n]), 1.0, None)
    test_corr = np.clip(test_pred * (1.0 + effect[n:]), 1.0, None)
    return oof_corr, test_corr, effect
