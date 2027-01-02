"""Shared helpers: rebuild the submitted v9 stack and score new columns against it.

Two honest tests on the frozen KF42 folds:
- `add_to_stack`: append new OOF columns to the v9 ridge stack, nested CV.
- `residual_gain`: fix the v9 stack OOF as anchor, fit a nested ridge on y - anchor
  using only the new columns (Sefa V4 style). Measures incremental value only.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.cv import frozen_folds
from src.data import load_train
from src.metrics import rmse
from src.stack_public_oof import load_members

ALPHA = 10000


@lru_cache(maxsize=1)
def v9_matrix():
    """Columns of the submitted v9 stack: 129 no-Abishek members + 2 Abishek blends + corrections."""
    members, _, _, _ = load_members(include_naji=True, include_abishek=False)
    all_m, exo, ext, _ = load_members(include_naji=True, include_abishek=True)
    extra = [m for m in all_m if m[0] in ("abi_blend_42", "abi_blend_mean")]
    members = members + extra
    names = [m[0] for m in members]
    A = np.column_stack([m[1] for m in members] + [exo])
    T = np.column_stack([m[2] for m in members] + [ext])
    return names, A, T


@lru_cache(maxsize=1)
def target():
    train = load_train()
    return train["price"].to_numpy(float), frozen_folds(len(train))


def nested_ridge(A, T, y, folds, alpha=ALPHA, fit_intercept=True):
    oof = np.zeros(len(y))
    pred = np.zeros(len(T))
    for f in range(5):
        tr, va = folds != f, folds == f
        m = Ridge(alpha=alpha, fit_intercept=fit_intercept).fit(A[tr], y[tr])
        oof[va] = m.predict(A[va])
        pred += m.predict(T) / 5.0
    return np.clip(oof, 1.0, None), np.clip(pred, 1.0, None)


@lru_cache(maxsize=1)
def v9_stack():
    y, folds = target()
    _, A, T = v9_matrix()
    oof, pred = nested_ridge(A, T, y, folds)
    return oof, pred


def add_to_stack(new_oof: list[np.ndarray], new_test: list[np.ndarray], alpha=ALPHA):
    y, folds = target()
    _, A, T = v9_matrix()
    A2 = np.column_stack([A] + [np.asarray(o, float) for o in new_oof])
    T2 = np.column_stack([T] + [np.asarray(t, float) for t in new_test])
    oof, pred = nested_ridge(A2, T2, y, folds, alpha)
    return rmse(y, oof), oof, pred


def residual_gain(new_oof: list[np.ndarray], new_test: list[np.ndarray], alpha=1000.0):
    """Nested ridge on y - anchor using (new - anchor) columns, no intercept."""
    y, folds = target()
    anc, anc_t = v9_stack()
    X = np.column_stack([np.asarray(o, float) - anc for o in new_oof])
    Xt = np.column_stack([np.asarray(t, float) - anc_t for t in new_test])
    r, _ = nested_ridge_raw(X, Xt, y - anc, folds, alpha)
    oof = anc + r
    return rmse(y, anc), rmse(y, oof)


def nested_ridge_raw(X, Xt, r, folds, alpha):
    oof = np.zeros(len(r))
    pred = np.zeros(len(Xt))
    for f in range(5):
        tr, va = folds != f, folds == f
        m = Ridge(alpha=alpha, fit_intercept=False).fit(X[tr], r[tr])
        oof[va] = m.predict(X[va])
        pred += m.predict(Xt) / 5.0
    return oof, pred


def report(name: str, oof: np.ndarray, test: np.ndarray) -> dict:
    y, _ = target()
    single = rmse(y, oof)
    stack, _, _ = add_to_stack([oof], [test])
    base, resid = residual_gain([oof], [test])
    out = {"name": name, "single": single, "stack_add": stack, "anchor": base, "residual": resid}
    print(
        f"{name:32s} single {single:.4f} | v9+col {stack:.4f} | anchor {base:.4f} -> resid {resid:.4f}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    y, folds = target()
    names, A, T = v9_matrix()
    oof, _ = v9_stack()
    print("v9 columns", A.shape[1], "members", len(names), "CV", rmse(y, oof))
