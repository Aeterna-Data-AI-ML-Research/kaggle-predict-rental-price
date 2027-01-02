"""Fully nested check of 'effects as a stack column'.

For each outer fold k, the effect column of the training rows is built with inner
folds that never see fold k, so fold k labels cannot reach the stack fit.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.data import load_test, load_train
from src.exp_effects import GEO, families, fit_effects
from src.metrics import rmse
from src.stack_lib import ALPHA, target, v9_matrix, v9_stack


def effects_for(fit_idx, use_idx, y_all, anchor, groups, pen, size):
    r = np.clip(np.log(y_all[fit_idx]) - np.log(anchor[fit_idx]), -1, 1)
    w = anchor[fit_idx] / anchor[fit_idx].mean()
    U = fit_effects(r, w, [g[fit_idx] for g in groups], pen, size=size)
    return sum(u[g[use_idx]] for u, g in zip(U, groups))


def main(pen=2000):
    y, folds = target()
    n = len(y)
    _, A, T = v9_matrix()
    anc, anc_t = v9_stack()
    tr, te = load_train(), load_test()
    cols = [c for c in te.columns if c != "id"]
    all_df = pd.concat([tr[cols], te[cols]], ignore_index=True)
    groups = list(families(all_df, GEO).values())
    size = [g.max() + 1 for g in groups]
    anchor = np.r_[anc, anc_t]
    y_all = np.r_[y, np.zeros(len(anc_t))]

    # leaky version (what exp_effects measured): one nested effect vector for all rows
    e_leaky = np.zeros(n)
    for k in range(5):
        e_leaky[folds == k] = effects_for(np.flatnonzero(folds != k), np.flatnonzero(folds == k), y_all, anchor, groups, pen, size)

    oof_leaky = np.zeros(n)
    oof_clean = np.zeros(n)
    for k in range(5):
        trn = np.flatnonzero(folds != k)
        val = np.flatnonzero(folds == k)
        # clean: inner OOF effects for trn rows using only trn rows
        e_in = np.zeros(n)
        for j in range(5):
            if j == k:
                continue
            fit = np.flatnonzero((folds != k) & (folds != j))
            use = np.flatnonzero(folds == j)
            e_in[use] = effects_for(fit, use, y_all, anchor, groups, pen, size)
        e_in[val] = effects_for(trn, val, y_all, anchor, groups, pen, size)
        col_c = anc * np.exp(e_in)
        col_l = anc * np.exp(e_leaky)
        for col, out in ((col_c, oof_clean), (col_l, oof_leaky)):
            X = np.column_stack([A, col])
            m = Ridge(alpha=ALPHA).fit(X[trn], y[trn])
            out[val] = m.predict(X[val])
            if out is oof_clean:
                print(f"fold {k} clean coef on effect column {m.coef_[-1]:+.3f}", flush=True)
    print(f"pen {pen}: anchor {rmse(y, anc):.4f} | leaky column {rmse(y, oof_leaky):.4f} | fully nested {rmse(y, oof_clean):.4f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
