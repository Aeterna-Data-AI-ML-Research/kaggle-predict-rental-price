"""Score 3-split averaging: nested NNLS per split on that split's folds, then average.

Compares, on the same columns: split 42 alone vs the mean of the three split stacks.
Usage: python -m src.exp_split_score
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from src.cv import frozen_folds
from src.exp_next import EXP
from src.metrics import rmse
from src.data import load_train

COLS = ["lgb_gamma_orig_w0.25", "lgb_gamma_orig_w1.0", "cat_tweedie_orig_w0.25", "b2_lgb_counts",
        "b2_lgb_place", "b2_lgb_all", "b3_lgb_city", "b3_lgb_te"]


def nested(A, T, y, folds):
    D = lambda M: np.c_[M, np.ones(len(M)), -np.ones(len(M))]
    o, t = np.zeros(len(y)), np.zeros(len(T))
    for k in range(5):
        tr = folds != k
        w, _ = nnls(D(A[tr]), y[tr], maxiter=5000)
        o[~tr] = D(A[~tr]) @ w
        t += D(T) @ w / 5
    return np.clip(o, 1, None), np.clip(t, 1, None)


def mats(seed):
    suf = "" if seed == 42 else f"__s{seed}"
    A = np.column_stack([np.load(EXP / f"{c}{suf}_oof.npy") for c in COLS])
    T = np.column_stack([np.load(EXP / f"{c}{suf}_test.npy") for c in COLS])
    return A, T


if __name__ == "__main__":
    y = load_train()["price"].to_numpy(float)
    outs = {}
    for s in (42, 7, 2027):
        A, T = mats(s)
        o, t = nested(A, T, y, frozen_folds(len(y), seed=s))
        outs[s] = (o, t)
        print(f"split {s:5d}: singles " + " ".join(f"{rmse(y, A[:, j]):.2f}" for j in range(A.shape[1]))
              + f" | stack {rmse(y, o):.4f}")
    mo = np.mean([outs[s][0] for s in outs], 0)
    print(f"mean of 3 split stacks {rmse(y, mo):.4f}  (split 42 alone {rmse(y, outs[42][0]):.4f})")
    for c_i, c in enumerate(COLS):
        av = np.mean([mats(s)[0][:, c_i] for s in (42, 7, 2027)], 0)
        print(f"  3-split mean of {c:24s} {rmse(y, av):.4f}")
