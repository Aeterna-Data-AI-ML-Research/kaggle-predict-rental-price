"""Fully nested check of stack pruning.

For each outer fold k, prune columns using only the other four folds (inner
4-fold nested ridge), then fit on those four folds and score fold k.
"""
from __future__ import annotations

import sys

import numpy as np
from sklearn.linear_model import Ridge

from src.exp_next import EXP, log_result
from src.metrics import rmse
from src.stack_lib import target, v9_matrix


def inner_cv(A, y, fid, alpha):
    oof = np.zeros(len(y))
    for f in np.unique(fid):
        tr, va = fid != f, fid == f
        oof[va] = Ridge(alpha=alpha).fit(A[tr], y[tr]).predict(A[va])
    return rmse(y, np.clip(oof, 1.0, None))


def prune(A, y, fid, alpha, rounds=2, thr=0.0005):
    keep = np.ones(A.shape[1], bool)
    cur = inner_cv(A, y, fid, alpha)
    for _ in range(rounds):
        drop = []
        for j in np.flatnonzero(keep):
            k = keep.copy()
            k[j] = False
            if cur - inner_cv(A[:, k], y, fid, alpha) > thr:
                drop.append(j)
        if not drop:
            break
        keep[drop] = False
        new = inner_cv(A[:, keep], y, fid, alpha)
        if new >= cur:
            keep[drop] = True
            break
        cur = new
    return keep


def main(extra_names):
    y, folds = target()
    _, A, _ = v9_matrix()
    for e in extra_names:
        A = np.column_stack([A, np.load(EXP / f"{e}_oof.npy")])
    alpha = 10000
    full = np.zeros(len(y))
    pruned = np.zeros(len(y))
    for k in range(5):
        tr, va = folds != k, folds == k
        keep = prune(A[tr], y[tr], folds[tr], alpha)
        full[va] = Ridge(alpha=alpha).fit(A[tr], y[tr]).predict(A[va])
        pruned[va] = Ridge(alpha=alpha).fit(A[tr][:, keep], y[tr]).predict(A[va][:, keep])
        print(f"outer fold {k}: kept {keep.sum()} | full {rmse(y[va], full[va]):.4f} pruned {rmse(y[va], pruned[va]):.4f}", flush=True)
    a, b = rmse(y, np.clip(full, 1, None)), rmse(y, np.clip(pruned, 1, None))
    print(f"NESTED: full {a:.4f} -> pruned {b:.4f}", flush=True)
    log_result({"name": "prune_nested" + ("_" + "_".join(extra_names) if extra_names else ""), "full": a, "pruned": b})


if __name__ == "__main__":
    main(sys.argv[1:])
