"""Stack pruning and final honest stack assembly.

1. Leave-one-column-out on the v9 stack (plus any new honest columns).
2. Drop every column whose removal helped, re-score, repeat up to 3 rounds.
3. Alpha grid on the result.
Pruning chooses among ~140 columns on the same folds it is scored on, so the
gain is reported with per-fold deltas and treated as optimistic.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.linear_model import Ridge

from src.exp_next import EXP, log_result
from src.metrics import rmse
from src.stack_lib import target, v9_matrix


def fast_nested(A, y, folds, alpha):
    oof = np.zeros(len(y))
    for f in range(5):
        tr, va = folds != f, folds == f
        oof[va] = Ridge(alpha=alpha).fit(A[tr], y[tr]).predict(A[va])
    return np.clip(oof, 1.0, None)


def per_fold(y, p, folds):
    return np.array([rmse(y[folds == f], p[folds == f]) for f in range(5)])


def main(extra_names: list[str]):
    y, folds = target()
    names, A, T = v9_matrix()
    names = list(names) + [f"corr_{i}" for i in range(A.shape[1] - len(names))]
    for e in extra_names:
        A = np.column_stack([A, np.load(EXP / f"{e}_oof.npy")])
        T = np.column_stack([T, np.load(EXP / f"{e}_test.npy")])
        names.append("new_" + e)
    alpha = 10000
    base_oof = fast_nested(A, y, folds, alpha)
    base = rmse(y, base_oof)
    print(f"start cols {A.shape[1]} CV {base:.4f}", flush=True)
    keep = np.ones(A.shape[1], bool)
    cur = base
    for rnd in range(3):
        idx = np.flatnonzero(keep)
        gains = {}
        for j in idx:
            k = keep.copy()
            k[j] = False
            gains[j] = cur - rmse(y, fast_nested(A[:, k], y, folds, alpha))
        drop = [j for j, g in gains.items() if g > 0.0005]
        if not drop:
            break
        keep[drop] = False
        new = rmse(y, fast_nested(A[:, keep], y, folds, alpha))
        print(f"round {rnd}: dropped {len(drop)} -> CV {new:.4f}", flush=True)
        if new >= cur:
            keep[drop] = True
            break
        cur = new
    pruned_oof = fast_nested(A[:, keep], y, folds, alpha)
    results = {}
    for a in (3000, 10000, 30000, 100000):
        results[a] = rmse(y, fast_nested(A[:, keep], y, folds, a))
        print(f"  alpha {a}: {results[a]:.4f}", flush=True)
    d = per_fold(y, base_oof, folds) - per_fold(y, pruned_oof, folds)
    dropped = [names[j] for j in np.flatnonzero(~keep)]
    print("per-fold gain", np.round(d, 4), "dropped", dropped, flush=True)
    tag = "prune" + ("_" + "_".join(extra_names) if extra_names else "")
    log_result({"name": tag, "start": base, "pruned": cur, "alpha_grid": results,
                "per_fold_gain": d.tolist(), "dropped": dropped, "n_cols": int(keep.sum())})
    (EXP / f"{tag}_keep.json").write_text(json.dumps([names[j] for j in np.flatnonzero(keep)]))


if __name__ == "__main__":
    main(sys.argv[1:])
