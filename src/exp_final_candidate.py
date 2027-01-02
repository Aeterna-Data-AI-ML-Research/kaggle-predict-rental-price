"""Final honest candidate: stack without Roman KF42 and Vedant more/ banks,
plus the original-rows LightGBM, then nested pruning.

Prints the fully nested score (pruning inside each outer fold) and the
columns kept when pruning on all five folds (used for the notebook).
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import Ridge

from src.exp_next import EXP, log_result
from src.exp_prune_nested import prune
from src.metrics import rmse
from src.stack_lib import target
from src.stack_public_oof import load_members


def matrix():
    members, exo, ext, cnames = load_members(include_naji=True, include_abishek=True)
    def keep(n):
        p = n.split("_")[0]
        if p in ("roman", "vedmore"):
            return False
        if p == "abi" and n not in ("abi_blend_42", "abi_blend_mean"):
            return False
        return True
    ms = [m for m in members if keep(m[0])]
    o = np.load(EXP / "lgb_gamma_orig_w0.25_oof.npy"), np.load(EXP / "lgb_gamma_orig_w0.25_test.npy")
    names = [m[0] for m in ms] + ["own_lgb_orig"] + ["abicorr_" + c for c in cnames]
    A = np.column_stack([m[1] for m in ms] + [o[0], exo])
    T = np.column_stack([m[2] for m in ms] + [o[1], ext])
    return names, A, T


def main():
    y, folds = target()
    names, A, T = matrix()
    alpha = 10000
    full = np.zeros(len(y))
    pruned = np.zeros(len(y))
    for k in range(5):
        tr, va = folds != k, folds == k
        kp = prune(A[tr], y[tr], folds[tr], alpha)
        full[va] = Ridge(alpha=alpha).fit(A[tr], y[tr]).predict(A[va])
        pruned[va] = Ridge(alpha=alpha).fit(A[tr][:, kp], y[tr]).predict(A[va][:, kp])
        print(f"outer {k}: kept {kp.sum()} full {rmse(y[va], full[va]):.4f} pruned {rmse(y[va], pruned[va]):.4f}", flush=True)
    a, b = rmse(y, np.clip(full, 1, None)), rmse(y, np.clip(pruned, 1, None))
    print(f"NESTED: base {a:.4f} -> pruned {b:.4f}", flush=True)
    kp_all = prune(A, y, folds, alpha)
    kept = [names[j] for j in np.flatnonzero(kp_all)]
    (EXP / "final_keep.json").write_text(json.dumps(kept, indent=1))
    print("kept on all folds:", len(kept), flush=True)
    log_result({"name": "final_candidate", "base_nested": a, "pruned_nested": b, "n_kept": len(kept)})


if __name__ == "__main__":
    main()
