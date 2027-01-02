"""Which anchors show the negative effect-column coefficient?

Runs the fully nested effect-column test with a chosen anchor and stack matrix:
our own clean models only, then each public bank alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.check_effects_nested import effects_for
from src.data import load_test, load_train
from src.exp_effects import GEO, families
from src.metrics import rmse
from src.stack_lib import nested_ridge, target
from src.stack_public_oof import load_members


def nested_test(A, T, y, folds, groups, size, pen=2000, alpha=10000):
    anc, anc_t = nested_ridge(A, T, y, folds, alpha)
    n = len(y)
    anchor = np.r_[anc, anc_t]
    y_all = np.r_[y, np.zeros(len(anc_t))]
    out = np.zeros(n)
    coefs = []
    for k in range(5):
        trn, val = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        e = np.zeros(n)
        for j in range(5):
            if j == k:
                continue
            fit = np.flatnonzero((folds != k) & (folds != j))
            use = np.flatnonzero(folds == j)
            e[use] = effects_for(fit, use, y_all, anchor, groups, pen, size)
        e[val] = effects_for(trn, val, y_all, anchor, groups, pen, size)
        X = np.column_stack([A, anc * np.exp(e)])
        m = Ridge(alpha=alpha).fit(X[trn], y[trn])
        out[val] = m.predict(X[val])
        coefs.append(m.coef_[-1])
    return rmse(y, anc), rmse(y, out), float(np.mean(coefs))


def main():
    y, folds = target()
    tr, te = load_train(), load_test()
    cols = [c for c in te.columns if c != "id"]
    all_df = pd.concat([tr[cols], te[cols]], ignore_index=True)
    groups = list(families(all_df, GEO).values())
    size = [g.max() + 1 for g in groups]
    members, _, _, _ = load_members(include_naji=True, include_abishek=True)
    banks = {}
    for name, o, t in members:
        pref = name.split("_")[0]
        banks.setdefault(pref, []).append((name, o, t))
    banks["own3"] = [m for m in members if m[0] in ("own_lgb_gamma", "own_xgb_gamma", "own_cat_tweedie")]
    order = ["own3"] + [b for b in banks if b != "own3"]
    for b in order:
        ms = banks[b]
        A = np.column_stack([m[1] for m in ms])
        T = np.column_stack([m[2] for m in ms])
        base, fixed, coef = nested_test(A, T, y, folds, groups, size)
        print(f"{b:10s} n={len(ms):3d} anchor {base:.4f} -> nested col {fixed:.4f} (gain {base - fixed:+.4f}) coef {coef:+.3f}", flush=True)


if __name__ == "__main__":
    main()
