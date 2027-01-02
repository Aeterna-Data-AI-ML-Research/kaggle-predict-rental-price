"""Leak-free bank checks with NNLS (models >= 0, corrections signed)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import nnls
from src.exp_final_candidate import matrix
from src.exp_next import load
from src.metrics import rmse
from src.stack_lib import target
y, folds = target(); names, A, T = matrix()
pref = np.array([n.split("_")[0] for n in names])
def nn_cv(mask, extra=None):
    X = A[:, mask]; nm = [names[i] for i in np.flatnonzero(mask)]
    if extra is not None: X = np.column_stack([X, extra])
    iscorr = np.array([n.startswith("abicorr") for n in nm] + ([False] if extra is not None else []))
    D = lambda M: np.column_stack([M[:, ~iscorr], M[:, iscorr], -M[:, iscorr], np.ones(len(M)), -np.ones(len(M))])
    o = np.zeros(len(y))
    for f in range(5):
        tr, va = folds != f, folds == f
        w, _ = nnls(D(X[tr]), y[tr], maxiter=5000); o[va] = D(X[va]) @ w
    return rmse(y, np.clip(o, 1, None))
base = np.array([n != "grd_stack" for n in names])
print(f"base (no grd_stack)            {nn_cv(base):.4f}")
m = (pref != "grd") | (np.array(names) == "grd_stack")
print(f"grd_stack only, no components  {nn_cv(m):.4f}")
for b in ["grd", "ved", "monya", "pjw", "naji", "abi", "abicorr", "own"]:
    print(f"drop {b:8s}                  {nn_cv(base & (pref != b)):.4f}", flush=True)
for nmx in ["cat_tweedie_orig_w0.25", "xgb_gamma_orig_w0.25", "extratrees_l20", "knn50_city", "lgb_ratio_orig_city_room_day_mean", "nn_gamma_mlp", "ga2m_pair_a3.0", "lgb_gamma_seeds_orig"]:
    try:
        o, _ = load(nmx); print(f"+ {nmx:32s} {nn_cv(base, o):.4f}", flush=True)
    except FileNotFoundError:
        print("missing", nmx)
