"""Stack variants after removing the grd_stack nested-stack leak."""
from __future__ import annotations
import numpy as np
from scipy.optimize import nnls
from src.exp_final_candidate import matrix
from src.exp_next import EXP, log_result
from src.metrics import rmse
from src.stack_lib import target, nested_ridge
y, folds = target(); names, A, T = matrix()
keep = np.array([n != "grd_stack" for n in names])
A0, T0, n0 = A[:, keep], T[:, keep], [n for n in names if n != "grd_stack"]
nc = sum(n.startswith("abicorr_") for n in n0)
res = {}
for a in (1000, 3000, 10000, 30000, 100000):
    o, t = nested_ridge(A0, T0, y, folds, alpha=a); res[f"ridge_a{a}"] = rmse(y, o)
    print(f"no grd_stack ridge a={a}: {rmse(y,o):.4f}", flush=True)
D = lambda M: np.column_stack([M[:, :-nc], M[:, -nc:], -M[:, -nc:], np.ones(len(M)), -np.ones(len(M))])
o = np.zeros(len(y)); t = np.zeros(len(T0))
for f in range(5):
    tr, va = folds != f, folds == f
    w, _ = nnls(D(A0[tr]), y[tr], maxiter=5000); o[va] = D(A0[va]) @ w; t += D(T0) @ w / 5
print(f"no grd_stack NNLS: {rmse(y,np.clip(o,1,None)):.4f}"); res["nnls"] = rmse(y, np.clip(o,1,None))
np.save(EXP / "stack_noleak_nnls_oof.npy", np.clip(o,1,None)); np.save(EXP / "stack_noleak_nnls_test.npy", np.clip(t,1,None))
o, t = nested_ridge(A0, T0, y, folds); np.save(EXP / "stack_noleak_oof.npy", o); np.save(EXP / "stack_noleak_test.npy", t)
ob, tb = nested_ridge(A, T, y, folds)
print("test pred diff v12 vs no-leak: rmse", np.sqrt(np.mean((tb - t) ** 2)).round(3), "mean", (tb - t).mean().round(3))
log_result({"name": "noleak_variants", **res})
