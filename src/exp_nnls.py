"""Exact NNLS stack (models >= 0, corrections signed, intercept signed), nested."""
from __future__ import annotations
import numpy as np
from scipy.optimize import nnls
from src.exp_final_candidate import matrix
from src.exp_next import log_result
from src.metrics import rmse
from src.stack_lib import target

y, folds = target()
names, A, T = matrix()
nc = sum(n.startswith("abicorr_") for n in names)
def design(M):
    one = np.ones((len(M), 1))
    C = M[:, -nc:]
    return np.column_stack([M[:, :-nc], C, -C, one, -one])
def fit_pred(Atr, ytr, Ms, ridge=0.0):
    X = design(Atr)
    if ridge:
        X = np.vstack([X, np.sqrt(ridge) * np.eye(X.shape[1])]); ytr = np.r_[ytr, np.zeros(X.shape[1])]
    w, _ = nnls(X, ytr, maxiter=5000)
    return [design(M) @ w for M in Ms], w
for ridge in (0.0, 1e4):
    oof = np.zeros(len(y)); nzs = []
    for f in range(5):
        tr, va = folds != f, folds == f
        (p,), w = fit_pred(A[tr], y[tr], [A[va]], ridge)
        oof[va] = p; nzs.append((w[: A.shape[1] - nc] > 0).sum())
        print(f"  fold {f}: {rmse(y[va], p):.4f} models used {nzs[-1]}", flush=True)
    s = rmse(y, np.clip(oof, 1, None))
    print(f"NNLS ridge={ridge:g}: {s:.4f}  (free ridge 100.8443)", flush=True)
    log_result({"name": f"nnls_v12_r{ridge:g}", "nested": s, "models_used": float(np.mean(nzs))})
