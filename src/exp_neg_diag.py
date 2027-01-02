"""Where do negative stack weights earn CV? Ridge vs NNLS gap per bank (own models + bank)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from src.exp_final_candidate import matrix
from src.metrics import rmse
from src.stack_lib import target

y, folds = target()
names, A, T = matrix()
pref = np.array([n.split("_")[0] for n in names])
print(sorted(set(pref)))
own = np.isin(pref, ["own"])
print("own cols:", [n for n in names if n.startswith("own")])

def ridge_cv(X):
    o = np.zeros(len(y))
    for f in range(5):
        tr, va = folds != f, folds == f
        o[va] = Ridge(alpha=10000).fit(X[tr], y[tr]).predict(X[va])
    return rmse(y, np.clip(o, 1, None))
def nnls_cv(X):
    o = np.zeros(len(y))
    for f in range(5):
        tr, va = folds != f, folds == f
        D = np.column_stack([X[tr], np.ones(tr.sum()), -np.ones(tr.sum())])
        w, _ = nnls(D, y[tr], maxiter=5000)
        o[va] = np.column_stack([X[va], np.ones(va.sum()), -np.ones(va.sum())]) @ w
    return rmse(y, np.clip(o, 1, None))

for b in sorted(set(pref) - {"own", "abicorr"}):
    m = own | (pref == b)
    X = A[:, m]
    r, n = ridge_cv(X), nnls_cv(X)
    print(f"own+{b:10s} cols {m.sum():3d}  ridge {r:.4f}  nnls {n:.4f}  gap {n - r:+.4f}", flush=True)
X = A[:, own]; print(f"own only      ridge {ridge_cv(X):.4f} nnls {nnls_cv(X):.4f}")
