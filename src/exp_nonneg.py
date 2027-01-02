"""Non-negative stack weights (positive ridge / NNLS) on the v12 base, nested."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
from src.exp_final_candidate import matrix
from src.exp_next import log_result
from src.metrics import rmse
from src.stack_lib import target

y, folds = target()
names, A, T = matrix()
ncorr = sum(n.startswith("abicorr_") for n in names)
print("cols", A.shape[1], "corr cols", ncorr)

def run(alpha, positive, corr_free=True):
    oof = np.zeros(len(y)); pred = np.zeros(len(T)); coefs = []
    for f in range(5):
        tr, va = folds != f, folds == f
        if positive and corr_free and ncorr:
            # models must be non-negative; correction columns (signed adjustments) stay free:
            # fit free part by alternating is overkill; instead sign-flip trick not valid -> fit on models only
            # then ridge the residual on corrections
            m1 = Ridge(alpha=alpha, positive=True).fit(A[tr, :-ncorr], y[tr])
            r = y[tr] - m1.predict(A[tr, :-ncorr])
            m2 = Ridge(alpha=alpha).fit(A[tr, -ncorr:], r)
            p = lambda M: m1.predict(M[:, :-ncorr]) + m2.predict(M[:, -ncorr:])
            coefs.append(m1.coef_)
        else:
            m = Ridge(alpha=alpha, positive=positive).fit(A[tr], y[tr])
            p = m.predict; coefs.append(m.coef_)
        oof[va] = p(A[va]); pred += p(T) / 5
    c = np.mean(coefs, 0)
    return rmse(y, np.clip(oof, 1, None)), (c > 1e-6).sum(), c

s, nz, c = run(10000, False)
print(f"ridge free  a=1e4: {s:.4f} (neg weights: {(c<0).sum()})")
for a in (0.0, 100, 1000, 10000, 30000):
    s, nz, c = run(a, True)
    print(f"nonneg a={a:g}: {s:.4f}  nonzero {nz}", flush=True)
    log_result({"name": f"nonneg_v12_a{a:g}", "nested": s, "nonzero": int(nz)})
