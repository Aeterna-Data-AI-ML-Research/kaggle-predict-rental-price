"""Segment-aware stacking: global ridge + per-segment ridge deviations, nested."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
from src.exp_final_candidate import matrix
from src.exp_next import base_frames_cached, log_result
from src.metrics import rmse
from src.stack_lib import target, nested_ridge

y, folds = target()
names, A, T = matrix()
x_tr, x_te, _, _ = base_frames_cached()
base, base_t = nested_ridge(A, T, y, folds)
print("v12 base", rmse(y, base))

def seg_stack(seg, seg_t, alpha_seg, shrink):
    """Per-segment ridge on residual of global, anchored (no intercept), weights shrunk."""
    oof = np.zeros(len(y))
    for f in range(5):
        tr, va = folds != f, folds == f
        g = Ridge(alpha=10000).fit(A[tr], y[tr])
        p_tr, p_va = g.predict(A[tr]), g.predict(A[va])
        out = p_va.copy()
        for s in np.unique(seg):
            it, iv = tr & (seg == s), va & (seg == s)
            if iv.sum() == 0 or it.sum() < 500: continue
            Xs = A[it] - p_tr[(seg[tr] == s)][:, None]
            m = Ridge(alpha=alpha_seg, fit_intercept=False).fit(Xs, y[it] - p_tr[seg[tr] == s])
            out[(seg[va] == s)] += shrink * m.predict(A[iv] - p_va[seg[va] == s][:, None])
        oof[va] = out
    return rmse(y, np.clip(oof, 1, None))

segs = {
  "city": x_tr["city"].cat.codes.to_numpy(),
  "room": x_tr["room_type"].cat.codes.to_numpy(),
  "city_room": (x_tr["city"].cat.codes * 10 + x_tr["room_type"].cat.codes).to_numpy(),
}
for k, s in segs.items():
    for a in (1e4, 1e5, 1e6):
        r = seg_stack(s, None, a, 1.0)
        print(f"{k:10s} alpha {a:.0e}: {r:.4f}", flush=True)
        log_result({"name": f"segstack_{k}_{a:.0e}", "nested": r})
