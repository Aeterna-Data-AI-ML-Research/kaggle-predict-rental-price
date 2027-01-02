"""Honest 3-split score: early-stopped models replaced by RENT_HONEST=1 retrains on every split.

Split 42 uses the full bank (5 columns swapped for honest ones); splits 7 / 2027 the 8 split models
(5 honest) plus anchor, GA2M and NNs. Each split stack has digit corrections on its own folds.
Usage: python -m src.exp_honest_splits
"""
import numpy as np

from src import ours_stack as S
from src.cv import frozen_folds
from src.data import load_test
from src.exp_digits import NUM, corr_columns, endings
from src.exp_next import load
from src.exp_split_score import COLS
from src.metrics import rmse

HONEST = {"lgb_gamma_orig_w0.25", "lgb_gamma_orig_w1.0", "b3_lgb_city", "b3_lgb_te", "cat_tweedie_orig_w0.25"}
BANK42 = {"lgb_gamma_rows_w025": "lgb_gamma_orig_w0.25", "lgb_gamma_rows_w1": "lgb_gamma_orig_w1.0",
          "lgb_gamma_city_specialists": "b3_lgb_city", "lgb_gamma_target_enc_rows": "b3_lgb_te",
          "cat_tweedie_rows_w025": "cat_tweedie_orig_w0.25"}
EXTRA = ["ga2m_pair_a3.0", "nn_two_domain", "nn_gamma_mlp"]
y = S.Y; te = load_test()
kt = [endings(S._tr[c], 3) for c in NUM]; ke = [endings(te[c], 3) for c in NUM]
an, ant = load("anchor_lgb_gamma")

A, T = S.A0.copy(), S.T0.copy()
for k, v in BANK42.items():
    i = S.NAMES.index(k); A[:, i], T[:, i] = load(f"{v}__h")
p, pt = load("lgb_gamma_orig_w0.25__h")
C, CT = corr_columns(kt, ke, p, pt, y, S.FOLDS)
r, o, t, _ = S.nested(np.c_[A, an], C, np.c_[T, ant], CT)
outs, tests = [o], [t]
print(f"split 42 honest stack {r:.4f}")
for s in (7, 2027):
    f = frozen_folds(len(y), seed=s)
    pairs = [load(f"{c}__h__s{s}" if c in HONEST else f"{c}__s{s}") for c in COLS] + \
            [(an, ant)] + [load(f"{n}__s{s}") for n in EXTRA]
    As = np.column_stack([q[0] for q in pairs]); Ts = np.column_stack([q[1] for q in pairs])
    C, CT = corr_columns(kt, ke, As[:, 0], Ts[:, 0], y, f)
    r, o, t, _ = S.nested(As, C, Ts, CT, y=y, folds=f)
    outs.append(o); tests.append(t)
    print(f"split {s} honest stack {r:.4f}; mean {rmse(y, np.mean(outs, 0)):.4f}")
np.save("oof/exp/honest3_oof.npy", np.mean(outs, 0)); np.save("oof/exp/honest3_test.npy", np.mean(tests, 0))
