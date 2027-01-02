"""Split stacks with digit corrections, the anchor and extra retrained models (GA2M, NNs).

Usage: python -m src.exp_split_more 7 2027
"""
import sys

import numpy as np

from src import ours_stack as S
from src.cv import frozen_folds
from src.data import load_test
from src.exp_digits import NUM, corr_columns, endings
from src.exp_next import load
from src.exp_split_score import mats
from src.metrics import rmse

EXTRA = ["ga2m_pair_a3.0", "nn_two_domain", "nn_gamma_mlp"]
y = S.Y; te = load_test()
kt = [endings(S._tr[c], 3) for c in NUM]; ke = [endings(te[c], 3) for c in NUM]
an, ant = load("anchor_lgb_gamma")
o42 = S.nested(np.column_stack([S.A0, an]), S.C0)[1]
base, more = [o42], [o42]
for s in [int(a) for a in sys.argv[1:]]:
    f = frozen_folds(len(y), seed=s); As, Ts = mats(s)
    C, CT = corr_columns(kt, ke, As[:, 0], Ts[:, 0], y, f)
    ob = S.nested(np.c_[As, an], C, np.c_[Ts, ant], CT, y=y, folds=f)[1]
    ex = [load(f"{n}__s{s}") for n in EXTRA]
    om = S.nested(np.column_stack([As, an] + [e[0] for e in ex]), C,
                  np.column_stack([Ts, ant] + [e[1] for e in ex]), CT, y=y, folds=f)[1]
    base.append(ob); more.append(om)
    print(f"split {s}: base {rmse(y, ob):.4f} +extra {rmse(y, om):.4f} | mean base {rmse(y, np.mean(base, 0)):.4f} "
          f"mean +extra {rmse(y, np.mean(more, 0)):.4f}", flush=True)
