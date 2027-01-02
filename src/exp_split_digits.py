"""Add digit-ending corrections to the extra split stacks (each on its own folds and its own base OOF).

Usage: python -m src.exp_split_digits 7 2027
"""
import sys

import numpy as np

from src import ours_stack as S
from src.cv import frozen_folds
from src.data import load_test
from src.exp_digits import NUM, corr_columns, endings
from src.exp_next import load
from src.exp_split_score import mats, nested as nested8
from src.metrics import rmse

y = S.Y
tr, te = S._tr, load_test()
kt = [endings(tr[c], 3) for c in NUM]; ke = [endings(te[c], 3) for c in NUM]
seeds = [int(a) for a in sys.argv[1:]] or [7, 2027]
A = np.column_stack([S.A0, load("anchor_lgb_gamma")[0]])
o42 = S.nested(A, S.C0)[1]
plain, corr = [o42], [o42]
for s in seeds:
    f = frozen_folds(len(y), seed=s)
    As, Ts = mats(s)
    base = As[:, 0]; base_t = Ts[:, 0]  # lgb_gamma_orig_w0.25 on split s
    C, CT = corr_columns(kt, ke, base, base_t, y, f)
    op = nested8(As, Ts, y, f)[0]
    r, oc, _, _ = S.nested(As, C, Ts, CT, y=y, folds=f)
    plain.append(op); corr.append(oc)
    print(f"split {s}: plain {rmse(y, op):.4f} corrected {r:.4f} | mean plain {rmse(y, np.mean(plain, 0)):.4f} "
          f"mean corrected {rmse(y, np.mean(corr, 0)):.4f}")
