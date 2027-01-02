"""Combine the full split-42 stack (bank + anchor + digit corrections) with 8-column stacks of extra splits.

Each split's stack is nested on that split's own folds; the combination is an equal-weight mean, so nothing
is fit on the combined OOF. Usage: python -m src.exp_split_combo 7 2027 99 314 1234
"""
import sys

import numpy as np

from src import ours_stack as S
from src.cv import frozen_folds
from src.exp_next import load
from src.exp_split_score import mats, nested as nested8
from src.metrics import rmse

y = S.Y
seeds = [int(a) for a in sys.argv[1:]] or [7, 2027]
A = np.column_stack([S.A0, load("anchor_lgb_gamma")[0]])
r42, o42, _, _ = S.nested(A, S.C0)
print(f"full split-42 stack {r42:.4f}")
outs = [o42]
for s in seeds:
    o = nested8(*mats(s), y, frozen_folds(len(y), seed=s))[0]
    outs.append(o)
    print(f"split {s}: 8-col stack {rmse(y, o):.4f}; mean of {len(outs)} split stacks {rmse(y, np.mean(outs, 0)):.4f}")
