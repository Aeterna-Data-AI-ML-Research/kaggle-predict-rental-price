"""Combine the full split-42 stack (bank + anchor + digit corrections) with the 8-column stacks of splits 7 and 2027.

Each split's stack is nested on that split's own folds; the combination uses fixed weights, so nothing is fit on the combined OOF.
"""
import numpy as np

from src import ours_stack as S
from src.cv import frozen_folds
from src.exp_next import load
from src.exp_split_score import mats, nested as nested8
from src.metrics import rmse

y = S.Y
A = np.column_stack([S.A0, load("anchor_lgb_gamma")[0]])
r42, o42, _, _ = S.nested(A, S.C0)
o8 = {s: nested8(*mats(s), y, frozen_folds(len(y), seed=s))[0] for s in (42, 7, 2027)}
print(f"full split-42 stack {r42:.4f}; 8-col stacks " + " ".join(f"{s}:{rmse(y, o8[s]):.4f}" for s in o8))
for w in (1/3, 0.5, 0.6):
    mix = w * o42 + (1 - w) / 2 * (o8[7] + o8[2027])
    print(f"w42={w:.2f}: full42 + split 7/2027 8-col stacks -> {rmse(y, mix):.4f}")
