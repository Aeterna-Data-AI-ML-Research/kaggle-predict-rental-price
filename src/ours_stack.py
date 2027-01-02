"""Shared scorer for the ours-only stack: bank columns (+ extras) + digit corrections."""
from __future__ import annotations

import glob

import numpy as np
from scipy.optimize import nnls

from src.cv import frozen_folds
from src.data import load_test, load_train
from src.exp_digits import BASE, NUM, corr_columns, endings
from src.exp_next import load
from src.metrics import rmse

BANK = "kaggle_push/oof_bank"
_tr, _te = load_train(), load_test()
Y = _tr["price"].to_numpy(float)
FOLDS = frozen_folds(len(_tr))
NAMES = sorted(p[len(BANK) + 5:-4] for p in glob.glob(f"{BANK}/oof_*.npy"))
A0 = np.column_stack([np.load(f"{BANK}/oof_{n}.npy") for n in NAMES])
T0 = np.column_stack([np.load(f"{BANK}/test_{n}.npy") for n in NAMES])
_p, _pt = np.load(f"{BANK}/oof_{BASE}.npy"), np.load(f"{BANK}/test_{BASE}.npy")
C0, CT0 = corr_columns([endings(_tr[c], 3) for c in NUM], [endings(_te[c], 3) for c in NUM], _p, _pt, Y, FOLDS)


def nested(A, C=None, T=None, CT=None, y=Y, folds=FOLDS):
    C = np.zeros((len(A), 0)) if C is None else C
    D = lambda a, c: np.c_[a, c, -c, np.ones(len(a)), -np.ones(len(a))]
    o = np.zeros(len(y)); t = None if T is None else np.zeros(len(T)); ws = []
    for f in range(5):
        tr = folds != f
        w, _ = nnls(D(A[tr], C[tr]), y[tr], maxiter=5000)
        o[~tr] = D(A[~tr], C[~tr]) @ w; ws.append(w)
        if T is not None:
            t += D(T, CT) @ w / 5
    return rmse(y, np.clip(o, 1, None)), np.clip(o, 1, None), t, np.mean(ws, 0)


def with_extra(names, corr=True):
    A = np.column_stack([A0] + [load(n)[0] for n in names]) if names else A0
    return nested(A, C0 if corr else None)[0]
