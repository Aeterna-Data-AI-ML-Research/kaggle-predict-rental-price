"""Digit-ending corrections as extra stack columns.

Idea credit: Omralinov Tamerlan (Deep EDA notebook) and Abishek Sridharan's
3-split bank ("corrections"): generated rows repeat the same pricing error when a
distance, index or coordinate ends in the same digits. Code written from scratch.

For scored fold k, the correction for ending e of column c is the shrunk mean
relative residual (y - p) / p of the base model p over rows with that ending in
folds != k only. The stack column is p * correction (price units), and the stack
gives it a signed weight. Control: the same with scrambled endings must not help.

Caveat (as Abishek notes): residuals on folds != k come from base-model fits that
saw fold k, so the gain is slightly optimistic (about 0.005-0.01).
Usage: python -m src.exp_digits
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from src.cv import frozen_folds
from src.data import load_test, load_train
from src.metrics import rmse

NUM = ["dist", "metro_dist", "attr_index_norm", "rest_index_norm", "lng", "lat"]
BANK = "kaggle_push/oof_bank"
BASE = "lgb_gamma_rows_w025"


def endings(s: pd.Series, k=2):
    txt = s.map(lambda x: repr(float(x)))
    nd = txt.map(lambda t: len(t.split(".")[1].rstrip("0")) if "." in t else 0).to_numpy()
    iv = np.round(np.abs(s.to_numpy(float)) * 10.0 ** nd).astype(np.int64)
    return nd * 1000 + iv % 10 ** k  # digits count + last k digits


def corr_columns(keys_tr, keys_te, p_oof, p_te, y, folds, m=200.0):
    r = (y - p_oof) / p_oof
    C, CT = [], []
    for kt, ke in zip(keys_tr, keys_te):
        col = np.zeros(len(y))
        for f in range(5):
            tr = folds != f
            g = pd.DataFrame({"k": kt[tr], "r": r[tr]}).groupby("k")["r"].agg(["sum", "count"])
            enc = g["sum"] / (g["count"] + m)
            col[~tr] = pd.Series(kt[~tr]).map(enc).fillna(0).to_numpy()
        g = pd.DataFrame({"k": kt, "r": r}).groupby("k")["r"].agg(["sum", "count"])
        colt = pd.Series(ke).map(g["sum"] / (g["count"] + m)).fillna(0).to_numpy()
        C.append(col * p_oof); CT.append(colt * p_te)
    return np.column_stack(C), np.column_stack(CT)


def nested(A, C, y, folds):
    D = lambda a, c: np.c_[a, c, -c, np.ones(len(a)), -np.ones(len(a))]
    o = np.zeros(len(y))
    for f in range(5):
        tr = folds != f
        w, _ = nnls(D(A[tr], C[tr]), y[tr], maxiter=5000)
        o[~tr] = D(A[~tr], C[~tr]) @ w
    return rmse(y, np.clip(o, 1, None))


if __name__ == "__main__":
    tr, te = load_train(), load_test()
    y, folds = tr["price"].to_numpy(float), frozen_folds(len(tr))
    names = sorted(p[len(BANK) + 5:-4] for p in glob.glob(f"{BANK}/oof_*.npy"))
    A = np.column_stack([np.load(f"{BANK}/oof_{n}.npy") for n in names])
    p, pt = np.load(f"{BANK}/oof_{BASE}.npy"), np.load(f"{BANK}/test_{BASE}.npy")
    none = nested(A, np.zeros((len(y), 0)), y, folds)
    print(f"bank v2 stack {none:.4f}")
    rng = np.random.default_rng(0)
    for k in (1, 2, 3):
        ktr = [endings(tr[c], k) for c in NUM]
        kte = [endings(te[c], k) for c in NUM]
        C, _ = corr_columns(ktr, kte, p, pt, y, folds)
        scr = [rng.permutation(a) for a in ktr]
        Cs, _ = corr_columns(scr, kte, p, pt, y, folds)
        print(f"last {k} digits: stack + corrections {nested(A, C, y, folds):.4f} | scrambled control "
              f"{nested(A, Cs, y, folds):.4f}", flush=True)
