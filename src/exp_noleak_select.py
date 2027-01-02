"""Greedy backward bank elimination on the leak-free NNLS stack, nested check included."""
from __future__ import annotations
import numpy as np
from scipy.optimize import nnls
from src.exp_final_candidate import matrix
from src.metrics import rmse
from src.stack_lib import target
y, folds = target(); names, A, T = matrix()
names = np.array(names); pref = np.array([n.split("_")[0] for n in names])
iscorr_all = np.array([n.startswith("abicorr") for n in names])
BANKS = ["grd", "ved", "monya", "pjw", "naji", "abi", "abicorr", "own"]
def D(M, ic): return np.column_stack([M[:, ~ic], M[:, ic], -M[:, ic], np.ones(len(M)), -np.ones(len(M))])
def fit(mask, rows):
    ic = iscorr_all[mask]; w, _ = nnls(D(A[rows][:, mask], ic), y[rows], maxiter=5000); return w, ic
def cv(mask, rows, fl):
    o = np.zeros(rows.sum()); yy = y[rows]
    for f in np.unique(fl):
        tr = rows.copy(); tr[rows] = fl != f
        w, ic = fit(mask, tr); va = fl == f
        o[va] = D(A[rows][va][:, mask], ic) @ w
    return rmse(yy, np.clip(o, 1, None))
def select(rows, fl, verbose=False):
    banks = list(BANKS)
    mk = lambda bs: np.isin(pref, bs) & (names != "grd_stack")
    cur = cv(mk(banks), rows, fl)
    while len(banks) > 1:
        sc = {b: cv(mk([x for x in banks if x != b]), rows, fl) for b in banks}
        b, s = min(sc.items(), key=lambda kv: kv[1])
        if s > cur - 0.002: break
        banks.remove(b); cur = s
        if verbose: print(f"  drop {b}: {s:.4f}", flush=True)
    return banks, cur
allr = np.ones(len(y), bool)
banks, s = select(allr, folds, True)
print("selected on all folds:", banks, f"{s:.4f}")
# nested: select banks inside each outer fold
out = np.zeros(len(y))
for k in range(5):
    tr = folds != k
    bk, _ = select(tr, folds[tr])
    mask = np.isin(pref, bk) & (names != "grd_stack")
    w, ic = fit(mask, tr)
    out[folds == k] = D(A[folds == k][:, mask], ic) @ w
    print(f" outer {k}: {bk}", flush=True)
print(f"NESTED selection score {rmse(y, np.clip(out,1,None)):.4f}")
mask = np.isin(pref, banks) & (names != "grd_stack")
w, ic = fit(mask, allr)
nm = list(names[mask][~ic]) + [f"+{n}" for n in names[mask][ic]] + [f"-{n}" for n in names[mask][ic]] + ["+1", "-1"]
for n, c in sorted(zip(nm, w), key=lambda t: -t[1]):
    if c > 1e-6: print(f"   {n:40s} {c:.4f}")
