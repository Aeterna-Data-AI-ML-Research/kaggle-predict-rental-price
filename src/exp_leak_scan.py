"""Find stack columns that are per-fold linear combinations of other columns (nested-stack leak)."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LinearRegression
from src.exp_final_candidate import matrix
from src.stack_lib import target
y, folds = target(); names, A, T = matrix()
rows = []
for j, n in enumerate(names):
    if n.startswith("abicorr"): continue
    others = [i for i in range(len(names)) if i != j and not names[i].startswith("abicorr")]
    # same-bank others only (a stack combines its own bank's models)
    bank = n.split("_")[0]
    same = [i for i in others if names[i].split("_")[0] == bank]
    if len(same) < 2: continue
    Xo, Xt = A[:, same], T[:, same]
    g = LinearRegression().fit(Xo, A[:, j])
    glob = (A[:, j] - g.predict(Xo)).std()
    per = np.mean([(A[folds==f, j] - LinearRegression().fit(Xo[folds==f], A[folds==f, j]).predict(Xo[folds==f])).std() for f in range(5)])
    tst = (T[:, j] - LinearRegression().fit(Xt, T[:, j]).predict(Xt)).std()
    rows.append((n, glob, per, tst))
for n, g, p, t in sorted(rows, key=lambda r: r[2]):
    flag = "  <-- per-fold exact combo" if p < 0.05 * max(g, 1e-9) and g > 0.2 else ""
    print(f"{n:36s} OOF global {g:7.3f} per-fold {p:7.3f} test {t:7.3f}{flag}")
