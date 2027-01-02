"""How optimistic is early stopping on the scored fold? One model, split 42.

Trains each fold for a fixed number of rounds, records the validation RMSE curve, then scores:
  es:     prediction at the fold's own best iteration (what the bank does)
  honest: prediction at the argmin of the summed curves of the OTHER four folds
Usage: python -m src.exp_es_optimism
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.cv import N_SPLITS, frozen_folds
from src.exp_next import LGB_GAMMA, base_frames_cached, original_frame
from src.metrics import rmse
from src.paths import CAT_COLS

ROUNDS = 800
x_tr, x_te, extra, y = base_frames_cached()
xo, yo = original_frame(extra)
a, b, c = x_tr.copy(), x_te.copy(), xo.copy()
a["is_original"], b["is_original"], c["is_original"] = 0, 0, 1
folds = frozen_folds(len(y))
curves, preds = [], []
for f in range(N_SPLITS):
    tr, va = folds != f, folds == f
    X = pd.concat([a.loc[tr], c], ignore_index=True)
    W = np.r_[np.ones(tr.sum()), np.full(len(yo), 0.25)]
    m = lgb.train(LGB_GAMMA, lgb.Dataset(X, np.r_[y[tr], yo], weight=W, categorical_feature=CAT_COLS),
                  num_boost_round=ROUNDS)
    Xv = a.loc[va]
    P = np.stack([np.clip(m.predict(Xv, num_iteration=i), 1, None) for i in range(25, ROUNDS + 1, 25)])
    curves.append(np.sqrt(((P - y[va]) ** 2).mean(1))); preds.append(P)
    print(f"fold {f} best it {25 * (curves[-1].argmin() + 1)} rmse {curves[-1].min():.4f}", flush=True)
es, hon = np.zeros(len(y)), np.zeros(len(y))
for f in range(N_SPLITS):
    va = folds == f
    es[va] = preds[f][curves[f].argmin()]
    other = sum(curves[g] ** 2 * (folds == g).sum() for g in range(N_SPLITS) if g != f)
    i = other.argmin(); hon[va] = preds[f][i]
    print(f"fold {f}: own best {25 * (curves[f].argmin() + 1)}, from other folds {25 * (i + 1)}")
print(f"es OOF {rmse(y, es):.4f}  honest OOF {rmse(y, hon):.4f}  optimism {rmse(y, hon) - rmse(y, es):.4f}")
