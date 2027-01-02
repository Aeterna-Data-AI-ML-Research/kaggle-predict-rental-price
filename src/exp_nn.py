"""Gamma-deviance MLP and a two-domain MLP (competition head + original head).

Inputs: quantile-normalised numerics (raw + basic + original priors in log),
embeddings for city, room type, day type. Log link, gamma deviance loss.
Usage: python -m src.exp_nn mlp|two_domain|ga2m
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer

from src.cv import frozen_folds
from src.exp_next import base_frames_cached, original_frame, score_and_log
from src.metrics import rmse
from src.paths import CAT_COLS

torch.set_num_threads(6)


def arrays(x: pd.DataFrame):
    num_cols = [c for c in x.columns if c not in CAT_COLS]
    num = x[num_cols].astype(float).copy()
    for c in num_cols:
        if c.startswith("orig_") and not c.endswith("_count"):
            num[c] = np.log(num[c])
    cat = np.column_stack([x[c].cat.codes.to_numpy() for c in CAT_COLS]).astype(np.int64)
    return num.to_numpy(np.float64), cat, num_cols


class Net(torch.nn.Module):
    def __init__(self, n_num, cards, heads=1, width=256):
        super().__init__()
        self.emb = torch.nn.ModuleList([torch.nn.Embedding(c + 1, 8) for c in cards])
        d = n_num + 8 * len(cards)
        self.body = torch.nn.Sequential(
            torch.nn.Linear(d, width), torch.nn.SiLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(width, width // 2), torch.nn.SiLU(), torch.nn.Dropout(0.05),
        )
        self.heads = torch.nn.Linear(width // 2, heads)

    def forward(self, xn, xc):
        z = torch.cat([xn] + [e(xc[:, i]) for i, e in enumerate(self.emb)], 1)
        return self.heads(self.body(z))  # log mean per head


def gamma_dev(logmu, y, w):
    return ((y * torch.exp(-logmu) + logmu) * w).sum() / w.sum()


def fit_predict(xn_tr, xc_tr, y_tr, dom_tr, w_tr, xn_va, xc_va, xn_te, xc_te, heads, seed, epochs=14, y_va=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cards = [int(max(xc_tr[:, i].max(), xc_va[:, i].max(), xc_te[:, i].max())) + 1 for i in range(xc_tr.shape[1])]
    net = Net(xn_tr.shape[1], cards, heads)
    with torch.no_grad():
        net.heads.bias.fill_(float(np.log(y_tr.mean())))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(y_tr) / 512))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)
    Xn, Xc, Y, D, W = T(xn_tr), T(xc_tr, torch.long), T(y_tr), T(dom_tr, torch.long), T(w_tr)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), 512):
            b = perm[i:i + 512]
            out = net(Xn[b], Xc[b])
            logmu = out.gather(1, D[b, None]).squeeze(1)
            loss = gamma_dev(logmu, Y[b], W[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        pv = torch.exp(net(T(xn_va), T(xc_va, torch.long))[:, 0]).numpy()
        pt = torch.exp(net(T(xn_te), T(xc_te, torch.long))[:, 0]).numpy()
    return pv.astype(float), pt.astype(float)


def run(two_domain: bool, seeds=(0, 1, 2), orig_w=0.5):
    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    xn_tr, xc_tr, _ = arrays(x_tr)
    xn_te, xc_te, _ = arrays(x_te)
    if two_domain:
        xo, yo = original_frame(extra)
        xn_o, xc_o, _ = arrays(xo)
    oof = np.zeros(len(y))
    test = np.zeros(len(x_te))
    name = "nn_two_domain" if two_domain else "nn_gamma_mlp"
    for f in range(5):
        tr, va = folds != f, folds == f
        fit_n = [xn_tr[tr]]
        fit_c = [xc_tr[tr]]
        fit_y = [y[tr]]
        fit_d = [np.zeros(tr.sum(), int)]
        fit_w = [np.ones(tr.sum())]
        if two_domain:
            fit_n.append(xn_o); fit_c.append(xc_o); fit_y.append(yo)
            fit_d.append(np.ones(len(yo), int)); fit_w.append(np.full(len(yo), orig_w))
        FN = np.vstack(fit_n)
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit(FN)
        tf = lambda a: np.nan_to_num(qt.transform(a), nan=0.0)
        a_n, v_n, t_n = tf(FN), tf(xn_tr[va]), tf(xn_te)
        pv_s, pt_s = [], []
        for s in seeds:
            t0 = time.time()
            pv, pt = fit_predict(a_n, np.vstack(fit_c), np.concatenate(fit_y), np.concatenate(fit_d),
                                 np.concatenate(fit_w), v_n, xc_tr[va], t_n, xc_te, 2 if two_domain else 1, 100 * f + s)
            pv_s.append(pv); pt_s.append(pt)
            print(f"  {name} fold {f} seed {s} {rmse(y[va], pv):.4f} avg {rmse(y[va], np.mean(pv_s, 0)):.4f} {time.time() - t0:.0f}s", flush=True)
        oof[va] = np.mean(pv_s, 0)
        test += np.mean(pt_s, 0) / 5
    score_and_log(name, oof, test, seeds=len(seeds))


def run_ga2m(n_bins=16, alpha=3.0):
    """Binned one-hot mains + all pairwise bin crosses, ridge on log price."""
    import scipy.sparse as sp
    from sklearn.linear_model import Ridge

    x_tr, x_te, extra, y = base_frames_cached()
    folds = frozen_folds(len(y))
    base = ["city", "room_type", "day_type", "person_capacity", "bedrooms", "dist", "metro_dist",
            "attr_index_norm", "rest_index_norm", "lng", "lat", "guest_satisfaction_overall",
            "cleanliness_rating", "host_is_superhost", "multi", "biz"]
    allx = pd.concat([x_tr[base], x_te[base]], ignore_index=True)
    codes = {}
    for c in base:
        if c in CAT_COLS:
            codes[c] = allx[c].cat.codes.to_numpy()
        elif allx[c].nunique() <= n_bins:
            codes[c] = pd.factorize(allx[c])[0]
        elif c in ("lng", "lat"):
            # bin coordinates within each city so bins are local
            codes[c] = allx.groupby("city", observed=True)[c].transform(
                lambda s: pd.qcut(s, n_bins, labels=False, duplicates="drop")).to_numpy().astype(int)
        else:
            codes[c] = pd.qcut(allx[c], n_bins, labels=False, duplicates="drop").to_numpy()
    blocks = []
    for c in base:
        blocks.append(codes[c])
    names = list(base)
    for i in range(len(base)):
        for j in range(i + 1, len(base)):
            a, b = codes[base[i]], codes[base[j]]
            blocks.append(a * (b.max() + 1) + b)
            names.append(base[i] + "*" + base[j])
    # city x (lng bin, lat bin) grid too
    blocks.append(pd.factorize(pd.MultiIndex.from_arrays([codes["city"], codes["lng"], codes["lat"]]))[0])
    rows = np.arange(len(allx))
    mats = []
    for g in blocks:
        g = pd.factorize(g)[0]
        mats.append(sp.csr_matrix((np.ones(len(g)), (rows, g)), shape=(len(g), g.max() + 1)))
    X = sp.hstack(mats).tocsr()
    n = len(y)
    Xtr, Xte = X[:n], X[n:]
    print(f"GA2M design {X.shape}", flush=True)
    ly = np.log(y)
    oof = np.zeros(n)
    test = np.zeros(Xte.shape[0])
    for f in range(5):
        tr, va = folds != f, folds == f
        m = Ridge(alpha=alpha, solver="sparse_cg", max_iter=400, tol=1e-5).fit(Xtr[tr], ly[tr])
        res = ly[tr] - m.predict(Xtr[tr])
        smear = np.mean(np.exp(res))  # log-normal bias fix, fitted on the train part
        oof[va] = np.exp(m.predict(Xtr[va])) * smear
        test += np.exp(m.predict(Xte)) * smear / 5
        print(f"  ga2m fold {f} {rmse(y[va], oof[va]):.4f}", flush=True)
    score_and_log(f"ga2m_pair_a{alpha}", oof, test, n_cols=int(X.shape[1]))


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key == "mlp":
            run(False)
        elif key == "two_domain":
            run(True)
        elif key == "ga2m":
            run_ga2m()
