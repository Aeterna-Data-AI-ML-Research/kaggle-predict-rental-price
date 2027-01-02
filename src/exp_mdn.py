"""Mixture-density price network (price NN for the OOF bank).

Idea credit: Roman M (helloromiro), "S7E1 | Interactive OOF Blend Lab", who
showed that a mixture density network over log-normal components helps a
strong stack despite a weak single score; mixture density networks follow
Bishop (1994). Code written from scratch.

- Output per domain: K log-normal components for price (logits, locations,
  log-scales). Loss: negative log-likelihood of log(price) + gamma deviance
  of the mixture mean (the mean is what RMSE scores).
- Two domains: competition rows and original listings (weight 0.5), each with
  its own output layer on a shared body. Only the competition head predicts.
- Exponential moving average of weights; several seeds averaged in price.

Usage: python -m src.exp_mdn [smoke]
"""
from __future__ import annotations

import copy
import sys
import time

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

from src.cv import frozen_folds
from src.exp_next import base_frames_cached, original_frame, save
from src.exp_nn import arrays
from src.metrics import rmse

torch.set_num_threads(4)
K = 3
SCALE = 250.0


class MDN(torch.nn.Module):
    def __init__(self, n_num, cards, width=192, domains=2):
        super().__init__()
        self.emb = torch.nn.ModuleList([torch.nn.Embedding(c + 1, 8) for c in cards])
        d = n_num + 8 * len(cards)
        layers = []
        for i in range(3):
            layers += [torch.nn.Linear(d if i == 0 else width, width), torch.nn.SiLU(), torch.nn.Dropout(0.05)]
        self.body = torch.nn.Sequential(*layers)
        self.out = torch.nn.Linear(width, domains * 3 * K)
        self.domains = domains

    def forward(self, xn, xc):
        z = torch.cat([xn] + [e(xc[:, i]) for i, e in enumerate(self.emb)], 1)
        o = self.out(self.body(z)).view(-1, self.domains, 3, K)
        logit, loc, logs = o[:, :, 0], o[:, :, 1], o[:, :, 2].clamp(-3.0, 0.7)
        return logit, loc, logs


def mixture_mean(logit, loc, logs):
    # E[price/SCALE] = sum_k pi_k exp(loc_k + s_k^2 / 2)
    return (torch.softmax(logit, -1) * torch.exp(loc + 0.5 * torch.exp(2 * logs))).sum(-1)


def loss_fn(logit, loc, logs, ys, w):
    ly = torch.log(ys)[:, None]
    comp = -0.5 * ((ly - loc) / torch.exp(logs)) ** 2 - logs - 0.9189385
    nll = -(torch.logsumexp(torch.log_softmax(logit, -1) + comp, -1) - ly[:, 0])
    mu = mixture_mean(logit, loc, logs).clamp(1e-3, 1e3)
    gdev = ys / mu + torch.log(mu)
    return ((nll + 2.0 * gdev) * w).sum() / w.sum()


def fit_predict(Xn, Xc, ys, dom, w, Vn, Vc, Tn, Tc, cards, seed, epochs=30, bs=1024):
    torch.manual_seed(seed)
    net = MDN(Xn.shape[1], cards)
    with torch.no_grad():
        net.out.bias.view(net.domains, 3, K)[:, 1] = float(np.log(ys.mean())) - 0.3 + torch.linspace(-0.6, 0.6, K)
        net.out.bias.view(net.domains, 3, K)[:, 2] = -0.5
    ema = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(ys) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.2)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)
    Xn, Xc, Y, D, W = T(Xn), T(Xc, torch.long), T(ys), T(dom, torch.long), T(w)
    idx = torch.arange(len(Y))
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), bs):
            b = perm[i:i + bs]
            logit, loc, logs = net(Xn[b], Xc[b])
            sel = D[b]
            r = idx[: len(b)]
            loss = loss_fn(logit[r, sel], loc[r, sel], logs[r, sel], Y[b], W[b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(0.998).add_(pn, alpha=0.002)
    ema.eval()
    with torch.no_grad():
        pv = mixture_mean(*[t[:, 0] for t in ema(T(Vn), T(Vc, torch.long))]).numpy() * SCALE
        pt = mixture_mean(*[t[:, 0] for t in ema(T(Tn), T(Tc, torch.long))]).numpy() * SCALE
    return pv.astype(float), pt.astype(float)


def rich_arrays():
    """Base features + position in city + value counts + trailing digits (exp_bank2)."""
    from src.exp_bank2 import frames
    a, b, c, yo, y = frames(["counts", "place", "digits"])
    out = []
    for d in (a, b, c):
        d = d.drop(columns=["is_original"])
        out.append(arrays(d)[:2])
    return out, yo, y


def run(seeds=(0, 1, 2), orig_w=0.5, epochs=30, folds_to_run=range(5), name="mdn_price_two_domain", rich=False):
    if rich:
        ((xn_tr, xc_tr), (xn_te, xc_te), (xn_o, xc_o)), yo, y = rich_arrays()
        x_te = xn_te
    else:
        x_tr, x_te, extra, y = base_frames_cached()
        xn_tr, xc_tr, _ = arrays(x_tr)
        xn_te, xc_te, _ = arrays(x_te)
        xo, yo = original_frame(extra)
        xn_o, xc_o, _ = arrays(xo)
    folds = frozen_folds(len(y))
    cards = [int(max(xc_tr[:, i].max(), xc_te[:, i].max(), xc_o[:, i].max())) + 1 for i in range(xc_tr.shape[1])]
    oof, test = np.zeros(len(y)), np.zeros(len(x_te))
    for f in folds_to_run:
        tr, va = folds != f, folds == f
        FN = np.vstack([xn_tr[tr], xn_o])
        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit(FN)
        tf = lambda a: np.nan_to_num(qt.transform(a), nan=0.0)
        Xn, Vn, Tn = tf(FN), tf(xn_tr[va]), tf(xn_te)
        Xc = np.vstack([xc_tr[tr], xc_o])
        ys = np.r_[y[tr], yo] / SCALE
        dom = np.r_[np.zeros(tr.sum(), int), np.ones(len(yo), int)]
        w = np.r_[np.ones(tr.sum()), np.full(len(yo), orig_w)]
        pvs, pts = [], []
        for s in seeds:
            t0 = time.time()
            pv, pt = fit_predict(Xn, Xc, ys, dom, w, Vn, xc_tr[va], Tn, xc_te, cards, 100 * f + s, epochs)
            pvs.append(pv); pts.append(pt)
            print(f"  mdn fold {f} seed {s} {rmse(y[va], pv):.4f} avg {rmse(y[va], np.mean(pvs, 0)):.4f} "
                  f"{time.time() - t0:.0f}s", flush=True)
        oof[va] = np.mean(pvs, 0)
        test += np.mean(pts, 0) / 5
    if list(folds_to_run) == list(range(5)):
        save(name, oof, test)
        print(f"{name} single {rmse(y, oof):.4f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        run(seeds=(0,), epochs=6, folds_to_run=[0])
    elif sys.argv[1:] == ["rich"]:
        run(seeds=(0, 1, 2, 3), epochs=44, name="mdn_price_rich", rich=True)
    else:
        run()
