"""goodpjw-style group effects on the v9 stack residual, in log space.

All value families fitted at once by backfitting ridge, nested on the KF42 folds.
Tested two ways: multiply the stack by exp(effect), and add the corrected stack
as one more column of the ridge stack.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import load_test, load_train
from src.exp_next import log_result, save
from src.metrics import rmse
from src.stack_lib import add_to_stack, target, v9_stack

GEO = dict(lng=3, lat=3, metro_dist=3, dist=3, attr_index_norm=2, rest_index_norm=2)


def families(all_df: pd.DataFrame, geo_round: dict) -> dict[str, np.ndarray]:
    d = all_df.assign(
        host=all_df.multi + 2 * all_df.biz,
        cap=all_df.person_capacity,
        room=all_df.room_type,
        rate=all_df.guest_satisfaction_overall,
    )
    for k, r in geo_round.items():
        d[k] = d[k].round(r)
    fams = ["rate", "city rate", "city room rate", "city host rate", "city room bedrooms rate", "cap bedrooms rate"]
    for k in geo_round:
        fams += [k, f"city {k}", f"city room {k}", f"city bedrooms {k}", f"city room bedrooms {k}"]
    out = {}
    for f in fams:
        cols = f.split()
        if len(cols) == 1:
            out[f] = pd.factorize(d[cols[0]])[0]
        else:
            out[f] = pd.factorize(pd.MultiIndex.from_frame(d[cols]))[0]
    return out


def fit_effects(resid, w, groups, penalty, rounds=6, size=None):
    size = size or [g.max() + 1 for g in groups]
    W = [np.bincount(g, w, m) for g, m in zip(groups, size)]
    U = [np.zeros(m) for m in size]
    left = resid.copy()
    for _ in range(rounds):
        for i, g in enumerate(groups):
            left += U[i][g]
            U[i] = np.bincount(g, w * left, size[i]) / (W[i] + penalty)
            left -= U[i][g]
    return U


def nested_effects(anchor_all, y, folds, groups_all, penalty, clip=1.0, weight="price"):
    n = len(y)
    effect = np.zeros(len(anchor_all))
    for k in range(6):
        fit = np.flatnonzero(folds != k) if k < 5 else np.arange(n)
        use = np.flatnonzero(folds == k) if k < 5 else np.arange(n, len(anchor_all))
        r = np.clip(np.log(y[fit]) - np.log(anchor_all[fit]), -clip, clip)
        # price-weighted: log errors on dear flats cost more RMSE
        w = anchor_all[fit] / anchor_all[fit].mean() if weight == "price" else np.ones(len(fit))
        gs = [g[fit] for g in groups_all]
        U = fit_effects(r, w, gs, penalty, size=[g.max() + 1 for g in groups_all])
        effect[use] = sum(u[g[use]] for u, g in zip(U, groups_all))
    return effect


def main():
    y, folds = target()
    anc, anc_t = v9_stack()
    n = len(y)
    tr, te = load_train(), load_test()
    cols = [c for c in te.columns if c != "id"]
    all_df = pd.concat([tr[cols], te[cols]], ignore_index=True)
    anchor_all = np.r_[anc, anc_t]
    base = rmse(y, anc)
    print(f"v9 anchor {base:.4f}", flush=True)
    best = None
    for geo_name, geo in [("r3", GEO), ("r2", {k: max(v - 1, 1) for k, v in GEO.items()})]:
        fams = families(all_df, geo)
        groups = list(fams.values())
        for weight in ("price", "flat"):
            for pen in (2000, 5000, 10000, 20000, 50000):
                e = nested_effects(anchor_all, y, folds, groups, pen, weight=weight)
                fixed = anchor_all * np.exp(e)
                mult = rmse(y, fixed[:n])
                # half-strength too
                half = rmse(y, (anchor_all * np.exp(0.5 * e))[:n])
                stack, _, _ = add_to_stack([fixed[:n]], [fixed[n:]])
                name = f"effects_{geo_name}_{weight}_p{pen}"
                print(f"{name:32s} mult {mult:.4f} half {half:.4f} v9+col {stack:.4f}", flush=True)
                log_result({"name": name, "anchor": base, "mult": mult, "half": half, "stack_add": stack})
                for label, sc in (("mult", mult), ("half", half), ("col", stack)):
                    if best is None or sc < best[0]:
                        best = (sc, name, label, fixed)
    sc, name, label, fixed = best
    print(f"BEST {name} {label} {sc:.4f} vs anchor {base:.4f}", flush=True)
    save("effects_best_fixed", fixed[:n], fixed[n:])


if __name__ == "__main__":
    main()
