"""Nested ridge stack of public KF42 OOF banks plus this project's models."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.cv import frozen_folds
from src.data import load_test, load_train
from src.metrics import rmse
from src.paths import LOGS, OOF, ROOT, SUBMISSIONS

BANKS = Path("/tmp/kaggle-oof-banks")


def _add(members, name, oof, test, n, n_test):
    oof = np.asarray(oof, float).ravel()
    test = np.asarray(test, float).ravel()
    if oof.shape != (n,) or test.shape != (n_test,):
        print("skip shape", name, oof.shape, test.shape, flush=True)
        return
    if not (np.isfinite(oof).all() and np.isfinite(test).all()):
        print("skip nan", name, flush=True)
        return
    members.append((name, oof, test))


def load_members(include_naji: bool = True, include_abishek: bool = True):
    train = load_train()
    test = load_test()
    n, n_test = len(train), len(test)
    members = []

    for name in ["lgb_gamma", "xgb_gamma", "cat_tweedie"]:
        _add(
            members,
            f"own_{name}",
            pd.read_csv(OOF / f"{name}_oof.csv")["pred"],
            pd.read_csv(OOF / f"{name}_test.csv")["pred"],
            n,
            n_test,
        )
    _add(
        members,
        "own_gamma_blend",
        pd.read_csv(OOF / "gamma_blend_oof.csv")["pred"],
        pd.read_csv(SUBMISSIONS / "gamma_blend.csv")["price"],
        n,
        n_test,
    )

    rk = pd.read_csv(BANKS / "helloromiro_rental-price-oof-distributions" / "oof_kfold42.csv")
    for c in rk.columns:
        if c in ("row", "fold"):
            continue
        _add(members, f"roman_{c}", rk[c].to_numpy()[:n], rk[c].to_numpy()[n:], n, n_test)

    g = BANKS / "generaterealdata_s7e1-rental-price-oof-library"
    _add(members, "grd_stack", np.load(g / "stack_oof.npy"), np.load(g / "stack_test.npy"), n, n_test)
    for p in sorted(g.glob("oof_*.npy")):
        t = g / f"test_{p.stem[4:]}.npy"
        if t.exists():
            _add(members, f"grd_{p.stem[4:]}", np.load(p), np.load(t), n, n_test)

    v = BANKS / "vedant26s_rental-price-oof-bank"
    for folder, pref in [(v, "ved_"), (v / "more", "vedmore_")]:
        for p in sorted(folder.glob("oof_*.npy")):
            t = folder / f"test_{p.stem[4:]}.npy"
            if t.exists():
                _add(members, pref + p.stem[4:], np.load(p), np.load(t), n, n_test)

    m = BANKS / "monya1_s7e1-own-kf42-soft-bands-catboost-nn"
    for p in sorted(m.glob("oof_*.npy")):
        t = m / f"test_{p.stem[4:]}.npy"
        if t.exists():
            _add(members, f"monya_{p.stem[4:]}", np.load(p), np.load(t), n, n_test)

    gp = BANKS / "goodpjw2008_s7e1-power-loss-two-domain-oof"
    for p in sorted(gp.glob("oof_*.npy")):
        t = gp / f"test_{p.stem[4:]}.npy"
        if t.exists():
            _add(members, f"pjw_{p.stem[4:]}", np.load(p), np.load(t), n, n_test)

    if include_naji:
        nj_o = pd.read_csv(BANKS / "najiama_oof-and-test-predictions-rental-price" / "oof_blend_01.csv")
        nj_t = pd.read_csv(BANKS / "najiama_oof-and-test-predictions-rental-price" / "test_blend_01.csv")
        _add(members, "naji_blend", nj_o["price"], nj_t["price"], n, n_test)

    extras_oof = extras_test = None
    extra_names = []
    if include_abishek:
        a = BANKS / "abishek9324_predict-rental-price-s7e1-oof-3-splits"
        oof = pd.read_parquet(a / "oof.parquet")
        tes = pd.read_parquet(a / "test.parquet")
        for c in oof.columns:
            if c.endswith("__42"):
                _add(members, f"abi_{c[:-4]}", oof[c], tes[c], n, n_test)
        bo = pd.read_parquet(a / "blend_oof.parquet")
        bt = pd.read_parquet(a / "blend_test.parquet")
        _add(members, "abi_blend_42", bo["split_42"], bt["split_42"], n, n_test)
        _add(members, "abi_blend_mean", bo["mean"], bt["mean"], n, n_test)
        co = pd.read_parquet(a / "corrections_oof.parquet")
        ct = pd.read_parquet(a / "corrections_test.parquet")
        extra_names = [c for c in co.columns if c.endswith("__42")]
        extras_oof = co[extra_names].to_numpy(float)
        extras_test = ct[extra_names].to_numpy(float)

    return members, extras_oof, extras_test, extra_names


def nested_ridge(A, T, y, folds, alpha):
    oof = np.zeros(len(y))
    pred = np.zeros(len(T))
    for f in range(5):
        tr, va = folds != f, folds == f
        model = Ridge(alpha=alpha, fit_intercept=True).fit(A[tr], y[tr])
        oof[va] = model.predict(A[va])
        pred += model.predict(T) / 5.0
    oof = np.clip(oof, 1.0, None)
    pred = np.clip(pred, 1.0, None)
    return oof, pred, rmse(y, oof)


def main() -> None:
    train = load_train()
    y = train["price"].to_numpy(float)
    folds = frozen_folds(len(train))
    results = {}
    best = None

    configs = [
        ("licensed_no_naji", False, True),
        ("all_banks", True, True),
        ("no_abishek", True, False),
    ]
    for label, naji, abi in configs:
        members, exo, ext, extra_names = load_members(include_naji=naji, include_abishek=abi)
        names = [m[0] for m in members]
        A = np.column_stack([m[1] for m in members])
        T = np.column_stack([m[2] for m in members])
        print(f"\n== {label} models={len(names)} ==", flush=True)
        for alpha in (300, 1000, 3000, 10000):
            oof, pred, score = nested_ridge(A, T, y, folds, alpha)
            print(f"  ridge a={alpha} {score:.5f}", flush=True)
            results[f"{label}_a{alpha}"] = score
            if best is None or score < best[0]:
                best = (score, label, alpha, False, oof, pred, names, extra_names)
        if exo is not None:
            A2 = np.column_stack([A, exo])
            T2 = np.column_stack([T, ext])
            for alpha in (300, 1000, 3000, 10000):
                oof, pred, score = nested_ridge(A2, T2, y, folds, alpha)
                print(f"  ridge+corr a={alpha} {score:.5f}", flush=True)
                results[f"{label}_corr_a{alpha}"] = score
                if score < best[0]:
                    best = (score, label, alpha, True, oof, pred, names, extra_names)

    score, label, alpha, used_corr, oof, pred, names, extra_names = best
    print(f"\nBEST {score:.5f} {label} alpha={alpha} corr={used_corr}", flush=True)
    OOF.mkdir(parents=True, exist_ok=True)
    np.save(OOF / "stack_oof.npy", oof)
    np.save(OOF / "stack_test.npy", pred)
    pd.DataFrame({"id": train["id"], "pred": oof, "price": y}).to_csv(OOF / "stack_oof.csv", index=False)
    sub = pd.DataFrame({"id": load_test()["id"], "price": pred})
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    sub.to_csv(SUBMISSIONS / "stack_public.csv", index=False)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "best": {"cv": score, "label": label, "alpha": alpha, "corrections": used_corr},
        "n_models": len(names),
        "results": results,
        "models": names,
        "corrections": extra_names if used_corr else [],
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "stack_public.json").write_text(json.dumps(payload, indent=2))
    print("wrote", ROOT / "logs" / "stack_public.json", flush=True)


if __name__ == "__main__":
    main()
