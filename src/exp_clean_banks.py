"""Stacks that leave out banks whose OOF shows the neighbour-residual artifact."""
from __future__ import annotations

import numpy as np

from src.exp_next import EXP, log_result
from src.metrics import rmse
from src.stack_lib import nested_ridge, target
from src.stack_public_oof import load_members


def main():
    y, folds = target()
    members, exo, ext, _ = load_members(include_naji=True, include_abishek=True)
    def pref(n):
        return n.split("_")[0]
    sets = {
        "v9_like": lambda n: not (pref(n) == "abi" and n not in ("abi_blend_42", "abi_blend_mean")),
        "no_roman": lambda n: pref(n) != "roman" and not (pref(n) == "abi" and n not in ("abi_blend_42", "abi_blend_mean")),
        "no_roman_vedmore": lambda n: pref(n) not in ("roman", "vedmore") and not (pref(n) == "abi" and n not in ("abi_blend_42", "abi_blend_mean")),
        "no_roman_vedmore_abi": lambda n: pref(n) not in ("roman", "vedmore", "abi"),
        "clean_only": lambda n: pref(n) in ("own", "pjw", "grd", "monya", "naji", "ved"),
        "strict_clean": lambda n: pref(n) in ("own", "pjw"),
    }
    orig = np.load(EXP / "lgb_gamma_orig_w0.25_oof.npy"), np.load(EXP / "lgb_gamma_orig_w0.25_test.npy")
    for label, keep in sets.items():
        ms = [m for m in members if keep(m[0])]
        for with_corr in (False, True):
            A = np.column_stack([m[1] for m in ms] + [orig[0]] + ([exo] if with_corr else []))
            T = np.column_stack([m[2] for m in ms] + [orig[1]] + ([ext] if with_corr else []))
            oof, pred = nested_ridge(A, T, y, folds)
            sc = rmse(y, oof)
            name = f"stack_{label}{'_corr' if with_corr else ''}"
            np.save(EXP / f"{name}_test.npy", pred)
            np.save(EXP / f"{name}_oof.npy", oof)
            print(f"{name:34s} cols {A.shape[1]:3d} CV {sc:.4f}", flush=True)
            log_result({"name": name, "cv": sc, "n_cols": int(A.shape[1])})


if __name__ == "__main__":
    main()
