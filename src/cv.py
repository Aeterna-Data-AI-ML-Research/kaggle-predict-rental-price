from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import KFold

N_SPLITS = 5
# RENT_SPLIT picks another KFold seed for multi-split runs (default: frozen 42).
SEED = int(os.environ.get("RENT_SPLIT", 42))


def frozen_folds(n_rows: int, n_splits: int = N_SPLITS, seed: int = SEED) -> np.ndarray:
    """Fold id for every train row. Matches the public KFold(5, shuffle=True, seed 42)."""
    folds = np.empty(n_rows, dtype=np.int8)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(kf.split(np.arange(n_rows))):
        folds[val_idx] = fold
    return folds
