"""Measure group corrections on the current blend and a public stack."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.cv import frozen_folds
from src.data import load_test, load_train
from src.group_correct import group_correct
from src.metrics import rmse
from src.paths import LOGS, OOF


def main() -> None:
    train = load_train()
    test = load_test()
    y = train["price"].to_numpy(float)
    folds = frozen_folds(len(train))
    own_oof = pd.read_csv(OOF / "gamma_blend_oof.csv")["pred"].to_numpy(float)
    own_test = pd.read_csv("submissions/gamma_blend.csv")["price"].to_numpy(float)
    results = {"own_blend": rmse(y, own_oof)}
    for penalty in (200, 500, 1000, 2000):
        oof_c, _, _ = group_correct(train, test, y, own_oof, own_test, folds, penalty=penalty)
        results[f"own_group_{penalty}"] = rmse(y, oof_c)
        print(f"own penalty {penalty}: {results[f'own_group_{penalty}']:.5f}", flush=True)

    stack_path = "/tmp/stack_oof.npy"
    try:
        stack_oof = np.load(stack_path)
        stack_test = np.load("/tmp/stack_test.npy")
        results["stack"] = rmse(y, stack_oof)
        for penalty in (500, 1000, 2000):
            oof_c, test_c, _ = group_correct(train, test, y, stack_oof, stack_test, folds, penalty=penalty)
            results[f"stack_group_{penalty}"] = rmse(y, oof_c)
            print(f"stack penalty {penalty}: {results[f'stack_group_{penalty}']:.5f}", flush=True)
            if penalty == 1000:
                np.save("/tmp/stack_group_oof.npy", oof_c)
                np.save("/tmp/stack_group_test.npy", test_c)
    except FileNotFoundError:
        print("stack arrays missing", flush=True)

    LOGS.mkdir(parents=True, exist_ok=True)
    out = LOGS / "group_correct.json"
    out.write_text(json.dumps({"created_at": datetime.now(timezone.utc).isoformat(), "results": results}, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
