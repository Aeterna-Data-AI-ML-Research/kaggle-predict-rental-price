"""Equal-weight blend of saved test predictions. Weights are not fit on public LB."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.metrics import rmse
from src.paths import ID_COL, LOGS, OOF, SUBMISSIONS, TARGET

MODELS = ["lgb_raw", "lgb_log", "lgb_log_orig", "xgb_raw", "xgb_orig"]


def main() -> None:
    oofs = {m: pd.read_csv(OOF / f"{m}_oof.csv") for m in MODELS}
    tests = {m: pd.read_csv(OOF / f"{m}_test.csv") for m in MODELS}
    y = oofs[MODELS[0]][TARGET].to_numpy()
    oof_pred = np.mean([oofs[m]["pred"].to_numpy() for m in MODELS], axis=0)
    test_pred = np.mean([tests[m]["pred"].to_numpy() for m in MODELS], axis=0)
    cv = rmse(y, oof_pred)
    print(f"equal blend OOF RMSE {cv:.5f} members {MODELS}")

    ids = tests[MODELS[0]][ID_COL]
    sub_path = SUBMISSIONS / "blend_equal5.csv"
    pd.DataFrame({ID_COL: ids, TARGET: test_pred}).to_csv(sub_path, index=False)
    pd.DataFrame({ID_COL: oofs[MODELS[0]][ID_COL], "pred": oof_pred, TARGET: y}).to_csv(
        OOF / "blend_equal5_oof.csv", index=False
    )
    result = {
        "name": "blend_equal5",
        "members": MODELS,
        "cv_rmse": cv,
        "submission": str(sub_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "blend_equal5.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
