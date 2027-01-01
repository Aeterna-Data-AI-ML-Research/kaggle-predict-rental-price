"""Quick local EDA for Predict Rental Price. Prints tables, writes nothing with labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import load_original, load_test, load_train
from src.metrics import rmse
from src.paths import TARGET


def main() -> None:
    train = load_train()
    test = load_test()
    orig = load_original()

    print("shapes", {"train": train.shape, "test": test.shape, "original": orig.shape})
    print("\nprice describe")
    print(train[TARGET].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_string())
    print("original price describe")
    print(orig[TARGET].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_string())

    print("\nmissing train", int(train.isna().sum().sum()), "test", int(test.isna().sum().sum()))
    print("\ncity x day_type train")
    print(pd.crosstab(train["city"], train["day_type"]).to_string())
    print("\nroom_type")
    print(train["room_type"].value_counts().to_string())

    print("\nmean price by city")
    print(train.groupby("city")[TARGET].agg(["count", "mean", "std", "median"]).sort_values("mean").to_string())

    print("\nmean price by room_type")
    print(train.groupby("room_type")[TARGET].agg(["count", "mean", "std"]).to_string())

    y = train[TARGET].to_numpy()
    print("\nmean baseline RMSE", rmse(y, np.full_like(y, y.mean(), dtype=float)))
    print("median baseline RMSE", rmse(y, np.full_like(y, np.median(y), dtype=float)))
    city_mean = train.groupby("city")[TARGET].transform("mean")
    print("city-mean RMSE", rmse(y, city_mean))
    key = ["city", "room_type", "day_type"]
    grp = train.groupby(key)[TARGET].transform("mean")
    print("city+room+day mean RMSE", rmse(y, grp))

    err = (y - city_mean.to_numpy()) ** 2
    order = np.argsort(err)[::-1]
    top1 = order[: max(1, len(order) // 100)]
    print("share of squared error from worst 1% city-mean residuals", float(err[top1].sum() / err.sum()))

    print("\ntrain vs test city share")
    share = pd.concat(
        [
            train["city"].value_counts(normalize=True).rename("train"),
            test["city"].value_counts(normalize=True).rename("test"),
        ],
        axis=1,
    )
    print(share.to_string())

    print("\noriginal vs train mean price by city")
    cmp = pd.concat(
        [
            train.groupby("city")[TARGET].mean().rename("synth"),
            orig.groupby("city")[TARGET].mean().rename("real"),
        ],
        axis=1,
    )
    print(cmp.to_string())


if __name__ == "__main__":
    main()
