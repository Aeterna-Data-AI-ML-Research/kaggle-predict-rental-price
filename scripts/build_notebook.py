"""Build the public Kaggle notebook from the cells below."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "s7e1-cv-first-gbdt-blend" / "s7e1-rental-price-cv-first-gbdt-blend.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


CELLS = [
    md(
        """# S7E1 Rental Price | CV-first GBDT blend

Playground Series S7E1: predict short-term rental `price` in 10 European cities.
The metric is RMSE.

This notebook is the competition submission path for this project. It trains
from the competition files, writes `submission.csv`, and is meant to be scored
from this notebook's output.

## What it does

1. Loads `train.csv` / `test.csv`.
2. Joins leak-safe price priors from the public original listings
   ([Gyódi & Nawaro, 2021](https://doi.org/10.5281/zenodo.4446043),
   republished as
   [European Short-Term Rental Prices - Original Data](https://www.kaggle.com/datasets/aaravagarwal411/rental-prices-europe-original)).
3. Trains LightGBM, XGBoost, and CatBoost on frozen
   `KFold(5, shuffle=True, random_state=42)`.
4. Blends the three models with weights fit on out-of-fold predictions.
5. Writes `/kaggle/working/submission.csv`.

Public leaderboard RMSE is currently much lower than 5-fold CV because the
public split is about 20% of test and looks like an easy draw. Model choice
follows CV.

Competition data stay on Kaggle. This notebook does not redistribute
`train.csv` or `test.csv`.
"""
    ),
    code(
        """from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

SEED = 42
N_SPLITS = 5
TARGET = "price"
ID_COL = "id"
CAT_COLS = ["city", "day_type", "room_type"]
FEATURE_COLS = [
    "city", "day_type", "room_type", "person_capacity", "host_is_superhost",
    "multi", "biz", "cleanliness_rating", "guest_satisfaction_overall",
    "bedrooms", "dist", "metro_dist", "attr_index_norm", "rest_index_norm",
    "lng", "lat",
]


def find_file(name: str) -> Path:
    roots = [Path("/kaggle/input"), Path("data"), Path("external"), Path(".")]
    for root in roots:
        if root.exists():
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(name)


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


print("train", find_file("train.csv"))
print("test", find_file("test.csv"))
print("original", find_file("rental_prices_original.csv"))
"""
    ),
    md("## Load data and original-listing priors"),
    code(
        """train = pd.read_csv(find_file("train.csv"))
test = pd.read_csv(find_file("test.csv"))
orig = pd.read_csv(find_file("rental_prices_original.csv"))
print(train.shape, test.shape, orig.shape)
print(train[TARGET].describe()[["mean", "std", "min", "max"]])
"""
    ),
    code(
        """def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["bedrooms_per_person"] = out["bedrooms"] / out["person_capacity"].clip(lower=1)
    out["dist_plus_metro"] = out["dist"] + out["metro_dist"]
    out["attr_rest"] = out["attr_index_norm"] * out["rest_index_norm"]
    out["rating_gap"] = out["guest_satisfaction_overall"] - 10 * out["cleanliness_rating"]
    out["is_weekend"] = (out["day_type"] == "weekends").astype(np.int8)
    out["is_entire"] = (out["room_type"] == "Entire home/apt").astype(np.int8)
    out["log_dist"] = np.log1p(out["dist"].clip(lower=0))
    out["log_metro"] = np.log1p(out["metro_dist"].clip(lower=0))
    return out


def original_priors(orig_df: pd.DataFrame) -> dict:
    keys = {
        "city": ["city"],
        "city_day": ["city", "day_type"],
        "city_room": ["city", "room_type"],
        "city_room_day": ["city", "room_type", "day_type"],
        "city_bed": ["city", "bedrooms"],
    }
    tables = {}
    for name, cols in keys.items():
        g = orig_df.groupby(cols, dropna=False)["price"].agg(["mean", "median", "count"]).reset_index()
        tables[name] = g.rename(columns={
            "mean": f"orig_{name}_mean",
            "median": f"orig_{name}_median",
            "count": f"orig_{name}_count",
        })
    return tables


def join_original_priors(df: pd.DataFrame, tables: dict) -> pd.DataFrame:
    out = df.copy()
    joins = {
        "city": ["city"],
        "city_day": ["city", "day_type"],
        "city_room": ["city", "room_type"],
        "city_room_day": ["city", "room_type", "day_type"],
        "city_bed": ["city", "bedrooms"],
    }
    for name, cols in joins.items():
        out = out.merge(tables[name], on=cols, how="left")
    return out


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    extra = [
        "bedrooms_per_person", "dist_plus_metro", "attr_rest", "rating_gap",
        "is_weekend", "is_entire", "log_dist", "log_metro",
    ]
    extra += [c for c in df.columns if c.startswith("orig_")]
    cols = FEATURE_COLS + extra
    return df[cols].copy()


orig_keep = [c for c in FEATURE_COLS + [TARGET] if c in orig.columns]
orig = orig[orig_keep].copy()
orig["bedrooms"] = orig["bedrooms"].astype(int)

train_fe = join_original_priors(add_basic_features(train), original_priors(orig))
test_fe = join_original_priors(add_basic_features(test), original_priors(orig))
X = model_frame(train_fe)
X_test = model_frame(test_fe)
y = train[TARGET].to_numpy()

X_lgb = X.copy()
X_test_lgb = X_test.copy()
cats = {c: sorted(set(X[c].astype(str)) | set(X_test[c].astype(str))) for c in CAT_COLS}
for c in CAT_COLS:
    X_lgb[c] = pd.Categorical(X_lgb[c].astype(str), categories=cats[c])
    X_test_lgb[c] = pd.Categorical(X_test_lgb[c].astype(str), categories=cats[c])

X_cb = X.copy()
X_test_cb = X_test.copy()
for c in CAT_COLS:
    X_cb[c] = X_cb[c].astype(str)
    X_test_cb[c] = X_test_cb[c].astype(str)

print("n_features", X.shape[1])
print(X.head(2))
"""
    ),
    md("## Frozen 5-fold models"),
    code(
        """kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof = {name: np.zeros(len(X)) for name in ["lgb", "xgb", "cat"]}
pred_test = {name: np.zeros(len(X_test)) for name in ["lgb", "xgb", "cat"]}

for fold, (tr, va) in enumerate(kf.split(X)):
    print(f"\\n===== fold {fold} =====")

    lgb = LGBMRegressor(
        n_estimators=4000, learning_rate=0.05, num_leaves=63, min_child_samples=40,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
    )
    lgb.fit(
        X_lgb.iloc[tr], y[tr],
        eval_set=[(X_lgb.iloc[va], y[va])],
        categorical_feature=CAT_COLS,
        callbacks=[early_stopping(100, verbose=False), log_evaluation(0)],
    )
    oof["lgb"][va] = lgb.predict(X_lgb.iloc[va])
    pred_test["lgb"] += lgb.predict(X_test_lgb) / N_SPLITS
    print("lgb", rmse(y[va], oof["lgb"][va]), "best", lgb.best_iteration_)

    xgb = XGBRegressor(
        n_estimators=4000, learning_rate=0.03, max_depth=8, min_child_weight=8,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, tree_method="hist",
        enable_categorical=True, random_state=SEED, n_jobs=-1,
        early_stopping_rounds=150,
    )
    X_xgb_tr = X_lgb.iloc[tr]
    X_xgb_va = X_lgb.iloc[va]
    xgb.fit(X_xgb_tr, y[tr], eval_set=[(X_xgb_va, y[va])], verbose=False)
    oof["xgb"][va] = xgb.predict(X_xgb_va)
    pred_test["xgb"] += xgb.predict(X_test_lgb) / N_SPLITS
    print("xgb", rmse(y[va], oof["xgb"][va]), "best", xgb.best_iteration)

    cat = CatBoostRegressor(
        loss_function="RMSE", iterations=2500, learning_rate=0.05, depth=8,
        l2_leaf_reg=3, random_seed=SEED, od_type="Iter", od_wait=80, verbose=False,
    )
    cat.fit(
        Pool(X_cb.iloc[tr], y[tr], cat_features=CAT_COLS),
        eval_set=Pool(X_cb.iloc[va], y[va], cat_features=CAT_COLS),
        use_best_model=True,
    )
    oof["cat"][va] = cat.predict(X_cb.iloc[va])
    pred_test["cat"] += cat.predict(X_test_cb) / N_SPLITS
    print("cat", rmse(y[va], oof["cat"][va]), "best", cat.get_best_iteration())

for name in oof:
    oof[name] = np.clip(oof[name], 1.0, None)
    pred_test[name] = np.clip(pred_test[name], 1.0, None)
    print(f"OOF {name}: {rmse(y, oof[name]):.5f}")
"""
    ),
    md("## Blend on out-of-fold predictions"),
    code(
        """# Non-negative weights that sum to 1, chosen on OOF RMSE.
names = ["lgb", "xgb", "cat"]
best = (1e9, None)
grid = np.linspace(0.0, 1.0, 11)
for w_lgb in grid:
    for w_xgb in grid:
        w_cat = 1.0 - w_lgb - w_xgb
        if w_cat < -1e-9:
            continue
        w_cat = max(w_cat, 0.0)
        pred = w_lgb * oof["lgb"] + w_xgb * oof["xgb"] + w_cat * oof["cat"]
        score = rmse(y, pred)
        if score < best[0]:
            best = (score, (w_lgb, w_xgb, w_cat))

cv, (w_lgb, w_xgb, w_cat) = best
print(f"blend weights lgb={w_lgb:.2f} xgb={w_xgb:.2f} cat={w_cat:.2f}")
print(f"blend OOF RMSE {cv:.5f}")

blend_test = w_lgb * pred_test["lgb"] + w_xgb * pred_test["xgb"] + w_cat * pred_test["cat"]
blend_test = np.clip(blend_test, 1.0, None)

out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
sub = pd.DataFrame({ID_COL: test[ID_COL], TARGET: blend_test})
sub_path = out_dir / "submission.csv"
sub.to_csv(sub_path, index=False)
print(sub.head())
print("wrote", sub_path, "rows", len(sub))
"""
    ),
    md(
        """## Notes

- CV is the number to trust while iterating. A public score near 92-94 can sit
  next to CV near 102 on this dataset.
- Original listing priors are computed only from the public original data, then
  joined to competition rows.
- Next updates can add a neural net, a Gamma/Tweedie booster, and a second CV
  seed before changing the submitted blend.
"""
    ),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
