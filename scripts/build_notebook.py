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
        """# 5-fold LightGBM, XGBoost and CatBoost

Playground Series S7E1: predict short-term rental `price` in 10 European cities.
The metric is RMSE.

This notebook is the competition submission path for this project. It trains
from the competition files, stacks **only our own models** on the same frozen
folds, writes `submission.csv`, and is meant to be scored from this notebook's
output. No other author's predictions are used.

## What it does

1. Loads `train.csv` / `test.csv`.
2. Joins leak-safe price priors from the public original listings
   ([Gyódi & Nawaro, 2021](https://doi.org/10.5281/zenodo.4446043),
   republished as
   [European Short-Term Rental Prices - Original Data](https://www.kaggle.com/datasets/aaravagarwal411/rental-prices-europe-original)).
3. Uses four models on frozen `KFold(5, shuffle=True, random_state=42)`:
   LightGBM and XGBoost with a Gamma loss, CatBoost with Tweedie
   (`variance_power=1.9`), and a second Gamma LightGBM that also learns from
   the original listings as extra rows (weight 0.25, flagged). Three of them
   load from our public Kaggle Model
   [Rental Price GBDT: 5-Fold Models + Honest OOF](https://www.kaggle.com/models/moranzavdi/rental-price-gamma-gbdt);
   XGBoost trains here.
4. Stacks those models with our own leak-scanned OOF bank
   ([Rental Price Honest KF42 OOF Bank](https://www.kaggle.com/datasets/moranzavdi/rental-price-honest-kf42-oof-bank))
   using nested non-negative least squares, plus digit-ending correction
   columns.
5. Averages that stack with the stacks of two more fold splits
   (`random_state=7` and `2027`), each fit on its own folds.
6. Writes `/kaggle/working/submission.csv`.

On the same frozen folds, the Gamma / Tweedie blend scores **102.06**.
The nested stack of our own models scores **101.59** with digit corrections,
and the average of the three split stacks scores **101.43**. Part of the
3-split gain is a bagging effect that OOF shows more strongly than test.
Version 19 scored **93.75** on the public leaderboard (version 17: 93.72;
the 0.22 CV gain is within public-split noise). Public leaderboard RMSE is much
lower than 5-fold CV because the public split is about 20% of test and looks
like an easy draw. Model choice follows CV.

## Why this score is honest

- **No public-leaderboard tuning.** Nothing here is fitted to the public score.
  Some shared files reach about 92.1 by leaning predictions toward the public
  20% of test. Their own authors measure the other 80%, which decides the
  final ranking, as about 0.5 RMSE worse. This notebook does not do that.
- **Every choice follows 5-fold CV** on frozen
  `KFold(5, shuffle=True, random_state=42)` folds. The public score is used
  only to confirm that a CV gain is real.
- **Stack weights are nested.** For each fold, the weights come from the other
  four folds only.
- **Only our own predictions.** Every stacked column comes from a model we
  trained on these folds and published with its code, so every number here can
  be reproduced end to end.
- **Suspect inputs are removed, even when they look good on CV.** Earlier
  versions found a leaking nested-stack column and neighbour-residual columns
  in public banks; they improved CV but not test (see Notes).
- **The submitted file is the model.** `submission.csv` is the stack output,
  with no manual shifts or hand edits. The only post-processing is a floor of
  1 on predicted prices.

Reusable pieces from this notebook:
- [Rental Price GBDT: 5-Fold Models + Honest OOF](https://www.kaggle.com/models/moranzavdi/rental-price-gamma-gbdt):
  the fold models with a loader and a model card.
- [Rental Price Honest KF42 OOF Bank](https://www.kaggle.com/datasets/moranzavdi/rental-price-honest-kf42-oof-bank):
  OOF / test predictions from our leak-scanned level-1 models on the same folds.

Competition data stay on Kaggle. This notebook does not redistribute
`train.csv` or `test.csv`.
"""
    ),
    md(
        """## Credits

The switch from squared error to Gamma / Tweedie follows public measurements
on this competition. Those notebooks showed that price noise grows with the
price, so a log-link loss fits the RMSE metric better than raw squared error.

- [Tharun Edirisinghe: Which loss fits skewed prices?](https://www.kaggle.com/code/tharunedirisinghe/which-loss-fits-skewed-prices-measure-it-first)
- [Marc Maldonado Lorca: Should you log the target?](https://www.kaggle.com/code/marcmaldonado/rental-price-should-you-log-the-target)
- [OneTwoNet: What helped and what did not](https://www.kaggle.com/code/onetwonet/rental-prices-what-helped-and-what-did-not)
- [Sadam Torres: 11 models on one split](https://www.kaggle.com/code/sadamtorres/rental-price-11-models-1-split-what-moved-cv)
- [Takayuki: Tweedie power, Gamma/Tweedie in XGBoost and CatBoost](https://www.kaggle.com/code/takayuki0127/rental-price-ps-2027-1-tweedie-power-gamma-xg)
- [Denys Pugovkin: Gamma vs L2 on shared folds](https://www.kaggle.com/code/denpugovkin/rental-price-gamma-vs-l2-on-shared-folds)

Ideas behind some of our own bank models (all code written from scratch, no
predictions reused):

- Original listings as extra training rows: [Sefa Çiçek](https://www.kaggle.com/code/sefacicek46/lb-92-08-top-1-missing-signals-private-lb-warning).
- Soft price-band classifiers and city specialists: [Alen Sheriyazdanov / monya1](https://www.kaggle.com/datasets/monya1/s7e1-own-kf42-soft-bands-catboost-nn).
- Position-in-city and value-count features, refit on the full training part: [goodpjw2008](https://www.kaggle.com/code/goodpjw2008/s7e1-power-loss-gbdt-two-domain-nn-lb-93-42) and [Abishek Sridharan](https://www.kaggle.com/datasets/abishek9324/predict-rental-price-s7e1-oof-3-splits).
- Target encoding of exact values: [GenerateRealData](https://www.kaggle.com/datasets/generaterealdata/s7e1-rental-price-oof-library).
- Nested stacking on frozen folds was shown by [Abishek Sridharan](https://www.kaggle.com/code/abishek9324/s7e1-114-public-models-what-does-the-blend-need) and [GenerateRealData](https://www.kaggle.com/code/generaterealdata/rental-price-33-models-what-helped-lb-93-56).

Earlier versions (up to 16) also stacked other authors' public OOF banks
(GenerateRealData, Abishek Sridharan, Vedant Singhal, monya1, goodpjw2008, Naji)
and reached a public 93.28. Thank you to all of them. From version 17 the
notebook uses only our own models so that every column is reproducible here.

I re-tested the stack on this notebook's frozen folds before changing the
submitted file. Extra public ideas that did **not** beat the stack here were
left out: city-center coordinates, metro-pin features, extra ratios, city
z-scores, clipping the top 0.1% of training prices, group residual corrections
on top of the stack, and public-leaderboard leaning.
"""
    ),
    code(
        """from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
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


def find_dir(filename: str, hint: str = "") -> Path:
    hits = sorted(Path("/kaggle/input").rglob(filename)) if Path("/kaggle/input").exists() else []
    if not hits:
        local = Path("/tmp/kaggle-oof-banks")
        if local.exists():
            hits = sorted(local.rglob(filename))
    if hint:
        hinted = [p for p in hits if hint in str(p)]
        if hinted:
            hits = hinted
    if not hits:
        raise FileNotFoundError(filename)
    return hits[0].parent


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

# Original listings as extra training rows (weight 0.25, flagged), priced <= 5600.
orig_rows = orig[orig[TARGET] <= 5600].reset_index(drop=True)
X_orig = model_frame(join_original_priors(add_basic_features(orig_rows), original_priors(orig)))
y_orig = orig_rows[TARGET].to_numpy(float)
X_orig_lgb = X_orig.copy()
for c in CAT_COLS:
    X_orig_lgb[c] = pd.Categorical(X_orig_lgb[c].astype(str), categories=cats[c])
X_lgb_flag, X_test_lgb_flag = X_lgb.copy(), X_test_lgb.copy()
X_lgb_flag["is_original"], X_test_lgb_flag["is_original"], X_orig_lgb["is_original"] = 0, 0, 1
ORIG_WEIGHT = 0.25
print("original training rows", len(X_orig_lgb))

print("n_features", X.shape[1])
print(X.head(2))
"""
    ),
    md("""## Frozen 5-fold Gamma / Tweedie models

LightGBM Gamma, CatBoost Tweedie and LightGBM + original rows load from the
public Kaggle Model
[Rental Price GBDT: 5-Fold Models + Honest OOF](https://www.kaggle.com/models/moranzavdi/rental-price-gamma-gbdt):
the same features, parameters and folds, trained once and saved in each
library's native format. Fold k's model scores only fold k's rows, so the OOF
predictions stay honest. XGBoost is trained here, because XGBoost 3.x model
files do not load in Kaggle's XGBoost. Set `TRAIN_FROM_SCRATCH = True` to train
all four families in this notebook instead (about 25 minutes on CPU).
"""),
    code(
        """TRAIN_FROM_SCRATCH = False

kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
folds = np.empty(len(train), dtype=np.int8)
for fold, (_, va) in enumerate(kf.split(X)):
    folds[va] = fold
oof = {name: np.zeros(len(X)) for name in ["lgb", "xgb", "cat", "lgb_orig"]}
pred_test = {name: np.zeros(len(X_test)) for name in ["lgb", "xgb", "cat", "lgb_orig"]}

model_dirs = sorted(Path("/kaggle/input").rglob("metadata.json")) if Path("/kaggle/input").exists() else []
model_dirs = [p.parent for p in model_dirs if "rental-price-gamma-gbdt" in str(p)]
if not TRAIN_FROM_SCRATCH and not model_dirs:
    print("Kaggle Model not attached: training all families here")
    TRAIN_FROM_SCRATCH = True

if not TRAIN_FROM_SCRATCH:
    import sys
    MODEL_DIR = model_dirs[0]
    sys.path.insert(0, str(MODEL_DIR))
    from predict import RentalPriceModel

    gbdt = RentalPriceModel(MODEL_DIR)
    parts_oof = gbdt.oof_predict(train, folds, per_model=True)
    parts_test = gbdt.predict(test, per_model=True)
    for ours, theirs in [("lgb", "lgb_gamma"), ("cat", "cat_tweedie"), ("lgb_orig", "lgb_gamma_orig")]:
        oof[ours], pred_test[ours] = parts_oof[theirs], parts_test[theirs]
        card = gbdt.meta["cv_rmse"][theirs]
        print(f"{ours:9s} loaded from {MODEL_DIR.name}: OOF {rmse(y, oof[ours]):.5f} (model card {card:.5f})")
        assert abs(rmse(y, oof[ours]) - card) < 1e-3, ours

for fold, (tr, va) in enumerate(kf.split(X)):
    print(f"\\n===== fold {fold} =====")

    xgb = XGBRegressor(
        objective="reg:gamma", n_estimators=4000, learning_rate=0.03, max_depth=8,
        min_child_weight=8, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        tree_method="hist", enable_categorical=True, random_state=SEED, n_jobs=-1,
        early_stopping_rounds=150,
    )
    xgb.fit(X_lgb.iloc[tr], y[tr], eval_set=[(X_lgb.iloc[va], y[va])], verbose=False)
    oof["xgb"][va] = xgb.predict(X_lgb.iloc[va])
    pred_test["xgb"] += xgb.predict(X_test_lgb) / N_SPLITS
    print("xgb", rmse(y[va], oof["xgb"][va]), "best", xgb.best_iteration)

    if not TRAIN_FROM_SCRATCH:
        continue

    lgb = LGBMRegressor(
        objective="gamma", n_estimators=4000, learning_rate=0.05, num_leaves=63,
        min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1,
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

    cat = CatBoostRegressor(
        loss_function="Tweedie:variance_power=1.9", iterations=2500,
        learning_rate=0.05, depth=8, l2_leaf_reg=3, random_seed=SEED,
        od_type="Iter", od_wait=80, verbose=False,
    )
    cat.fit(
        Pool(X_cb.iloc[tr], y[tr], cat_features=CAT_COLS),
        eval_set=Pool(X_cb.iloc[va], y[va], cat_features=CAT_COLS),
        use_best_model=True,
    )
    oof["cat"][va] = cat.predict(X_cb.iloc[va])
    pred_test["cat"] += cat.predict(X_test_cb) / N_SPLITS
    print("cat", rmse(y[va], oof["cat"][va]), "best", cat.get_best_iteration())

    lgb_o = LGBMRegressor(
        objective="gamma", n_estimators=4000, learning_rate=0.05, num_leaves=63,
        min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    X_fit = pd.concat([X_lgb_flag.iloc[tr], X_orig_lgb], ignore_index=True)
    y_fit = np.r_[y[tr], y_orig]
    w_fit = np.r_[np.ones(len(tr)), np.full(len(y_orig), ORIG_WEIGHT)]
    lgb_o.fit(
        X_fit, y_fit, sample_weight=w_fit,
        eval_set=[(X_lgb_flag.iloc[va], y[va])],
        categorical_feature=CAT_COLS,
        callbacks=[early_stopping(100, verbose=False), log_evaluation(0)],
    )
    oof["lgb_orig"][va] = lgb_o.predict(X_lgb_flag.iloc[va])
    pred_test["lgb_orig"] += lgb_o.predict(X_test_lgb_flag) / N_SPLITS
    print("lgb_orig", rmse(y[va], oof["lgb_orig"][va]), "best", lgb_o.best_iteration_)

for name in oof:
    oof[name] = np.clip(oof[name], 1.0, None)
    pred_test[name] = np.clip(pred_test[name], 1.0, None)
    print(f"OOF {name}: {rmse(y, oof[name]):.5f}")
"""
    ),
    md("## Nested non-negative stack of our own models"),
    code(
        """members_oof = []
members_test = []
member_names = []


def add_member(name, oof_pred, test_pred):
    oof_pred = np.asarray(oof_pred, dtype=np.float64).ravel()
    test_pred = np.asarray(test_pred, dtype=np.float64).ravel()
    if oof_pred.shape != (len(train),) or test_pred.shape != (len(test),):
        print("skip shape", name, oof_pred.shape, test_pred.shape)
        return
    if not (np.isfinite(oof_pred).all() and np.isfinite(test_pred).all()):
        print("skip nan", name)
        return
    members_oof.append(oof_pred)
    members_test.append(test_pred)
    member_names.append(name)


def add_npy_bank(folder: Path, prefix: str):
    for path in sorted(folder.glob("oof_*.npy")):
        test_path = folder / f"test_{path.stem[4:]}.npy"
        if test_path.exists():
            add_member(prefix + path.stem[4:], np.load(path), np.load(test_path))


for name in ["lgb", "xgb", "cat", "lgb_orig"]:
    add_member("own_" + name, oof[name], pred_test[name])

# Non-negative blend of our three models, chosen on OOF RMSE.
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
own_cv, (w_lgb, w_xgb, w_cat) = best
own_oof = w_lgb * oof["lgb"] + w_xgb * oof["xgb"] + w_cat * oof["cat"]
own_test = w_lgb * pred_test["lgb"] + w_xgb * pred_test["xgb"] + w_cat * pred_test["cat"]
print(f"own blend weights lgb={w_lgb:.2f} xgb={w_xgb:.2f} cat={w_cat:.2f}")
print(f"own blend OOF RMSE {own_cv:.5f}")
add_member("own_blend", own_oof, own_test)

# Our own OOF bank: level-1 models on the same frozen folds, leak-scanned.
# https://www.kaggle.com/datasets/moranzavdi/rental-price-honest-kf42-oof-bank
bank = find_dir("models.csv", "honest-kf42-oof-bank")
assert np.array_equal(np.load(bank / "folds.npy"), folds), "bank folds differ"
assert np.array_equal(np.load(bank / "train_ids.npy"), train[ID_COL].to_numpy())
assert np.array_equal(np.load(bank / "test_ids.npy"), test[ID_COL].to_numpy())
add_npy_bank(bank, "bank_")
print(pd.read_csv(bank / "models.csv")[["name", "family", "oof_rmse"]].to_string(index=False))

A = np.column_stack(members_oof)
T = np.column_stack(members_test)
print("stack columns", A.shape[1])

# Digit-ending corrections. Generated rows repeat the same pricing error when a
# distance, index or coordinate ends in the same digits. For scored fold k, the
# correction for an ending is the shrunk mean relative residual of one bank model
# over rows with that ending in the other folds only. Each column is
# prediction * correction, and the stack gives it a signed weight.
# Ideas: Omralinov Tamerlan and Abishek Sridharan. Code written from scratch.
DIGIT_COLS = ["dist", "metro_dist", "attr_index_norm", "rest_index_norm", "lng", "lat"]
DIGIT_BASE = "lgb_gamma_rows_w025"


def endings(s, k=3):
    txt = s.map(lambda x: repr(float(x)))
    n_dec = txt.map(lambda t: len(t.split(".")[1].rstrip("0")) if "." in t else 0).to_numpy()
    as_int = np.round(np.abs(s.to_numpy(float)) * 10.0 ** n_dec).astype(np.int64)
    return n_dec * 1000 + as_int % 10 ** k  # number of decimals + last k digits


def correction_columns(p_oof, p_test, shrink=200.0):
    resid = (y - p_oof) / p_oof
    C, CT = [], []
    for col in DIGIT_COLS:
        k_tr, k_te = endings(train[col]), endings(test[col])
        c = np.zeros(len(y))
        for fold in range(N_SPLITS):
            tr = folds != fold
            g = pd.DataFrame({"k": k_tr[tr], "r": resid[tr]}).groupby("k")["r"].agg(["sum", "count"])
            c[~tr] = pd.Series(k_tr[~tr]).map(g["sum"] / (g["count"] + shrink)).fillna(0).to_numpy()
        g = pd.DataFrame({"k": k_tr, "r": resid}).groupby("k")["r"].agg(["sum", "count"])
        ct = pd.Series(k_te).map(g["sum"] / (g["count"] + shrink)).fillna(0).to_numpy()
        C.append(c * p_oof)
        CT.append(ct * p_test)
    return np.column_stack(C), np.column_stack(CT)


C, CT = correction_columns(np.load(bank / f"oof_{DIGIT_BASE}.npy"), np.load(bank / f"test_{DIGIT_BASE}.npy"))


# Non-negative least squares: model weights >= 0; correction columns and the
# intercept may take either sign. Weights for each fold come from the other four
# folds only.
def nested_stack(A, T, fold_ids, C=None, CT=None):
    C = np.zeros((len(A), 0)) if C is None else C
    CT = np.zeros((len(T), 0)) if CT is None else CT

    def design(M, Cm):
        one = np.ones((len(M), 1))
        return np.column_stack([M, Cm, -Cm, one, -one])

    o, t, ws = np.zeros(len(A)), np.zeros(len(T)), []
    for fold in range(N_SPLITS):
        tr, va = fold_ids != fold, fold_ids == fold
        w, _ = nnls(design(A[tr], C[tr]), y[tr], maxiter=5000)
        ws.append(w[:A.shape[1]])
        o[va] = design(A[va], C[va]) @ w
        t += design(T, CT) @ w / N_SPLITS
    return np.clip(o, 1.0, None), np.clip(t, 1.0, None), np.mean(ws, axis=0)


print(f"nested NNLS stack, no corrections  {rmse(y, nested_stack(A, T, folds)[0]):.5f}")
stack_oof, stack_test, mean_w = nested_stack(A, T, folds, C, CT)
print(f"nested NNLS stack + digit corrections {rmse(y, stack_oof):.5f}")
for i in np.argsort(-mean_w):
    if mean_w[i] > 1e-3:
        print(f"  {member_names[i]:40s} weight {mean_w[i]:.3f}")

# Two more fold splits. Eight key models were retrained on
# KFold(5, shuffle=True, random_state=7) and random_state=2027. Each split is
# stacked on its own folds, then the three split stacks are averaged with equal
# weights (nothing is fit on the average). Idea: Abishek Sridharan's 3-split bank.
split_oof, split_test = [stack_oof], [stack_test]
for seed in (7, 2027):
    fold_ids = np.load(bank / f"s{seed}_folds.npy")
    check = np.empty(len(train), dtype=np.int8)
    for k, (_, va) in enumerate(KFold(N_SPLITS, shuffle=True, random_state=seed).split(train)):
        check[va] = k
    assert np.array_equal(fold_ids, check), f"split {seed} folds differ"
    names = sorted(p.stem[len(f"s{seed}_oof_"):] for p in bank.glob(f"s{seed}_oof_*.npy"))
    As = np.column_stack([np.load(bank / f"s{seed}_oof_{n}.npy") for n in names])
    Ts = np.column_stack([np.load(bank / f"s{seed}_test_{n}.npy") for n in names])
    o, t, _ = nested_stack(As, Ts, fold_ids)
    print(f"split {seed}: {len(names)} models, nested stack {rmse(y, o):.5f}")
    split_oof.append(o)
    split_test.append(t)
final_oof = np.mean(split_oof, axis=0)
final_test = np.mean(split_test, axis=0)
print(f"mean of 3 split stacks OOF RMSE {rmse(y, final_oof):.5f}  (split 42 alone {rmse(y, stack_oof):.5f})")

out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
sub = pd.DataFrame({ID_COL: test[ID_COL], TARGET: final_test})
sub_path = out_dir / "submission.csv"
sub.to_csv(sub_path, index=False)
print(sub.head())
print("wrote", sub_path, "rows", len(sub))
"""
    ),
    md(
        """## Notes

- **A stacking leak, found and removed (version 14).** Earlier versions fed
  GenerateRealData's ready stack into the ridge *together with* the 32 models
  it is built from. That stack's OOF is nested: on each fold it is an exact
  linear mix of those models, with weights fit on the other four folds. Set
  against its own inputs with a weight near -6, it leaked those folds' labels
  and was worth about 0.37 of CV (100.84 instead of 101.21) that does not exist
  on test. The check: as a linear mix of its inputs, the stack column leaves a
  residual of 1.31 on OOF rows but 0.31 on test rows. Once it is removed,
  negative weights no longer help, so the stack now uses non-negative weights
  (101.18). **The CV number went up because the leak is gone, not because the
  model got worse.**
- **Group-effect column: tested and dropped.** Kaggle version 11 added a
  goodpjw2008-style group-effect column on top of the stack. On the frozen
  folds it took a weight near -2.3 and moved OOF from 100.90 to 99.05, but the
  public score got worse (93.80 to 93.95). The gain exists only on public banks
  whose models memorise small groups: neighbouring OOF residuals are then
  negatively correlated, because each row's label was used to predict the
  other. Test labels never enter training, so the correction does not carry
  over. The code is removed from this notebook.

- CV is the number to trust while iterating. A public score near 92-96 can sit
  next to CV near 101 on this dataset.
- Original listing priors are computed only from the public original data, then
  joined to competition rows.
- The submitted prices are the nested non-negative stack. Weights for each fold are
  fit on the other four folds. Test predictions are the average of those five
  fold models.
- Public-leaderboard leaning is left out on purpose. It can move the public
  score toward 92 and make the private rows worse.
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
