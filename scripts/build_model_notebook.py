"""Build the public inference notebook for the Rental Price Gamma GBDT Kaggle Model."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "notebooks" / "rental-price-gbdt-model-inference"
OUT = OUT_DIR / "rental-price-gbdt-model-inference.ipynb"
MODEL_URL = "https://www.kaggle.com/models/moranzavdi/rental-price-gamma-gbdt"
MAIN_NB = "https://www.kaggle.com/code/moranzavdi/5-fold-lightgbm-xgboost-catboost-lb-93-28"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

CELLS = [
    md(f"""# Rental Price GBDT: Honest OOF Model Inference

This notebook trains nothing. It loads the public Kaggle Model
[Rental Price GBDT: 5-Fold Models + Honest OOF]({MODEL_URL}), checks that it reproduces its
cross-validation score on `train.csv`, and writes `submission.csv`.

**What is in the model:** three gradient-boosting families × 5 fold models,
trained on frozen `KFold(5, shuffle=True, random_state=42)` folds:

| Family | Loss |
|---|---|
| LightGBM | Gamma (log link) |
| CatBoost | Tweedie, `variance_power=1.9` |
| LightGBM + original listings | Gamma; original rows added at weight 0.25 with an `is_original` flag |

Features are the raw competition columns, eight simple ratios / logs, and
price priors (group mean / median / count) from the public original
listings. The priors ship with the model, so no extra dataset is needed.

**Why use it:**
- A quick, reproducible baseline (no training, about a minute on CPU).
- Honest KF42 out-of-fold predictions for your own stack: `oof_predict` scores
  fold k's rows with fold k's model only.
- Native model files (LightGBM `.txt`, CatBoost `.cbm`), no pickle.

Raw OOF / test predictions from 25 level-1 models on the same folds are in the
dataset [Rental Price Honest KF42 OOF Bank](https://www.kaggle.com/datasets/moranzavdi/rental-price-honest-kf42-oof-bank).

The full pipeline, including a nested stack with public OOF banks, is in
[this notebook]({MAIN_NB}).
"""),
    code("""import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def find(name, root="/kaggle/input"):
    hits = sorted(Path(root).rglob(name)) if Path(root).exists() else []
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


import catboost, lightgbm
print("lightgbm", lightgbm.__version__, "| catboost", catboost.__version__)

MODEL_DIR = find("metadata.json").parent
sys.path.insert(0, str(MODEL_DIR))
from predict import RentalPriceModel  # ships with the model

train = pd.read_csv(find("train.csv"))
test = pd.read_csv(find("test.csv"))
print("model dir:", MODEL_DIR)
print("train", train.shape, "test", test.shape)
"""),
    md("## Load the model and read its metadata"),
    code("""import json

model = RentalPriceModel(MODEL_DIR)
meta = model.meta
print("built:", meta["built_at"])
print("folds:", meta["folds"])
print("blend weights:", {k: round(v, 3) for k, v in meta["blend_weights"].items()})
print("library versions at build time:", meta["library_versions"])
print(json.dumps(meta["cv_rmse"], indent=1))
"""),
    md("""## Check: reproduce the cross-validation score

Each row of `train.csv` is predicted by the one fold model that did not see it.
If the numbers below match the model card, the model loaded correctly."""),
    code("""def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


y = train["price"].to_numpy(float)
folds = np.empty(len(train), dtype=np.int8)
for k, (_, va) in enumerate(KFold(5, shuffle=True, random_state=42).split(train)):
    folds[va] = k

oof_parts = model.oof_predict(train, folds, per_model=True)
for name, p in oof_parts.items():
    print(f"{name:16s} OOF RMSE {rmse(y, p):.4f}  (model card {meta['cv_rmse'][name]:.4f})")
oof_blend = model._blend(oof_parts)
print(f"{'blend':16s} OOF RMSE {rmse(y, oof_blend):.4f}")
"""),
    md("## Predict the test set"),
    code("""test_parts = model.predict(test, per_model=True)
pred = model._blend(test_parts)
sub = pd.DataFrame({"id": test["id"], "price": pred})
sub.to_csv("/kaggle/working/submission.csv" if Path("/kaggle/working").exists() else "submission.csv", index=False)
print(sub.describe())
print(pd.DataFrame(test_parts).corr().round(4))
"""),
    md("## What the LightGBM models rely on (gain importance, mean of 5 folds)"),
    code("""imp = pd.DataFrame({
    f"fold{k}": pd.Series(b.feature_importance("gain"), index=b.feature_name())
    for k, b in enumerate(model.models["lgb_gamma"])
}).mean(axis=1)
print((imp / imp.sum()).sort_values(ascending=False).head(15).round(4))
"""),
    md("""## Use it in your own stack

```python
oof = model.oof_predict(train, folds, per_model=True)   # honest KF42 OOF
tst = model.predict(test, per_model=True)                # 5-fold average
```

Stack only on the same `KFold(5, shuffle=True, random_state=42)` folds. If
you fit stack weights, fit them on the other folds (nested). Do not put a
ready-made blend next to its own inputs in a second stack: with nested
OOF files, that leaks labels (see the notes in the main notebook).

## Honest score

No public-leaderboard tuning. The public score is only a check. The final
ranking uses the other 80% of the test set.

## Credits

- Competition data: Kaggle Playground "Predict Rental Price" (CC BY 4.0).
- Original listings: Gyódi, K. & Nawaro, Ł. (2021), *Determinants of Airbnb
  prices in European cities: A spatial econometrics approach*,
  [Zenodo 10.5281/zenodo.4446043](https://doi.org/10.5281/zenodo.4446043)
  (CC BY 4.0), republished on Kaggle as
  [European Short-Term Rental Prices - Original Data](https://www.kaggle.com/datasets/aaravagarwal411/rental-prices-europe-original).
- Gamma / Tweedie losses follow public measurements on this competition by
  [Tharun Edirisinghe](https://www.kaggle.com/code/tharunedirisinghe/which-loss-fits-skewed-prices-measure-it-first),
  [Marc Maldonado Lorca](https://www.kaggle.com/code/marcmaldonado/rental-price-should-you-log-the-target),
  [OneTwoNet](https://www.kaggle.com/code/onetwonet/rental-prices-what-helped-and-what-did-not),
  [Sadam Torres](https://www.kaggle.com/code/sadamtorres/rental-price-11-models-1-split-what-moved-cv),
  [Takayuki](https://www.kaggle.com/code/takayuki0127/rental-price-ps-2027-1-tweedie-power-gamma-xg) and
  [Denys Pugovkin](https://www.kaggle.com/code/denpugovkin/rental-price-gamma-vs-l2-on-shared-folds).
- Original listings as extra training rows follow
  [Sefa Çiçek](https://www.kaggle.com/code/sefacicek46/lb-92-08-top-1-missing-signals-private-lb-warning).
- Libraries: LightGBM, CatBoost, scikit-learn, pandas, NumPy.
"""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
