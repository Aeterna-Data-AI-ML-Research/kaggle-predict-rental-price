# Rental Price GBDT: 5-Fold Models + Honest OOF

Three gradient-boosting model families × 5 fold models for the Kaggle
Playground competition **Predict Rental Price** (RMSE). Every fold model was
trained on frozen `KFold(5, shuffle=True, random_state=42)` folds, so the
package also gives honest out-of-fold predictions for stacking.

## Model summary

| Family | Loss | OOF RMSE |
|---|---|---:|
| `lgb_gamma`: LightGBM | Gamma (log link) | 102.392 |
| `cat_tweedie`: CatBoost | Tweedie, `variance_power=1.9` | 102.323 |
| `lgb_gamma_orig`: LightGBM + original listings | Gamma; original rows at weight 0.25, `is_original` flag | 102.092 |
| **Blend** (non-negative weights 0.073 / 0.349 / 0.585) | | **101.959** |

The blend weights were chosen on all OOF rows, so 101.959 is slightly
optimistic. With weights chosen on the other four folds (nested), the blend
scores **101.990**. Public leaderboard scores on this competition run about
7-8 points below 5-fold CV, because the public split is a small, easy draw.
Judge changes by CV.

## Why a Gamma / Tweedie loss

Rental prices are right-skewed, and their noise grows with the price. A
log-link loss (Gamma, Tweedie) fits that shape better than squared error, yet
still predicts the mean, which is what RMSE rewards. On these folds,
squared-error LightGBM scored 103.15 and Gamma LightGBM 102.18 (same features).

## Related

- Raw OOF / test predictions from 25 level-1 models on the same folds, leak-scanned:
  [Rental Price Honest KF42 OOF Bank](https://www.kaggle.com/datasets/moranzavdi/rental-price-honest-kf42-oof-bank).
- Full pipeline and stack:
  [5-fold LightGBM XGBoost CatBoost](https://www.kaggle.com/code/moranzavdi/5-fold-lightgbm-xgboost-catboost-lb-93-72).

## Inputs and outputs

- **Input:** a pandas DataFrame with the competition's raw columns: `city`,
  `day_type`, `room_type`, `person_capacity`, `host_is_superhost`, `multi`,
  `biz`, `cleanliness_rating`, `guest_satisfaction_overall`, `bedrooms`,
  `dist`, `metro_dist`, `attr_index_norm`, `rest_index_norm`, `lng`, `lat`.
- **Features built inside:** the raw columns, 8 ratios / logs, and 15 price
  priors (mean / median / count by city, city × day type, city × room type,
  city × room type × day type, city × bedrooms) from the original listings.
  The prior tables ship in `priors/`.
- **Output:** predicted price per row (the blend), or a dict with the three
  families (`per_model=True`). Predictions are floored at 1.0, with no other
  post-processing.

## Usage

```python
import sys
from pathlib import Path
import pandas as pd

MODEL_DIR = next(Path("/kaggle/input").rglob("metadata.json")).parent
sys.path.insert(0, str(MODEL_DIR))
from predict import RentalPriceModel

model = RentalPriceModel(MODEL_DIR)
test = pd.read_csv(next(Path("/kaggle/input").rglob("test.csv")))
pred = model.predict(test)                          # blended prices
parts = model.predict(test, per_model=True)         # three families

# Honest OOF for stacking on the same KF42 folds
from sklearn.model_selection import KFold
import numpy as np
train = pd.read_csv(next(Path("/kaggle/input").rglob("train.csv")))
folds = np.empty(len(train), dtype=np.int8)
for k, (_, va) in enumerate(KFold(5, shuffle=True, random_state=42).split(train)):
    folds[va] = k
oof = model.oof_predict(train, folds, per_model=True)
```

A complete example is the public notebook
[5-fold LightGBM XGBoost CatBoost](https://www.kaggle.com/code/moranzavdi/5-fold-lightgbm-xgboost-catboost-lb-93-72).
It loads this model, checks each family's OOF score against this card, and
stacks the predictions with public KF42 banks.

## Files

| Path | Content |
|---|---|
| `lgb_gamma/fold{0-4}.txt`, `lgb_gamma_orig/fold{0-4}.txt` | LightGBM native text models, cut at the best iteration |
| `cat_tweedie/fold{0-4}.cbm` | CatBoost native models (best iteration) |
| `priors/*.csv` | original-listing price priors (group statistics only) |
| `features.py`, `predict.py` | feature pipeline and loader, the same code as the training notebook |
| `metadata.json` | folds, category order, feature list, best iterations, blend weights, CV, library versions |

No pickle files: everything loads through each library's own model format.

## Training

- Data: `train.csv` of the competition (192,681 rows). `lgb_gamma_orig` also
  uses the original listings priced ≤ 5,600 (weight 0.25).
- Early stopping on the held-out fold: LightGBM 100 rounds, CatBoost 80.
  Learning rate 0.05 for both.
- Built with LightGBM 4.7.0 and CatBoost 1.2.10 (see `metadata.json`). The
  LightGBM text files also load in LightGBM 4.5.
- XGBoost Gamma (OOF 102.622) was trained too but is not included: its blend
  weight was 0.000, and XGBoost 3.x model files do not load in older XGBoost
  versions such as the one on Kaggle.

## Limitations

- Tuned and validated only on this competition's synthetic data. Not a
  general rental-price model.
- No hyperparameter search; the parameters are sensible defaults.
- The early-stopping round was picked on the same fold that gives the OOF
  score, a small optimistic bias that is common to all KFold notebooks here.
- Stacking: fit stack weights nested, on the same KF42 folds. Never put a
  ready-made blend next to its own inputs in a second stack.

## Honesty

No public-leaderboard tuning, no manual shifts, no hand edits. All choices
follow 5-fold CV.

## Credits and licenses

- Competition data: Kaggle Playground **Predict Rental Price**, CC BY 4.0.
  No competition rows are included in this model.
- Original listings: Gyódi, K. & Nawaro, Ł. (2021), *Determinants of Airbnb
  prices in European cities: A spatial econometrics approach*, Zenodo,
  https://doi.org/10.5281/zenodo.4446043 (CC BY 4.0). Republished on Kaggle by
  aaravagarwal411 as *European Short-Term Rental Prices - Original Data*.
- Gamma / Tweedie losses follow public measurements on this competition by
  Tharun Edirisinghe, Marc Maldonado Lorca, OneTwoNet, Sadam Torres, Takayuki
  and Denys Pugovkin. The original listings as extra training rows follow
  Sefa Çiçek.
- Libraries: LightGBM, CatBoost, scikit-learn, pandas, NumPy.
- Model license: Apache 2.0 (see `LICENSE`).
