# Rental Price Honest KF42 OOF Bank

Out-of-fold (OOF) and test predictions from **32 level-1 models** for the
Kaggle Playground competition **Predict Rental Price** (RMSE). Every model was
trained on the same frozen folds, `KFold(n_splits=5, shuffle=True,
random_state=42)`, the split most public banks here use, so you can stack
these columns with your own models and with other KF42 banks.

**Leak-scanned.** The bank holds level-1 models only: no stacks and no blends.
Every column was checked for the nested-stack pattern described below.

## Files

| File | Content |
|---|---|
| `folds.npy` | fold id (0-4) of every `train.csv` row, in file order |
| `train_ids.npy`, `test_ids.npy` | the `id` column order used by every file |
| `oof_<model>.npy` | OOF price predictions for `train.csv` (192,681 rows) |
| `test_<model>.npy` | test predictions (82,578 rows): the average of the 5 fold models |
| `models.csv` | per model: family, loss / target, features, notes, OOF RMSE, leak-scan residual |
| `s7_*`, `s2027_*` | v3: 8 key models retrained on two more splits, `KFold(5, shuffle=True, random_state=7 / 2027)`, with their `s<seed>_folds.npy` |

## Models (OOF RMSE, lower is better)

| Model | Family | Loss / target | OOF RMSE |
|---|---|---|---:|
| `lgb_gamma_rows_seeds5` | LightGBM, 5 seeds | Gamma, + original rows | **101.899** |
| `lgb_gamma_rows_w025` | LightGBM | Gamma, + original rows (w 0.25) | 101.971 |
| `lgb_gamma_place_rows` | LightGBM | Gamma, + position in the city, + original rows (v2) | 101.995 |
| `lgb_gamma_rows_w05` | LightGBM | Gamma, + original rows (w 0.5) | 101.982 |
| `lgb_gamma_rows_w1` | LightGBM | Gamma, + original rows (w 1.0) | 102.025 |
| `lgb_gamma_rows_w05_sefa` | LightGBM | Gamma, + original rows, 2 extra features | 102.033 |
| `lgb_gamma_ratio_rows` | LightGBM | Gamma on price / prior, + original rows | 102.129 |
| `cat_tweedie_rows_w025` | CatBoost | Tweedie 1.9, + original rows | 102.156 |
| `lgb_gamma` | LightGBM | Gamma | 102.176 |
| `lgb_gamma_place_refit3_rows` | LightGBM, 3 seeds | Gamma, position in city, refit on full training part (v2) | 102.069 |
| `lgb_gamma_counts_rows` | LightGBM | Gamma, + value counts, + original rows (v2) | 102.075 |
| `lgb_gamma_target_enc_rows` | LightGBM | Gamma, + cross-fitted target encoding of exact values (v2) | 102.122 |
| `lgb_gamma_counts_place_digits_rows` | LightGBM | Gamma, + counts, position, trailing digits (v2) | 102.129 |
| `lgb_gamma_sefa` | LightGBM | Gamma, 2 extra features | 102.202 |
| `xgb_gamma_rows_w025` | XGBoost | `reg:gamma`, + original rows | 102.304 |
| `lgb_gamma_city_specialists` | LightGBM | Gamma, one model per city (v2) | 102.310 |
| `cat_tweedie` | CatBoost | Tweedie 1.9 | 102.399 |
| `xgb_gamma` | XGBoost | `reg:gamma` | 102.528 |
| `cat_rmse` | CatBoost | RMSE | 102.843 |
| `xgb_l2` | XGBoost | squared error, no priors | 103.127 |
| `xgb_l2_priors` | XGBoost | squared error | 103.149 |
| `lgb_log_priors` | LightGBM | log1p target | 103.152 |
| `lgb_l2` | LightGBM | squared error, no priors | 103.158 |
| `nn_two_domain` | MLP | Gamma deviance, two heads | 103.166 |
| `lgb_log` | LightGBM | log1p target, no priors | 103.254 |
| `mlp_gamma` | MLP | Gamma deviance | 103.328 |
| `lgb_huber150_rows` | LightGBM | Huber 150, + original rows | 103.517 |
| `extratrees_l20` | ExtraTrees | squared error | 104.097 |
| `lgb_huber60_rows` | LightGBM | Huber 60, + original rows | 104.109 |
| `ga2m_pairs` | GA2M (ridge) | log price, pairwise crosses | 104.645 |
| `knn50_city` | KNN | log price, k = 50 per city | 108.164 |
| `anchor_lgb_gamma` | LightGBM | Gamma, trained on the original listings only (v3) | 111.121 |

A nested non-negative least-squares stack over these 31 columns alone scores
**101.65** (version 1, 25 columns: 101.79), with weights fit on the other four
folds. The six v2 models were added because each one lowered that nested
score; the city specialists and target encoding helped most. Tried and left
out because they did not help: a soft price-band classifier, trailing-digit
features alone, and refits without new features. Weaker columns are
included on purpose: different losses and model families help a stack even
when they score worse alone.

"Priors" are group means / medians / counts of price in the public original
listings, joined by city, day type, room type and bedrooms. "Original rows"
means the original listings (price ≤ 5,600) were added as extra training
rows with an `is_original` flag. Full details per model are in `models.csv`.

## Version 3: anchor model and two more fold splits

- `anchor_lgb_gamma` is trained on the original listings only. It never sees a
  competition row or label, so it is leak-free by construction, and it gives
  the stack a signal from the source data (idea: monya1's original-only
  anchors). Added to the KF42 stack with digit-ending corrections, the nested
  score moves from 101.61 to 101.59.
- Eight key models were retrained on two more fold splits (files `s7_*` and
  `s2027_*`). Stack each split **on its own folds** (`s<seed>_folds.npy`), then
  average the split stacks with fixed equal weights. On OOF this gives 101.42
  instead of 101.59. Part of that gain is a bagging effect that OOF shows more
  strongly than test: each OOF row comes from one fold model, while test
  predictions already average five. Don't stack split columns on the KF42
  folds: their fold models saw other KF42 folds' rows. Idea: Abishek
  Sridharan's 3-split bank.

## Usage

```python
from pathlib import Path
import numpy as np

BANK = next(Path("/kaggle/input").rglob("models.csv")).parent
folds = np.load(BANK / "folds.npy")
names = [p.stem[4:] for p in sorted(BANK.glob("oof_*.npy"))]
A = np.column_stack([np.load(BANK / f"oof_{n}.npy") for n in names])   # train rows
T = np.column_stack([np.load(BANK / f"test_{n}.npy") for n in names])  # test rows
# Fit stack weights for fold k on folds != k only (nested), then score fold k.
```

Check alignment first: `train_ids.npy` should equal `train["id"]`, and your
folds should equal `folds.npy`.

## Stacking without leaks

1. **Nest the stack.** Fit stack weights for fold k on the other four folds
   only, then predict fold k. Weights fit on all rows make the CV look better
   than it is.
2. **Never stack a blend next to its own inputs.** A nested stack's OOF is, on
   each fold, an exact linear mix of its inputs, with weights fit on the other
   folds. Placed next to those inputs in a second stack, it leaks those folds'
   labels. We found one public bank column doing this: it took a weight near
   -6 and added about 0.37 of fake CV. Removing it moved our public score from
   93.68 to 93.28. Quick check: regress the column on the other columns inside
   each fold. A residual near 0 in every fold, but not globally, means a
   nested mix. This bank's scan results are in `models.csv`
   (`leak_scan_per_fold_resid`; the smallest is 3.2).
3. **Be wary of big negative weights** on neighbour-based features. Models that
   memorise small groups leave negatively correlated OOF residuals between
   neighbours, which a negative-weight correction exploits on CV but not on
   test. `knn50_city` is a neighbour model: it is fine as a stack column, but
   don't build group-residual corrections on top of it.

## Honesty

These predictions come from the same code, folds and checks behind the public
notebook "5-fold LightGBM XGBoost CatBoost". No public-leaderboard tuning and
no hand edits. Test predictions are the plain average of the 5 fold models.

## Related

- Kaggle Model "Rental Price GBDT: 5-Fold Models + Honest OOF": the fold
  models themselves, with a loader
  (<https://www.kaggle.com/models/moranzavdi/rental-price-gamma-gbdt>).
- Notebook "5-fold LightGBM XGBoost CatBoost": the full pipeline and stack
  (<https://www.kaggle.com/code/moranzavdi/5-fold-lightgbm-xgboost-catboost-lb-93-72>).

## Credits and license

- Competition data: Kaggle Playground **Predict Rental Price**, CC BY 4.0.
  This dataset contains model predictions only, with no competition features
  or labels.
- Original listings used for priors and extra rows: Gyódi, K. & Nawaro, Ł.
  (2021), *Determinants of Airbnb prices in European cities: A spatial
  econometrics approach*, https://doi.org/10.5281/zenodo.4446043 (CC BY 4.0),
  via the Kaggle dataset *European Short-Term Rental Prices - Original Data*.
- Gamma / Tweedie losses follow public measurements on this competition by
  Tharun Edirisinghe, Marc Maldonado Lorca, OneTwoNet, Sadam Torres, Takayuki
  and Denys Pugovkin. Original listings as extra rows and the two extra
  features (`beds_x_cap`, `attr_rest_ratio`) follow Sefa Çiçek.
- Ideas behind the v2 models (code written from scratch, no predictions
  reused): city specialists follow monya1; position-in-city and value-count
  features and refitting on the full training part follow goodpjw2008 and
  Abishek Sridharan; target encoding of exact values follows GenerateRealData
  and Abishek Sridharan.
- The KF42 public-bank convention follows GenerateRealData, Vedant Singhal,
  monya1, goodpjw2008 and Abishek Sridharan.
- License: CC BY 4.0. Please credit this dataset if you use it.
