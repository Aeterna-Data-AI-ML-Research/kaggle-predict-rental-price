# Dependencies

This project runs from `/tmp/kaggle-predict-rental-price`.
The durable backup is `/Volumes/pics/kaggle/rent`.

## Local Python

The live virtualenv is `/tmp/kaggle-predict-rental-price/.venv`.
It uses Python 3.12.4.

Install from `requirements.txt`:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install pyarrow torch
```

`pyarrow` is required to read the Abishek parquet OOF files. It is installed in
the current venv and is not yet listed in `requirements.txt`.

Pinned versions in the current venv:

| Package | Version |
|---|---|
| numpy | 2.6.0 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| scikit-learn | 1.10.0 |
| lightgbm | 4.7.0 |
| xgboost | 3.5.0 |
| catboost | 1.2.10 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| nbformat | 5.11.1 |
| nbclient | 0.11.0 |
| ipykernel | 7.4.0 |
| kaggle | 2.2.6 |
| kagglehub | 1.0.4 |
| pytest | 9.2.0 |
| pyarrow | 27.0.0 |
| torch | 2.16.0 (local NN experiments only, not used by the notebook) |

Kaggle CLI path: `/tmp/kaggle-predict-rental-price/.venv/bin/kaggle`  
Fallback CLI path: `/Users/mz/Library/Python/3.14/bin/kaggle`

## Competition files

These stay out of git.

| File | Role |
|---|---|
| `data/train.csv` | 192,681 labeled rows |
| `data/test.csv` | 82,578 unlabeled rows |
| `data/sample_submission.csv` | submission schema |
| `external/original/rental_prices_original.csv` | original European listings |

Competition slug: `playground-predict-rental-price`  
Kaggle user: `moranzavdi`

Original listings: Gyódi & Nawaro, Zenodo, CC BY 4.0, republished as
`aaravagarwal411/rental-prices-europe-original`.

## Public notebook

The submission path is the public Kaggle notebook only.

| Field | Current value |
|---|---|
| id | `moranzavdi/5-fold-lightgbm-xgboost-catboost-lb-93-28` |
| title | `5-fold LightGBM XGBoost CatBoost \| LB 93.28` |
| local builder | `scripts/build_notebook.py` |
| local notebook | `notebooks/s7e1-cv-first-gbdt-blend/s7e1-rental-price-cv-first-gbdt-blend.ipynb` |
| runtime | CPU, internet off |

The Kaggle `code_file` follows the slug. After a title change, Kaggle rewrites
the slug, so the push folder must use the live slug filename.

## Datasets attached to the public notebook

| Dataset | Used for | License on the dataset page |
|---|---|---|
| `aaravagarwal411/rental-prices-europe-original` | original-listing priors | public original data |
| `generaterealdata/s7e1-rental-price-oof-library` | 33 KF42 models and ready stack | CC0-1.0 |
| `abishek9324/predict-rental-price-s7e1-oof-3-splits` | split-42 blend, 3-split mean blend, correction columns | Apache 2.0 |
| `vedant26s/rental-price-oof-bank` | top-level Gamma trees and TabM (the `more/` models were dropped in v12) | CC BY 4.0 |
| `monya1/s7e1-own-kf42-soft-bands-catboost-nn` | KF42 CatBoost and NN predictions | CC BY 4.0 |
| `goodpjw2008/s7e1-power-loss-two-domain-oof` | power-loss GBDT and two-domain NN | CC BY 4.0 |
| `najiama/oof-and-test-predictions-rental-price` | Naji blend OOF and test predictions | Unknown |

Downloaded locally under `/tmp/kaggle-oof-banks/`, not inside the git repo.

Also downloaded, not attached to the current notebook:

- `helloromiro/rental-price-oof-distributions` (attached up to v11; dropped in v12 because its KF42 OOF shows the neighbour-residual artifact)
- `mauregato/s7e1-rental-price-48-geospatial-features`

## Public notebooks used as sources

Loss and feature screens:

- https://www.kaggle.com/code/tharunedirisinghe/which-loss-fits-skewed-prices-measure-it-first
- https://www.kaggle.com/code/marcmaldonado/rental-price-should-you-log-the-target
- https://www.kaggle.com/code/onetwonet/rental-prices-what-helped-and-what-did-not
- https://www.kaggle.com/code/sadamtorres/rental-price-11-models-1-split-what-moved-cv
- https://www.kaggle.com/code/takayuki0127/rental-price-ps-2027-1-tweedie-power-gamma-xg
- https://www.kaggle.com/code/denpugovkin/rental-price-gamma-vs-l2-on-shared-folds

Stacking and corrections:

- https://www.kaggle.com/code/abishek9324/s7e1-114-public-models-what-does-the-blend-need
- https://www.kaggle.com/code/generaterealdata/rental-price-33-models-what-helped-lb-93-56
- https://www.kaggle.com/code/omralinovtllama/rental-price-deep-eda-strongest-baselines
- https://www.kaggle.com/code/goodpjw2008/s7e1-group-fixes-two-domain-nn-lb-93-41
- https://www.kaggle.com/code/helloromiro/s7e1-interactive-oof-blend-lab-10-city-maps

Public-score leaning, documented and not used:

- https://www.kaggle.com/code/generaterealdata/rental-price-improve-your-public-score-lb-92-08
- https://www.kaggle.com/code/sefacicek46/lb-92-08-top-1-missing-signals-private-lb-warning

## Local code map

| Path | Role |
|---|---|
| `src/cv.py` | frozen folds |
| `src/features.py` | basic features and original priors |
| `src/train_gamma_blend.py` | own Gamma / Tweedie blend |
| `src/exp_public_ideas.py` | public feature and loss screen |
| `src/stack_public_oof.py` | local public-bank stack |
| `src/group_correct.py` | group residual correction screen |
| `src/stack_lib.py` | rebuilds the v9 stack, scores new columns |
| `src/exp_next.py` | LightGBM original-rows, Huber, seed experiments |
| `src/exp_nn.py` | Gamma MLP, two-domain MLP, GA2M |
| `src/exp_effects.py`, `src/check_effects_*.py` | group-effect column and its leak checks |
| `src/exp_prune.py`, `src/exp_prune_nested.py` | stack pruning, in-sample and nested |
| `src/exp_clean_banks.py`, `src/exp_final_candidate.py` | bank subsets, v12 stack |
| `src/exp_levers.py`, `src/exp_segstack.py` | round-2 levers: ratio target, XGB/Cat + original rows, ExtraTrees, KNN, hill climbing, level-2 LightGBM, segment stacks |
| `src/exp_nonneg.py`, `src/exp_nnls.py`, `src/exp_neg_diag.py`, `src/exp_leak_scan.py` | non-negative stacking and the `grd_stack` nested-stack leak diagnosis |
| `src/exp_noleak.py`, `src/exp_noleak_banks.py`, `src/exp_noleak_select.py` | leak-free stack variants (v14 recipe: no `grd_stack`, NNLS) |
| `model_pkg/rental_price_gbdt/` | Kaggle Model source: `features.py`, `predict.py`, README model card, LICENSE |
| `scripts/build_kaggle_model.py` | trains and packages the Kaggle Model into `models/kaggle_model/` (gitignored), round-trip check |
| `scripts/build_model_notebook.py` | builds the public inference notebook for the Kaggle Model |
| `scripts/build_oof_bank.py`, `model_pkg/oof_bank/README.md` | packages and leak-scans the public KF42 OOF bank dataset (`kaggle_push/oof_bank/`, gitignored) |
| `oof/exp/` | OOF / test predictions of the January 2 experiments |
| `scripts/build_notebook.py` | builds the public notebook |
| `scripts/backup_to_pics.sh` | 30-minute backup |
| `logs/` | measured CV results |
| `oof/` | local out-of-fold and test predictions |

## Runtime constraints

- Work in `/tmp/kaggle-predict-rental-price`. The pics volume creates AppleDouble
  `._*` files that break git and venvs.
- Back up with `bash scripts/backup_to_pics.sh`.
- Submit only by running the public notebook and submitting that notebook's
  `submission.csv`.
- After a new public score, rename the notebook title so it ends with
  `| LB <score>`. Kaggle titles must stay within 50 characters.
- Do not commit unless asked.
