# Predict Rental Price

Local training code for the Kaggle Playground competition
[Predict Rental Price](https://www.kaggle.com/competitions/playground-predict-rental-price).

Working copy lives in `/tmp/kaggle-predict-rental-price`. Every 30 minutes it is
backed up to `/Volumes/pics/kaggle/rent` with `scripts/backup_to_pics.sh`.
Competition files stay out of git. Competition submissions go through the public
notebook only. After a new public score, the notebook title is renamed to end
with `| LB <score>`.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Download data after accepting the competition rules:

```bash
.venv/bin/kaggle competitions download -c playground-predict-rental-price -p data
unzip -o data/playground-predict-rental-price.zip -d data
.venv/bin/kaggle datasets download -d aaravagarwal411/rental-prices-europe-original \
  -p external/original --unzip
```

## Run

```bash
.venv/bin/python -m src.eda
.venv/bin/python -m src.baseline_lgb
```

Validation uses `KFold(5, shuffle=True, random_state=42)` and RMSE, matching the
competition metric. Public leaderboard scores currently sit well below local CV
because the public split is about 20% of test; model choice follows CV.

See `docs/status.md` for what worked and what did not, and
`docs/dependencies.md` for packages, datasets, and notebook inputs.

## Rules

Do not commit `train.csv`, `test.csv`, or other competition files. External
original listings come from Gyódi & Nawaro (Zenodo, CC BY 4.0), republished on
Kaggle as `aaravagarwal411/rental-prices-europe-original`.
