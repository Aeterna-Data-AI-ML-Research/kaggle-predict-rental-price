"""Write dataset-metadata.json for the OOF bank: files, columns, sources, cover.

Kaggle's usability score counts a subtitle, tags, a description, a cover image,
sources (provenance), an update frequency, a license, and a description for
every file and column. This script fills all of them from models.csv, so the
metadata always matches the files.

    python scripts/oof_bank_metadata.py            # rewrite the metadata only
    kaggle datasets metadata moranzavdi/rental-price-honest-kf42-oof-bank \
        -p kaggle_push/oof_bank --update             # push it, no new version
"""
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_push" / "oof_bank"
COVER = ROOT / "model_pkg" / "oof_bank" / "dataset-cover-image.png"
N_TRAIN, N_TEST = 192_681, 82_578

MODELS_CSV_COLUMNS = [
    ("name", "string", "Model name. Its predictions are in oof_<name>.npy and test_<name>.npy."),
    ("family", "string", "Model family, for example LightGBM, XGBoost, CatBoost, MLP, KNN."),
    ("loss_or_target", "string", "Training loss or target transform, for example Gamma, Tweedie 1.9, log1p."),
    ("features", "string", "Feature set the model was trained on."),
    ("note", "string", "Extra details: seeds, weight of the original rows, version the model was added in."),
    ("oof_rmse", "numeric", "Out-of-fold RMSE on train.csv with the frozen KFold(5, 42) folds. Lower is better."),
    ("leak_scan_per_fold_resid", "numeric",
     "Worst per-fold residual when this column is regressed on all other columns. "
     "Near 0 would mean a nested-stack mix of other columns (a leak); every value here is well above 0."),
]

SOURCES = """\
Collection methodology: every file was produced by our own training code
(public repository https://github.com/Aeterna-Data-AI-ML-Research/kaggle-predict-rental-price,
scripts/build_oof_bank.py). Each model was trained 5 times on the frozen folds
KFold(n_splits=5, shuffle=True, random_state=42) of train.csv. The out-of-fold
file holds the prediction of the fold model that did not see that row; the test
file is the plain average of the 5 fold models. No public-leaderboard tuning and
no hand edits. Every column passed a leak scan for nested-stack mixes.

Sources:
1. Kaggle Playground competition "Predict Rental Price" (train.csv, test.csv),
   https://www.kaggle.com/competitions/playground-predict-rental-price, CC BY 4.0.
   Only predictions are shared here, no features or labels.
2. Original listings: Gyodi, K. & Nawaro, L. (2021), Determinants of Airbnb prices
   in European cities: A spatial econometrics approach, Zenodo,
   https://doi.org/10.5281/zenodo.4446043, CC BY 4.0, via the Kaggle dataset
   aaravagarwal411/rental-prices-europe-original. Used for price priors and as
   extra training rows.
"""


def file_resources(models: pd.DataFrame) -> list[dict]:
    res = [
        {"path": "folds.npy",
         "description": f"Fold id (0-4) of every train.csv row, in file order ({N_TRAIN:,} int values). "
                        "KFold(n_splits=5, shuffle=True, random_state=42). Check that your folds match before stacking."},
        {"path": "train_ids.npy",
         "description": f"The train.csv id column ({N_TRAIN:,} values) in the row order every oof_*.npy file uses."},
        {"path": "test_ids.npy",
         "description": f"The test.csv id column ({N_TEST:,} values) in the row order every test_*.npy file uses."},
        {"path": "models.csv",
         "description": "One row per model: family, loss or target, features, notes, OOF RMSE and leak-scan residual.",
         "schema": {"fields": [{"name": n, "description": d} for n, _, d in MODELS_CSV_COLUMNS]}},  # Kaggle keeps its own types,
        {"path": "README.md", "description": "The dataset card: file list, model table, usage code, stacking rules and credits."},
    ]
    for r in models.itertuples():
        what = f"{r.family}, {r.loss_or_target}; features: {r.features}"
        if isinstance(r.note, str) and r.note:
            what += f"; {r.note}"
        res.append({"path": f"oof_{r.name}.npy",
                    "description": f"Out-of-fold price predictions of {r.name} for train.csv ({N_TRAIN:,} floats, "
                                   f"order of train_ids.npy). {what}. OOF RMSE {r.oof_rmse:.3f}."})
        res.append({"path": f"test_{r.name}.npy",
                    "description": f"Test price predictions of {r.name} ({N_TEST:,} floats, order of test_ids.npy): "
                                   f"the average of its 5 fold models. {what}."})
    for f in sorted(OUT.glob("s*_folds.npy")):
        sd = f.name.split("_")[0][1:]
        res.append({"path": f.name, "description": f"Fold id (0-4) of every train.csv row for the extra split "
                    f"KFold(n_splits=5, shuffle=True, random_state={sd}) ({N_TRAIN:,} int values)."})
        for g in sorted(OUT.glob(f"s{sd}_oof_*.npy")):
            name = g.name[len(f"s{sd}_oof_"):-4]
            res.append({"path": g.name, "description": f"Out-of-fold predictions of {name} retrained on split "
                        f"{sd} ({N_TRAIN:,} floats, order of train_ids.npy). Stack it only with s{sd}_folds.npy."})
            res.append({"path": f"s{sd}_test_{name}.npy", "description": f"Test predictions of {name} retrained "
                        f"on split {sd}: the average of its 5 fold models ({N_TEST:,} floats, order of test_ids.npy)."})
    return res


NPY_COLUMN = {
    "folds": ("fold", "numeric", "Fold id 0-4 of this train.csv row."),
    "ids": ("id", "id", "Competition row id, in the row order every prediction file uses."),
    "oof": ("price_pred", "numeric", "Out-of-fold predicted nightly price (same units as train.csv price) for this train.csv row."),
    "test": ("price_pred", "numeric", "Predicted nightly price (same units as train.csv price) for this test.csv row."),
}


def add_npy_schema(res: list[dict]) -> list[dict]:
    """Every .npy file is one column: describe it, so each file has a column descriptor."""
    for r in res:
        p = r["path"]
        if not p.endswith(".npy"):
            continue
        kind = ("folds" if p.endswith("folds.npy") else "ids" if p.endswith("_ids.npy")
                else "oof" if "oof_" in p else "test")
        n, t, d = NPY_COLUMN[kind]
        r["schema"] = {"fields": [{"name": n, "type": t, "description": d}]}
    return res


def write_metadata(out: Path = OUT) -> None:
    models = pd.read_csv(out / "models.csv")
    meta = {
        "title": "Rental Price Honest KF42 OOF Bank",
        "id": "moranzavdi/rental-price-honest-kf42-oof-bank",
        "subtitle": f"{len(models)} level-1 models, leak-scanned, frozen KFold(5, 42) folds",
        "description": (ROOT / "model_pkg" / "oof_bank" / "README.md").read_text(),
        "licenses": [{"name": "Attribution 4.0 International (CC BY 4.0)"}],  # the name the metadata-update API accepts
        "keywords": ["tabular", "regression", "gradient boosting", "ensembling"],
        "resources": add_npy_schema(file_resources(models)),
        "userSpecifiedSources": SOURCES,
        "expectedUpdateFrequency": "never",
    }
    if COVER.exists():
        shutil.copy(COVER, out / COVER.name)
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    missing = {p.name for p in out.glob("*") if p.suffix in {".npy", ".csv", ".md"}} - {r["path"] for r in meta["resources"]}
    assert not missing, f"files without a description: {missing}"
    print("metadata:", len(meta["resources"]), "files described")


if __name__ == "__main__":
    write_metadata()
