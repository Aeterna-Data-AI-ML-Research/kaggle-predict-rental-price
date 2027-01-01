from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXTERNAL = ROOT / "external"
ORIGINAL = EXTERNAL / "original" / "rental_prices_original.csv"
OOF = ROOT / "oof"
SUBMISSIONS = ROOT / "submissions"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"

TRAIN = DATA / "train.csv"
TEST = DATA / "test.csv"
SAMPLE_SUBMISSION = DATA / "sample_submission.csv"

COMPETITION = "playground-predict-rental-price"
KAGGLE_USER = "moranzavdi"
TARGET = "price"
ID_COL = "id"

FEATURE_COLS = [
    "city",
    "day_type",
    "room_type",
    "person_capacity",
    "host_is_superhost",
    "multi",
    "biz",
    "cleanliness_rating",
    "guest_satisfaction_overall",
    "bedrooms",
    "dist",
    "metro_dist",
    "attr_index_norm",
    "rest_index_norm",
    "lng",
    "lat",
]
CAT_COLS = ["city", "day_type", "room_type"]
