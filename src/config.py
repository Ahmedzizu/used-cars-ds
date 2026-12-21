"""Project-wide settings: paths, random seed, column groups and valid ranges.

Every notebook, the app and the API import from here, so a value is defined once.
"""
from pathlib import Path

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "vehicles.csv"
DATA_SAMPLE = ROOT / "data" / "interim" / "vehicles_sample_50k.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
TRAIN_FILE = DATA_PROCESSED / "train.csv"
TEST_FILE = DATA_PROCESSED / "test.csv"
CLEAN_FILE = DATA_PROCESSED / "vehicles_clean.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"
SAMPLES_DIR = ROOT / "data" / "samples"

# ---------------------------------------------------------------- targets
TARGET_REG = "price"          # regression target (US dollars)
TARGET_CLF = "price_band"     # classification target, derived from price
PRICE_BANDS = ["cheap", "mid", "expensive"]

# ---------------------------------------------------------------- valid ranges (invalid records)
# Outside these ranges a value is a data-entry error / placeholder, not a real car.
PRICE_MIN, PRICE_MAX = 500, 200_000       # "$0", "$1", "$1e24" are fake listings
YEAR_MIN = 1980                           # scope: everyday used cars (classics are a different market)
ODOMETER_MAX = 1_000_000                  # miles; above this is impossible for a car
REFERENCE_YEAR = 2026                     # year of the listings (posting dates Sep-Nov 2026)

# ---------------------------------------------------------------- columns
# Raw columns a user must/can provide for a prediction (what is known when the ad is posted)
INPUT_COLUMNS = [
    "year", "odometer", "manufacturer", "model", "condition", "cylinders", "fuel",
    "title_status", "transmission", "drive", "type", "paint_color", "state",
    "seller_type", "lat", "long", "image_count",
]
REQUIRED_INPUTS = ["year", "manufacturer"]   # the rest may be missing and will be imputed

# Columns dropped during cleaning and why (also shown in the report)
DROP_COLUMNS = {
    "id": "identifier", "url": "link", "region_url": "link", "image_url": "link",
    "image_urls": "link", "VIN": "serial number (used only for duplicate detection)",
    "description": "free text, may contain the price (leakage)", "title": "free text, may contain the price (leakage)",
    "size": "100% missing", "county": "100% missing", "other_attributes": "~99% missing",
    "monthly_payment": "~98% missing and derived from price (target leakage)",
    "updated_date": "~61% missing, not needed", "address_street": "duplicate location info",
    "address_city": "duplicate location info", "address_state": "duplicate location info",
    "address_postal_code": "duplicate location info", "address_country": "duplicate location info",
    "region": "384 values; state + lat/long already describe location",
    "delivery_available": "dealer service flag, not a car property",
    "odometer_broken": "used to invalidate odometer, then dropped",
    "odometer_rolled_over": "used to invalidate odometer, then dropped",
    "posting_date": "used to confirm listing period, then dropped",
}

# Feature groups used by the preprocessing pipeline
ORIGINAL_NUM = ["year", "odometer", "lat", "long", "image_count"]
ORIGINAL_CAT = ["manufacturer", "condition", "cylinders", "fuel", "title_status", "transmission",
                "drive", "type", "paint_color", "state", "seller_type"]
ENGINEERED_NUM = ["car_age", "miles_per_year", "cylinders_num", "lat", "long", "image_count", "odometer"]
ENGINEERED_CAT = ["manufacturer", "model_base", "condition", "fuel", "title_status", "transmission",
                  "drive", "type", "paint_color", "state", "seller_type"]

# Clustering uses only car specifications (never price / price_band)
CLUSTER_NUM = ["car_age", "odometer", "cylinders_num"]
CLUSTER_CAT = ["body_group", "fuel", "drive"]
