"""Create sample CSV inputs for the app / API demo (run from the project root: python scripts/make_samples.py).

- sample_cars.csv        : 25 real test-set cars WITHOUT price (what a user would upload)
- sample_messy.csv       : edge cases the examiner may try (missing values, unknown categories, invalid values,
                           extreme values, reordered + extra columns)
- sample_cars_labeled.csv: same 25 cars WITH the true price, to compare predictions with reality
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

C.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
test = pd.read_csv(C.TEST_FILE, low_memory=False).sample(25, random_state=C.SEED)
test[C.INPUT_COLUMNS].to_csv(C.SAMPLES_DIR / "sample_cars.csv", index=False)
test[C.INPUT_COLUMNS + [C.TARGET_REG, C.TARGET_CLF]].to_csv(C.SAMPLES_DIR / "sample_cars_labeled.csv", index=False)

messy = pd.DataFrame([
    # note: columns deliberately in a different order + an extra column + a 'price' column that must be ignored
    {"note": "complete, valid", "manufacturer": "Toyota", "year": 2019, "odometer": 45000, "model": "camry se",
     "condition": "excellent", "fuel": "gas", "type": "sedan", "drive": "fwd", "state": "ca", "price": 99999},
    {"note": "only required fields", "manufacturer": "honda", "year": 2012},
    {"note": "unknown manufacturer + unknown color", "manufacturer": "lada", "year": 2005, "odometer": 150000,
     "paint_color": "neon pink"},
    {"note": "year as text (invalid)", "manufacturer": "ford", "year": "two thousand", "odometer": 80000},
    {"note": "missing manufacturer (invalid)", "manufacturer": "", "year": 2015},
    {"note": "year in the future (invalid)", "manufacturer": "bmw", "year": 2035},
    {"note": "extreme odometer (invalid)", "manufacturer": "chevrolet", "year": 2010, "odometer": 9_999_999},
    {"note": "negative odometer (invalid)", "manufacturer": "nissan", "year": 2016, "odometer": -5},
    {"note": "extreme but valid: new Porsche", "manufacturer": "porsche", "year": 2025, "odometer": 1200,
     "model": "911 turbo s", "cylinders": "6 cylinders", "drive": "4wd", "type": "coupe", "condition": "like new"},
    {"note": "very old but in scope", "manufacturer": "chevrolet", "year": 1981, "odometer": 210000, "type": "pickup",
     "cylinders": "8 cylinders", "drive": "rwd"},
    {"note": "latitude out of range (warning)", "manufacturer": "kia", "year": 2020, "lat": 123.0, "long": -80.0},
    {"note": "odometer with comma", "manufacturer": "jeep", "year": 2017, "odometer": "98,500", "type": "SUV ",
     "drive": "4WD"},
])
cols = ["note", "price", "odometer", "year", "manufacturer", "model", "condition", "fuel", "type", "drive", "state",
        "paint_color", "cylinders", "lat", "long"]
messy[cols].to_csv(C.SAMPLES_DIR / "sample_messy.csv", index=False)
print("written:", sorted(p.name for p in C.SAMPLES_DIR.glob("*.csv")))
