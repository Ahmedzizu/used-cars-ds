"""Loading, cleaning and splitting the data — one function every notebook calls."""
from __future__ import annotations

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .cleaning import band_thresholds, clean_raw, make_price_band


def prepare_data(force: bool = False) -> dict:
    """sample -> clean -> split 80/20 -> price bands from TRAIN thresholds -> save to data/processed.

    The split is stratified on price quintiles so train and test cover the same price range.
    Returns a dict with train, test, the cleaning audit and the band thresholds.
    """
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    meta_file = C.DATA_PROCESSED / "split_meta.json"
    if not force and C.TRAIN_FILE.exists() and C.TEST_FILE.exists() and meta_file.exists():
        return load_data()

    raw = pd.read_csv(C.DATA_SAMPLE, low_memory=False)
    clean, audit = clean_raw(raw)

    strata = pd.qcut(clean[C.TARGET_REG], 5, labels=False)   # only used to balance the split
    train, test = train_test_split(clean, test_size=C.TEST_SIZE, random_state=C.SEED, stratify=strata)

    thresholds = band_thresholds(train[C.TARGET_REG])        # learned from TRAIN only
    train = train.assign(**{C.TARGET_CLF: make_price_band(train[C.TARGET_REG], thresholds)})
    test = test.assign(**{C.TARGET_CLF: make_price_band(test[C.TARGET_REG], thresholds)})

    clean.to_csv(C.CLEAN_FILE, index=False)
    train.to_csv(C.TRAIN_FILE, index=False)
    test.to_csv(C.TEST_FILE, index=False)
    audit.to_csv(C.DATA_PROCESSED / "cleaning_audit.csv", index=False)
    meta = {"band_thresholds": thresholds, "n_train": len(train), "n_test": len(test), "seed": C.SEED}
    meta_file.write_text(json.dumps(meta, indent=2))
    return {"train": train, "test": test, "audit": audit, "thresholds": thresholds, "raw": raw, "clean": clean}


def load_data() -> dict:
    meta = json.loads((C.DATA_PROCESSED / "split_meta.json").read_text())
    return {
        "train": pd.read_csv(C.TRAIN_FILE, low_memory=False),
        "test": pd.read_csv(C.TEST_FILE, low_memory=False),
        "audit": pd.read_csv(C.DATA_PROCESSED / "cleaning_audit.csv"),
        "thresholds": tuple(meta["band_thresholds"]),
    }


def xy(df: pd.DataFrame, task: str):
    """Split a frame into model inputs X and target y. Targets never enter X."""
    X = df[C.INPUT_COLUMNS].copy()
    y = df[C.TARGET_REG] if task == "regression" else df[C.TARGET_CLF]
    return X, y
