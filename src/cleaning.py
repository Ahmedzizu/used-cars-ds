"""Step 1 of preprocessing: rule-based cleaning of the raw sample.

These rules do NOT learn anything from the data (no means, no medians), so they can be applied
before the train/test split without leakage. Everything that *learns* (imputation, scaling,
encoding, outlier limits) lives in `preprocessing.py` and is fitted on the training set only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _log(report: list, step: str, before: int, after: int, note: str = "") -> None:
    report.append({"step": step, "rows_before": before, "rows_after": after,
                   "rows_removed": before - after, "note": note})


def clean_raw(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean a raw Craigslist sample. Returns (clean_df, audit_report)."""
    report: list[dict] = []
    df = df.copy()
    n = len(df)
    _log(report, "start (raw sample)", n, n)

    # 1) Target must be a valid number inside the realistic range -------------------------------
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    before = len(df)
    df = df[df["price"].between(C.PRICE_MIN, C.PRICE_MAX)]
    _log(report, "invalid price removed", before, len(df),
         f"kept {C.PRICE_MIN:,} <= price <= {C.PRICE_MAX:,} (0, 1, 1e24 are fake listings)")

    # 2) Year: required, and inside project scope -----------------------------------------------
    before = len(df)
    df = df[df["year"].notna() & (df["year"] >= C.YEAR_MIN) & (df["year"] <= C.REFERENCE_YEAR + 1)]
    _log(report, "missing / out-of-scope year removed", before, len(df),
         f"kept {C.YEAR_MIN} <= year <= {C.REFERENCE_YEAR + 1}")

    # 3) Odometer readings that cannot be trusted become missing (they will be imputed later) ---
    bad_odo = ((df["odometer"] > C.ODOMETER_MAX) | (df["odometer"] <= 0)
               | (df["odometer_broken"] == 1) | (df["odometer_rolled_over"] == 1))
    df.loc[bad_odo, "odometer"] = np.nan
    _log(report, "untrustworthy odometer set to missing", len(df), len(df),
         f"{int(bad_odo.sum()):,} values (>1M miles, <=0, broken or rolled-over flag)")

    # 4) Duplicates: same car re-posted ----------------------------------------------------------
    before = len(df)
    key = ["price", "year", "manufacturer", "model", "odometer", "region"]
    df = df.drop_duplicates(subset=key, keep="first")
    _log(report, "duplicate listings removed (same details)", before, len(df), "key: " + ", ".join(key))

    before = len(df)
    vin = df["VIN"].astype("string").str.upper().str.strip()
    vin_dup = vin.notna() & (vin.str.len() == 17) & vin.duplicated(keep="first")
    df = df[~vin_dup]
    _log(report, "duplicate listings removed (same VIN)", before, len(df),
         "same car posted again with different price/details")

    # 5) Normalise text categories (lower-case, trimmed) ---------------------------------------
    for col in C.ORIGINAL_CAT + ["model"]:
        df[col] = df[col].astype("string").str.strip().str.lower()

    # 6) Drop unused / leaking columns --------------------------------------------------------
    df = df.drop(columns=[c for c in C.DROP_COLUMNS if c in df.columns])
    _log(report, "unused / leaking columns dropped", len(df), len(df), f"{len(C.DROP_COLUMNS)} columns")

    df = df.reset_index(drop=True)
    return df, pd.DataFrame(report)


def make_price_band(price: pd.Series, thresholds: tuple[float, float]) -> pd.Series:
    """cheap / mid / expensive using two price thresholds learned from the TRAINING set."""
    low, high = thresholds
    band = np.where(price <= low, "cheap", np.where(price <= high, "mid", "expensive"))
    return pd.Series(band, index=price.index, name=C.TARGET_CLF)


def band_thresholds(train_price: pd.Series) -> tuple[float, float]:
    """33rd and 67th percentiles of training prices -> three equally sized classes."""
    return float(train_price.quantile(1 / 3)), float(train_price.quantile(2 / 3))
