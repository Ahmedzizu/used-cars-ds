"""Inference: validate new records, then apply the SAVED pipelines (no retraining).

    New data -> validate_records() -> saved Pipeline (preprocessing + model) -> predictions

Used by the Streamlit app, the REST API and the tests, so all three behave identically.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .models import load_meta, load_model

# ------------------------------------------------------------------ input schema
NUMERIC_RULES = {          # column: (min, max, required)
    "year": (C.YEAR_MIN, C.REFERENCE_YEAR + 1, True),
    "odometer": (0, C.ODOMETER_MAX, False),
    "lat": (-90, 90, False),
    "long": (-180, 180, False),
    "image_count": (0, 100, False),
}
CATEGORICAL = [c for c in C.INPUT_COLUMNS if c not in NUMERIC_RULES]


@lru_cache(maxsize=1)
def known_categories() -> dict[str, list[str]]:
    """Categories seen in training (saved by notebook 04) - used for dropdowns and warnings."""
    path = C.MODELS_DIR / "known_categories.json"
    return json.loads(path.read_text()) if path.exists() else {}


@dataclass
class ValidationResult:
    data: pd.DataFrame                      # cleaned records, columns = C.INPUT_COLUMNS
    valid: pd.Series                        # True where the row can be predicted
    row_errors: pd.Series                   # error text per row ("" when valid)
    row_warnings: pd.Series                 # warning text per row
    messages: list[str] = field(default_factory=list)   # file-level messages (columns etc.)

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())


def validate_records(df: pd.DataFrame) -> ValidationResult:
    """Check and clean user input. Never raises for bad *values*: every problem becomes a readable message."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("No records were provided.")
    messages: list[str] = []
    df = df.copy()
    # 1) column names: case/space-insensitive, any order -----------------------------------------
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    rename = {"lon": "long", "lng": "long", "longitude": "long", "latitude": "lat", "make": "manufacturer",
              "brand": "manufacturer", "mileage": "odometer", "miles": "odometer"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns and v not in df.columns})
    missing_required = [c for c in C.REQUIRED_INPUTS if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required column(s): {', '.join(missing_required)}. "
                         f"Expected columns: {', '.join(C.INPUT_COLUMNS)}")
    extra = [c for c in df.columns if c not in C.INPUT_COLUMNS]
    if extra:
        messages.append(f"Ignored {len(extra)} unknown column(s): {', '.join(extra[:10])}"
                        + (" (price is never used as an input)" if "price" in extra else ""))
    absent = [c for c in C.INPUT_COLUMNS if c not in df.columns]
    if absent:
        messages.append(f"Column(s) not provided, treated as missing and imputed: {', '.join(absent)}")
        for c in absent:
            df[c] = np.nan
    out = df[C.INPUT_COLUMNS].copy().reset_index(drop=True)

    errors = pd.Series([[] for _ in range(len(out))])
    warns = pd.Series([[] for _ in range(len(out))])

    # 2) numeric columns -------------------------------------------------------------------------
    for col, (lo, hi, required) in NUMERIC_RULES.items():
        raw = out[col]
        num = pd.to_numeric(raw.astype(str).str.replace(",", "").str.strip()
                            .replace({"": np.nan, "nan": np.nan, "None": np.nan}), errors="coerce")
        not_number = raw.notna() & raw.astype(str).str.strip().ne("") & num.isna()
        for i in np.where(not_number)[0]:
            errors[i].append(f"{col}='{raw.iloc[i]}' is not a number")
        if required:
            for i in np.where(num.isna() & ~not_number)[0]:
                errors[i].append(f"{col} is required")
        out_of_range = num.notna() & ~num.between(lo, hi)
        for i in np.where(out_of_range)[0]:
            if col in ("year", "odometer"):
                errors[i].append(f"{col}={num.iloc[i]:g} is outside the supported range [{lo:g}, {hi:g}]")
            else:
                warns[i].append(f"{col}={num.iloc[i]:g} out of range -> treated as missing")
        if col not in ("year", "odometer"):
            num = num.where(~out_of_range)
        out[col] = num

    # 3) categorical columns ---------------------------------------------------------------------
    known = known_categories()
    for col in CATEGORICAL:
        s = out[col].astype("string").str.strip().str.lower()
        s = s.mask(s.isin(["", "nan", "none", "null", "n/a", "na", "?"]))
        if col == "manufacturer":
            for i in np.where(s.isna())[0]:
                errors[i].append("manufacturer is required")
        if col in known and col != "model":
            unseen = s.notna() & ~s.isin(known[col])
            for i in np.where(unseen)[0]:
                warns[i].append(f"{col}='{s.iloc[i]}' was not seen in training -> treated as 'other/infrequent'")
        out[col] = s.astype(object).where(s.notna(), np.nan)

    # 4) missing optional values (just informative) ---------------------------------------------
    n_missing = out[[c for c in C.INPUT_COLUMNS if c not in C.REQUIRED_INPUTS]].isna().sum(axis=1)
    for i in np.where(n_missing > 0)[0]:
        warns[i].append(f"{n_missing.iloc[i]} optional field(s) empty -> imputed")

    valid = errors.apply(len) == 0
    return ValidationResult(out, valid, errors.apply("; ".join), warns.apply("; ".join), messages)


# ------------------------------------------------------------------ predictor
class CarPricePredictor:
    """Loads the saved pipelines once and serves predictions for all three tasks."""

    def __init__(self):
        self.summary = json.loads((C.MODELS_DIR / "model_summary.json").read_text())
        self.regressors = {n: load_model(n) for n in self.summary["regressors"]}
        self.classifiers = {n: load_model(n) for n in self.summary["classifiers"]}
        self.kmeans = load_model("kmeans_pipeline")
        self.cluster_meta = load_meta("kmeans_pipeline")
        self.best_regressor = self.summary["best_regressor"]
        self.best_classifier = self.summary["best_classifier"]

    def predict(self, df: pd.DataFrame, regressor: str | None = None, classifier: str | None = None) -> pd.DataFrame:
        """Validate + predict. Returns the input rows plus prediction columns and status messages."""
        regressor = regressor or self.best_regressor
        classifier = classifier or self.best_classifier
        if regressor not in self.regressors:
            raise ValueError(f"Unknown regression model '{regressor}'. Choose from {list(self.regressors)}")
        if classifier not in self.classifiers:
            raise ValueError(f"Unknown classification model '{classifier}'. Choose from {list(self.classifiers)}")
        v = validate_records(df)
        res = v.data.copy()
        res["predicted_price"] = np.nan
        res["predicted_band"] = None
        for band in C.PRICE_BANDS:
            res[f"prob_{band}"] = np.nan
        res["cluster"] = pd.NA
        res["cluster_name"] = None
        if v.n_valid:
            X = v.data[v.valid]
            res.loc[v.valid, "predicted_price"] = np.round(self.regressors[regressor].predict(X), 0)
            clf = self.classifiers[classifier]
            proba = clf.predict_proba(X)
            order = list(clf.classes_)
            res.loc[v.valid, "predicted_band"] = clf.predict(X)
            for band in C.PRICE_BANDS:
                res.loc[v.valid, f"prob_{band}"] = np.round(proba[:, order.index(band)], 4)
            clusters = self.kmeans.predict(X)
            res.loc[v.valid, "cluster"] = clusters
            names = self.cluster_meta.get("cluster_names", {})
            res.loc[v.valid, "cluster_name"] = [names.get(str(c), f"cluster {c}") for c in clusters]
        res["status"] = np.where(v.valid, "ok", "error")
        res["errors"] = v.row_errors.values
        res["warnings"] = v.row_warnings.values
        res.attrs["messages"] = v.messages
        res.attrs["models"] = {"regressor": regressor, "classifier": classifier}
        return res
