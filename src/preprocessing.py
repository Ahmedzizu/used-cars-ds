"""Step 2 of preprocessing: the reusable scikit-learn pipeline.

    raw record -> FeatureEngineer -> [OutlierCapper] -> ColumnTransformer -> [PCA] -> model

Everything that learns from data is inside the Pipeline, so `pipeline.fit(X_train)` learns only
from training rows and `pipeline.predict(X_new)` re-uses exactly the same transformations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C


# ============================================================== feature engineering
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates new columns from the raw inputs (row by row, nothing is learned).

    - car_age        = reference year - year              (older car -> cheaper)
    - miles_per_year = odometer / max(car_age, 1)          (how hard the car was used)
    - cylinders_num  = "6 cylinders" -> 6                  (text -> number)
    - model_base     = first word of model ("f-150 xlt" -> "f-150", "f150" -> "f-150")
    - body_group     = 13 body types grouped into car / suv / truck / van / other (used for clustering)
    """

    BODY_GROUPS = {"sedan": "car", "coupe": "car", "hatchback": "car", "convertible": "car", "wagon": "car",
                   "suv": "suv", "offroad": "suv", "pickup": "truck", "truck": "truck",
                   "van": "van", "mini-van": "van", "bus": "van", "other": "other"}

    def __init__(self, reference_year: int = C.REFERENCE_YEAR):
        self.reference_year = reference_year

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        year = pd.to_numeric(X["year"], errors="coerce")
        odo = pd.to_numeric(X["odometer"], errors="coerce")
        X["car_age"] = (self.reference_year - year).clip(lower=0)
        X["miles_per_year"] = odo / X["car_age"].clip(lower=1)
        cyl = X["cylinders"].astype("string").str.extract(r"(\d+)")[0]
        X["cylinders_num"] = pd.to_numeric(cyl, errors="coerce").astype(float)
        model = X["model"].astype("string").str.lower().str.strip()
        base = model.str.extract(r"^([a-z0-9\-]+)")[0]
        X["model_base"] = base.str.replace(r"^f(\d{3})$", r"f-\1", regex=True)
        X["body_group"] = X["type"].astype("string").str.lower().map(self.BODY_GROUPS)
        # string dtype -> object with np.nan so scikit-learn imputers understand it
        for col in X.columns:
            if pd.api.types.is_string_dtype(X[col]) or X[col].dtype == object:
                X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(input_features or []) + ["car_age", "miles_per_year", "cylinders_num", "model_base", "body_group"])


# ============================================================== outliers (learned on train)
class OutlierCapper(BaseEstimator, TransformerMixin):
    """Caps (winsorizes) numeric columns at limits learned from the training data.

    method="iqr"    -> [Q1 - k*IQR, Q3 + k*IQR]  (k = 1.5)
    method="zscore" -> [mean - z*std, mean + z*std] (z = 3)
    method=None     -> do nothing (keep all valid observations)
    Capping keeps the row (no information lost) but limits extreme influence on linear models.
    """

    def __init__(self, columns=None, method="iqr", k=1.5, z=3.0):
        self.columns = columns
        self.method = method
        self.k = k
        self.z = z

    def fit(self, X, y=None):
        self.limits_ = {}
        if self.method is None:
            return self
        for col in self.columns or []:
            s = pd.to_numeric(X[col], errors="coerce")
            if self.method == "iqr":
                q1, q3 = s.quantile([0.25, 0.75])
                lo, hi = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)
            elif self.method == "zscore":
                lo, hi = s.mean() - self.z * s.std(), s.mean() + self.z * s.std()
            else:
                raise ValueError(f"unknown method {self.method}")
            self.limits_[col] = (float(lo), float(hi))
        return self

    def transform(self, X):
        X = X.copy()
        for col, (lo, hi) in getattr(self, "limits_", {}).items():
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float).clip(lo, hi)
        return X


# ============================================================== column transformer
def _scaler(name):
    return {"standard": StandardScaler(), "minmax": MinMaxScaler(), None: "passthrough",
            "none": "passthrough"}[name]


def build_column_transformer(num_cols, cat_cols, num_impute="median", cat_impute="most_frequent",
                             scaler="standard", add_indicator=False, min_frequency=30, encoder="onehot"):
    """Imputation + scaling for numbers, imputation + one-hot encoding for categories."""
    if cat_impute == "constant":
        cat_imputer = SimpleImputer(strategy="constant", fill_value="missing")
    else:
        cat_imputer = SimpleImputer(strategy=cat_impute)
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy=num_impute, add_indicator=add_indicator)),
        ("scale", _scaler(scaler)),
    ])
    if encoder == "onehot":
        # rare categories (< min_frequency rows in train) are grouped into one "infrequent" column,
        # categories never seen in training are ignored at prediction time
        enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                            sparse_output=False)
    else:
        # one integer per category (fewer columns, but implies a fake order: audi=0 < bmw=1 < ...)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, min_frequency=min_frequency)
    cat_pipe = Pipeline([("impute", cat_imputer), ("encode", enc)])
    return ColumnTransformer([("num", num_pipe, list(num_cols)), ("cat", cat_pipe, list(cat_cols))],
                             remainder="drop", verbose_feature_names_out=False)


def build_pipeline(model, *, features="engineered", num_impute="median", cat_impute="constant",
                   add_indicator=False, scaler="standard", outliers=None, pca=None,
                   num_cols=None, cat_cols=None, encoder="onehot") -> Pipeline:
    """Full pipeline: FeatureEngineer -> OutlierCapper -> ColumnTransformer -> [PCA] -> model.

    features: "original" (raw columns only) or "engineered" (adds car_age, model_base, ...)
    outliers: None (keep), "iqr" or "zscore" (cap numeric inputs)
    pca:      None or a number of components / variance ratio (e.g. 0.95)
    """
    if num_cols is None or cat_cols is None:
        num_cols, cat_cols = ((C.ORIGINAL_NUM, C.ORIGINAL_CAT) if features == "original"
                              else (C.ENGINEERED_NUM, C.ENGINEERED_CAT))
    steps = [
        ("features", FeatureEngineer()),
        ("outliers", OutlierCapper(columns=[c for c in num_cols if c not in ("lat", "long")], method=outliers)),
        ("prep", build_column_transformer(num_cols, cat_cols, num_impute, cat_impute, scaler,
                                          add_indicator, encoder=encoder)),
    ]
    if pca is not None:
        steps.append(("pca", PCA(n_components=pca, random_state=C.SEED)))
    steps.append(("model", model))
    return Pipeline(steps)
