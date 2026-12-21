"""Explainable AI (bonus): SHAP explanations for individual predictions and global feature effects.

SHAP splits one prediction into contributions: prediction = base value + sum(contribution of each feature).
One-hot columns (e.g. manufacturer_ford, manufacturer_bmw, ...) are summed back to their original feature
("manufacturer") so the explanation is readable for non-programmers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from . import config as C

_CATS = sorted(set(C.ENGINEERED_CAT + C.ORIGINAL_CAT), key=len, reverse=True)


def source_feature(encoded_name: str) -> str:
    """'manufacturer_ford' -> 'manufacturer', 'car_age' -> 'car_age'."""
    for c in _CATS:
        if encoded_name == c or encoded_name.startswith(c + "_"):
            return c
    return encoded_name


def _parts(pipe):
    """Split a fitted Pipeline into (preprocessing part, final estimator, feature names)."""
    prep = pipe[:-1]
    names = prep[-1].get_feature_names_out()
    return prep, pipe[-1], list(names)


def make_explainer(pipe, background: pd.DataFrame, n_background: int = 100):
    """Pick the right SHAP explainer for the model type.

    - Linear Regression (on log price) -> LinearExplainer   (exact, fast; contributions in log-price units)
    - Decision Trees                   -> TreeExplainer     (exact, fast; contributions in model units)
    - Anything else (AdaBoost, ...)    -> PermutationExplainer (model-agnostic, slower)
    """
    prep, model, names = _parts(pipe)
    bg = prep.transform(background.sample(min(n_background, len(background)), random_state=C.SEED))
    inner = getattr(model, "regressor_", model)
    kind = type(inner).__name__
    if kind in ("LinearRegression", "LogisticRegression"):
        explainer = shap.LinearExplainer(inner, bg)
        unit = "log(price)" if hasattr(model, "regressor_") else "log-odds"
    elif kind.startswith("DecisionTree"):
        explainer = shap.TreeExplainer(inner, bg)
        unit = "USD" if "Regressor" in kind else "probability"
    else:
        f = model.predict if not hasattr(model, "predict_proba") else model.predict_proba
        explainer = shap.PermutationExplainer(f, bg, max_evals=2 * len(names) + 1)
        unit = "USD" if not hasattr(model, "predict_proba") else "probability"
    return {"explainer": explainer, "prep": prep, "names": names, "unit": unit, "kind": kind}


def explain(ex: dict, X: pd.DataFrame, class_index: int | None = None) -> pd.DataFrame:
    """SHAP values per ORIGINAL feature for each row of X (rows x features)."""
    Z = ex["prep"].transform(X)
    sv = ex["explainer"](Z)
    vals = np.asarray(sv.values)
    if vals.ndim == 3:                       # classifiers: (rows, features, classes)
        vals = vals[:, :, class_index or 0]
    df = pd.DataFrame(vals, columns=ex["names"])
    return df.T.groupby(source_feature).sum().T


def explain_one(ex: dict, row: pd.DataFrame, top: int = 10, class_index: int | None = None) -> pd.DataFrame:
    """Top contributions for ONE record, with the input value next to each feature."""
    from .preprocessing import FeatureEngineer
    contrib = explain(ex, row, class_index).iloc[0]
    values = FeatureEngineer().transform(row).iloc[0]
    out = pd.DataFrame({"feature": contrib.index, "contribution": contrib.values})
    out["value"] = [values.get(f, "") for f in out.feature]
    out["abs"] = out.contribution.abs()
    return out.sort_values("abs", ascending=False).head(top).drop(columns="abs").reset_index(drop=True)
