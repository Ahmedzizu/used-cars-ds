"""The six studied algorithms, their hyper-parameter grids, and save/load helpers."""
from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import config as C


def linear_regression():
    """Ordinary least squares on log(price).

    Prices are right-skewed (many cheap cars, few expensive ones) and depreciation is roughly
    multiplicative (a car loses a % per year), so a linear model fits log(price) much better.
    TransformedTargetRegressor converts predictions back to dollars automatically.
    """
    return TransformedTargetRegressor(regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1)


def decision_tree_regressor(**kw):
    return DecisionTreeRegressor(random_state=C.SEED, **kw)


def adaboost_regressor(max_depth=4, **kw):
    return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=max_depth, random_state=C.SEED),
                             random_state=C.SEED, **kw)


def logistic_regression(**kw):
    return LogisticRegression(max_iter=3000, **kw)


def decision_tree_classifier(**kw):
    return DecisionTreeClassifier(random_state=C.SEED, **kw)


def adaboost_classifier(max_depth=2, **kw):
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth, random_state=C.SEED),
                              random_state=C.SEED, **kw)


# Grids are prefixed with "model__" because the model is the last step of the Pipeline.
PARAM_GRIDS = {
    "linear_regression": {"model__regressor__fit_intercept": [True, False]},
    "decision_tree_regressor": {"model__max_depth": [6, 10, 14, 20, None],
                                "model__min_samples_leaf": [1, 5, 20],
                                "model__ccp_alpha": [0.0, 1e5, 1e6]},
    "adaboost_regressor": {"model__n_estimators": [50, 100],
                           "model__learning_rate": [0.05, 0.3, 1.0],
                           "model__loss": ["linear", "square"],
                           "model__estimator__max_depth": [4, 8]},
    "logistic_regression": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "decision_tree_classifier": {"model__max_depth": [6, 10, 14, 20, None],
                                 "model__min_samples_leaf": [1, 5, 20],
                                 "model__ccp_alpha": [0.0, 1e-4, 1e-3]},
    "adaboost_classifier": {"model__n_estimators": [50, 150, 300],
                            "model__learning_rate": [0.1, 0.5, 1.0],
                            "model__estimator__max_depth": [1, 3]},
}

REGRESSORS = {"linear_regression": linear_regression, "decision_tree_regressor": decision_tree_regressor,
              "adaboost_regressor": adaboost_regressor}
CLASSIFIERS = {"logistic_regression": logistic_regression, "decision_tree_classifier": decision_tree_classifier,
               "adaboost_classifier": adaboost_classifier}


# ------------------------------------------------------------------ persistence
def save_model(obj, name: str, meta: dict | None = None):
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.MODELS_DIR / f"{name}.joblib"
    joblib.dump(obj, path, compress=3)
    if meta is not None:
        (C.MODELS_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2, default=float))
    return path


def load_model(name: str):
    return joblib.load(C.MODELS_DIR / f"{name}.joblib")


def load_meta(name: str) -> dict:
    p = C.MODELS_DIR / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}
