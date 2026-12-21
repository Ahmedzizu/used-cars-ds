"""Training workflow shared by the regression and classification notebooks.

For every model:
  1. 5-fold CV score with DEFAULT hyper-parameters        (baseline for experiment E06)
  2. GridSearchCV / RandomizedSearchCV on the same 5 folds (tuning)
  3. refit the best configuration on the whole training set
The best model is chosen by the CROSS-VALIDATION score - never by the test score.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold, cross_validate

from . import config as C
from .preprocessing import build_pipeline

# Final preprocessing choices, decided by experiments E01-E05 (see notebooks/experiments)
FINAL_PREPROCESSING = dict(features="engineered", num_impute="median", cat_impute="constant",
                           add_indicator=False, scaler="standard", outliers="iqr", pca=None)


def folds(task):
    return (KFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED) if task == "regression"
            else StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED))


def tune_all(factories: dict, grids: dict, X, y, task: str, scoring: str, random_search: set = frozenset(),
             n_iter: int = 10) -> tuple[pd.DataFrame, dict]:
    """Returns (comparison table, {name: fitted search object})."""
    cv = folds(task)
    rows, searches = [], {}
    for name, factory in factories.items():
        base = build_pipeline(factory(), **FINAL_PREPROCESSING)
        t0 = time.perf_counter()
        default = cross_validate(base, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        default_time = time.perf_counter() - t0

        if name in random_search:
            search = RandomizedSearchCV(base, grids[name], n_iter=n_iter, cv=cv, scoring=scoring, n_jobs=-1,
                                        random_state=C.SEED, refit=True, return_train_score=True)
        else:
            search = GridSearchCV(base, grids[name], cv=cv, scoring=scoring, n_jobs=-1, refit=True,
                                  return_train_score=True)
        t0 = time.perf_counter()
        search.fit(X, y)
        tune_time = time.perf_counter() - t0
        searches[name] = search
        best = search.cv_results_
        i = search.best_index_
        rows.append({
            "model": name,
            "default_cv_score": float(np.mean(default["test_score"])),
            "tuned_cv_score": float(search.best_score_),
            "tuned_cv_std": float(best["std_test_score"][i]),
            "tuned_train_score": float(best["mean_train_score"][i]),
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "configs_tried": len(best["params"]),
            "default_cv_time_s": round(default_time, 1),
            "tuning_time_s": round(tune_time, 1),
            "refit_time_s": round(float(search.refit_time_), 2),
        })
    return pd.DataFrame(rows).set_index("model"), searches
