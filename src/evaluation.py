"""Metrics and a controlled cross-validation helper used by all experiments."""
from __future__ import annotations

import pickle
import time
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold

from . import config as C


# ------------------------------------------------------------------ metrics
def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse, "RMSE": float(np.sqrt(mse)),
            "R2": r2_score(y_true, y_pred)}


def specificity_macro(y_true, y_pred, labels) -> float:
    """Specificity = TN / (TN + FP) for each class (one-vs-rest), then averaged (macro)."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    spec = []
    for i in range(len(labels)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        spec.append(tn / (tn + fp) if (tn + fp) else 0.0)
    return float(np.mean(spec))


def classification_metrics(y_true, y_pred, proba=None, labels=None) -> dict:
    """Multiclass metrics use MACRO averaging: every class counts equally."""
    labels = labels or C.PRICE_BANDS
    out = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Specificity": specificity_macro(y_true, y_pred, labels),
    }
    if proba is not None:
        # `proba` columns follow `labels`; roc_auc_score needs the labels in sorted order
        order = sorted(labels)
        proba_sorted = np.asarray(proba)[:, [labels.index(c) for c in order]]
        out["ROC_AUC"] = roc_auc_score(y_true, proba_sorted, multi_class="ovr", average="macro", labels=order)
    return out


def model_size_kb(obj) -> float:
    return len(pickle.dumps(obj)) / 1024


# ------------------------------------------------------------------ controlled CV comparison
def cv_compare(variants: dict[str, Callable], X: pd.DataFrame, y: pd.Series, task: str,
               train_filters: dict[str, Callable] | None = None, folds: int = C.CV_FOLDS,
               n_jobs: int = -1) -> pd.DataFrame:
    """Compare pipeline variants on the SAME 5 folds (only one factor changes per variant).

    variants:      {"name": function returning a fresh, unfitted pipeline}
    train_filters: optional {"name": function(X_fold_train, y_fold_train) -> boolean mask}
                   used for experiments that remove rows (e.g. outliers) from TRAINING folds only;
                   validation folds are never touched, so the score is honest.
    """
    if task == "regression":
        splitter = KFold(folds, shuffle=True, random_state=C.SEED)
        split_iter = list(splitter.split(X))
    else:
        splitter = StratifiedKFold(folds, shuffle=True, random_state=C.SEED)
        split_iter = list(splitter.split(X, y))

    def run_one(name, make, fold, tr, va):
        Xtr, ytr, Xva, yva = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
        n_train = len(Xtr)
        if train_filters and name in train_filters:
            keep = np.asarray(train_filters[name](Xtr, ytr))
            Xtr, ytr = Xtr[keep], ytr[keep]
        model = make()
        t0 = time.perf_counter(); model.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
        t0 = time.perf_counter(); pred = model.predict(Xva); pred_s = time.perf_counter() - t0
        if task == "regression":
            m = regression_metrics(yva, pred)
        else:
            proba = model.predict_proba(Xva) if hasattr(model, "predict_proba") else None
            if proba is not None:
                order = list(model.classes_)
                proba = proba[:, [order.index(c) for c in C.PRICE_BANDS]]
            m = classification_metrics(yva, pred, proba)
        return {"variant": name, "fold": fold, **m, "train_rows": len(Xtr),
                "rows_removed": n_train - len(Xtr), "fit_s": fit_s, "predict_s": pred_s}

    # every (variant, fold) pair is independent -> run them in parallel on all CPU cores
    jobs = [(name, make, fold, tr, va) for name, make in variants.items()
            for fold, (tr, va) in enumerate(split_iter)]
    rows = Parallel(n_jobs=n_jobs)(delayed(run_one)(*job) for job in jobs)
    return pd.DataFrame(rows)


def summarize(cv: pd.DataFrame, sort_by: str, ascending: bool) -> pd.DataFrame:
    """Mean and std over folds, one row per variant."""
    metric_cols = [c for c in cv.columns if c not in ("variant", "fold")]
    agg = cv.groupby("variant", sort=False)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    keep = [c for c in agg.columns if not (c.endswith("_std") and c.split("_")[0] in
                                           ("train", "rows", "fit", "predict"))]
    return agg[keep].sort_values(f"{sort_by}_mean", ascending=ascending).round(4)
