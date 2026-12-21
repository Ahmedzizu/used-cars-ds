"""Clustering: vehicle segments from car specifications only (price and price_band are NEVER inputs)."""
from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from . import config as C
from .preprocessing import FeatureEngineer, build_column_transformer


def cluster_preprocessor(scaler: str = "standard") -> Pipeline:
    """FeatureEngineer -> impute + scale numbers, impute + one-hot categories (fit on training rows)."""
    return Pipeline([
        ("features", FeatureEngineer()),
        ("prep", build_column_transformer(C.CLUSTER_NUM, C.CLUSTER_CAT, num_impute="median",
                                          cat_impute="most_frequent", scaler=scaler, min_frequency=100)),
    ])


def kmeans_pipeline(k: int, init: str = "k-means++", n_init: int = 10, seed: int = C.SEED) -> Pipeline:
    return Pipeline([("prep", cluster_preprocessor()),
                     ("kmeans", KMeans(n_clusters=k, init=init, n_init=n_init, random_state=seed))])


def _distinctive(values: pd.Series, overall: pd.Series) -> str:
    """Category most OVER-represented in the cluster compared with all cars (share / overall share)."""
    share = values.value_counts(normalize=True)
    lift = (share / overall.reindex(share.index)).dropna()
    lift = lift[share.reindex(lift.index) >= 0.15]          # ignore tiny categories
    return str(lift.idxmax()) if len(lift) else str(share.idxmax())


def cluster_profiles(df_features: pd.DataFrame, labels, price: pd.Series | None = None) -> pd.DataFrame:
    """Describe each cluster. Price is attached AFTER clustering only to interpret the segments."""
    d = df_features.assign(cluster=labels)
    overall = {c: d[c].value_counts(normalize=True) for c in ["body_group", "fuel", "drive"]}
    prof = d.groupby("cluster").agg(
        cars=("car_age", "size"),
        median_age=("car_age", "median"),
        median_odometer=("odometer", "median"),
        median_cylinders=("cylinders_num", "median"),
    )
    for col in ["body_group", "drive", "fuel"]:
        prof[f"main_{col}"] = d.groupby("cluster")[col].agg(lambda s: s.mode().iat[0] if s.notna().any() else "missing")
        prof[f"distinctive_{col}"] = d.groupby("cluster")[col].agg(lambda s, o=overall[col]: _distinctive(s, o))
    def body_mix(s):
        sh = s.value_counts(normalize=True)
        return sh.index[0] if sh.iloc[0] >= 0.5 or len(sh) == 1 else f"{sh.index[0]}/{sh.index[1]}"
    prof["body_mix"] = d.groupby("cluster")["body_group"].agg(body_mix)
    prof["share_%"] = (prof["cars"] / prof["cars"].sum() * 100).round(1)
    if price is not None:
        prof["median_price (not used in clustering)"] = d.assign(price=price.values).groupby("cluster")["price"].median()
    return prof


def name_segment(r: pd.Series) -> str:
    """Readable segment name from a profile row, e.g. 'recent V6 4wd suv/truck'.

    body_mix lists the main body group, or the top two when no group has a majority."""
    age = ("recent" if r.median_age <= 9 else "mid-age" if r.median_age <= 14
           else "older" if r.median_age <= 20 else "classic")
    miles = " high-mileage" if r.median_odometer >= 150_000 else ""
    cyl = r.median_cylinders
    engine = "4-cyl" if cyl <= 4 else ("V6" if cyl <= 6 else "V8")
    return f"{age}{miles} {engine} {r.distinctive_drive} {r.body_mix}"
