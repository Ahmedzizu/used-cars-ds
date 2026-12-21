"""REST API (bonus) — the same saved models as the app, over HTTP.

Run from the project root:   uvicorn api.main:app --port 8000
Interactive documentation:   http://localhost:8000/docs
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.inference import CarPricePredictor  # noqa: E402

app = FastAPI(
    title="Used Car Price Intelligence API",
    description="Predict the price, price band and market segment of used cars (Craigslist data). "
                "Inputs are validated; invalid rows return readable error messages instead of crashing.",
    version="1.0.0",
)
_predictor: CarPricePredictor | None = None


def predictor() -> CarPricePredictor:
    global _predictor
    if _predictor is None:
        try:
            _predictor = CarPricePredictor()
        except FileNotFoundError as e:
            raise HTTPException(503, f"Models are not trained yet: {e}")
    return _predictor


class Car(BaseModel):
    """One listing. Only `year` and `manufacturer` are required; everything else may be omitted."""
    year: Optional[float] = Field(None, examples=[2018])
    manufacturer: Optional[str] = Field(None, examples=["ford"])
    model: Optional[str] = Field(None, examples=["f-150 xlt"])
    odometer: Optional[float] = Field(None, examples=[60000])
    condition: Optional[str] = Field(None, examples=["excellent"])
    cylinders: Optional[str] = Field(None, examples=["6 cylinders"])
    fuel: Optional[str] = Field(None, examples=["gas"])
    title_status: Optional[str] = Field(None, examples=["clean"])
    transmission: Optional[str] = Field(None, examples=["automatic"])
    drive: Optional[str] = Field(None, examples=["4wd"])
    type: Optional[str] = Field(None, examples=["pickup"])
    paint_color: Optional[str] = Field(None, examples=["white"])
    state: Optional[str] = Field(None, examples=["tx"])
    seller_type: Optional[str] = Field(None, examples=["dealer"])
    lat: Optional[float] = None
    long: Optional[float] = None
    image_count: Optional[float] = Field(None, examples=[12])


def _to_records(res: pd.DataFrame) -> list[dict]:
    cols = ["status", "predicted_price", "predicted_band", "prob_cheap", "prob_mid", "prob_expensive",
            "cluster", "cluster_name", "errors", "warnings"]
    out = res[cols].astype(object).where(res[cols].notna(), None)
    return [{k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()} for r in out.to_dict("records")]


@app.get("/health", tags=["service"])
def health():
    p = predictor()
    return {"status": "ok", "best_regressor": p.best_regressor, "best_classifier": p.best_classifier}


@app.get("/models", tags=["service"])
def models():
    p = predictor()
    return {"regressors": list(p.regressors), "classifiers": list(p.classifiers),
            "best_regressor": p.best_regressor, "best_classifier": p.best_classifier,
            "price_bands": dict(zip(["cheap_max", "mid_max"], p.summary["band_thresholds"])),
            "segments": p.cluster_meta.get("cluster_names", {})}


@app.post("/predict", tags=["prediction"])
def predict(cars: list[Car],
            regressor: Optional[str] = Query(None, description="e.g. linear_regression, decision_tree_regressor, adaboost_regressor"),
            classifier: Optional[str] = Query(None, description="e.g. logistic_regression, decision_tree_classifier, adaboost_classifier")):
    """Predict for a JSON list of cars (max 10,000). Each result has `status` = ok / error."""
    if not cars:
        raise HTTPException(422, "Send at least one car.")
    if len(cars) > 10_000:
        raise HTTPException(413, "At most 10,000 cars per request.")
    t0 = time.perf_counter()
    try:
        res = predictor().predict(pd.DataFrame([c.model_dump() for c in cars]), regressor, classifier)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"models": res.attrs["models"], "messages": res.attrs["messages"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "results": _to_records(res)}


@app.post("/predict/csv", tags=["prediction"])
async def predict_csv(file: UploadFile = File(..., description="CSV with one car per row"),
                      regressor: Optional[str] = None, classifier: Optional[str] = None):
    """Upload a CSV, get the same CSV back with prediction columns added."""
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(422, f"Could not parse the file as CSV: {e}")
    if df.empty:
        raise HTTPException(422, "The CSV has no rows.")
    try:
        res = predictor().predict(df, regressor, classifier)
    except ValueError as e:
        raise HTTPException(422, str(e))
    buf = io.StringIO()
    res.to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=predictions.csv"})
