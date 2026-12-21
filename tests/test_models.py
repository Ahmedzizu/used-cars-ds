"""The saved models load without retraining and give sensible predictions for realistic and messy input."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

pytestmark = pytest.mark.skipif(not (C.MODELS_DIR / "model_summary.json").exists(),
                                reason="models not trained yet (run notebooks 04-06)")


@pytest.fixture(scope="module")
def predictor():
    from src.inference import CarPricePredictor
    return CarPricePredictor()


def test_all_models_loaded(predictor):
    assert len(predictor.regressors) == 3 and len(predictor.classifiers) == 3
    assert predictor.best_regressor in predictor.regressors


def test_sample_csv_predictions(predictor):
    df = pd.read_csv(C.SAMPLES_DIR / "sample_cars.csv")
    res = predictor.predict(df)
    assert (res.status == "ok").all()
    assert res.predicted_price.between(100, 500_000).all()
    probs = res[[f"prob_{b}" for b in C.PRICE_BANDS]].sum(axis=1)
    assert np.allclose(probs, 1, atol=1e-3)
    assert set(res.predicted_band) <= set(C.PRICE_BANDS)
    assert res.cluster.notna().all()


@pytest.mark.parametrize("reg", ["linear_regression", "decision_tree_regressor", "adaboost_regressor"])
@pytest.mark.parametrize("clf", ["logistic_regression", "decision_tree_classifier", "adaboost_classifier"])
def test_every_model_combination(predictor, reg, clf):
    res = predictor.predict(pd.DataFrame([{"year": 2018, "manufacturer": "toyota", "odometer": 40000}]), reg, clf)
    assert res.status.iloc[0] == "ok"


def test_messy_csv_never_crashes(predictor):
    df = pd.read_csv(C.SAMPLES_DIR / "sample_messy.csv")
    res = predictor.predict(df)
    assert len(res) == len(df)
    bad = res[res.status == "error"]
    assert len(bad) >= 4 and (bad.errors.str.len() > 0).all()
    assert res[res.status == "ok"].predicted_price.notna().all()


def test_newer_car_predicted_more_expensive(predictor):
    base = {"manufacturer": "honda", "model": "civic", "odometer": 60000, "type": "sedan"}
    res = predictor.predict(pd.DataFrame([{**base, "year": 2022}, {**base, "year": 2008}]))
    assert res.predicted_price.iloc[0] > res.predicted_price.iloc[1]


def test_unknown_model_name_is_rejected(predictor):
    with pytest.raises(ValueError, match="Unknown regression model"):
        predictor.predict(pd.DataFrame([{"year": 2018, "manufacturer": "ford"}]), regressor="random_forest")
