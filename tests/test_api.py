"""REST API: documented endpoints, successful requests and error handling."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

pytestmark = pytest.mark.skipif(not (C.MODELS_DIR / "model_summary.json").exists(), reason="models not trained yet")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_json(client):
    r = client.post("/predict", json=[{"year": 2018, "manufacturer": "ford", "model": "f-150", "odometer": 60000},
                                      {"year": "abc", "manufacturer": "ford"}])
    # pydantic rejects a non-numeric year before our validator -> 422 with details
    assert r.status_code == 422


def test_predict_json_row_level_errors(client):
    r = client.post("/predict", json=[{"year": 2018, "manufacturer": "ford", "odometer": 60000},
                                      {"year": 2050, "manufacturer": "ford"}])
    assert r.status_code == 200
    res = r.json()["results"]
    assert res[0]["status"] == "ok" and res[0]["predicted_price"] > 0
    assert res[1]["status"] == "error" and "outside" in res[1]["errors"]


def test_predict_csv(client):
    with open(C.SAMPLES_DIR / "sample_messy.csv", "rb") as f:
        r = client.post("/predict/csv", files={"file": ("messy.csv", f, "text/csv")})
    assert r.status_code == 200 and "predicted_price" in r.text.splitlines()[0]


def test_bad_model_name(client):
    r = client.post("/predict?regressor=nope", json=[{"year": 2018, "manufacturer": "ford"}])
    assert r.status_code == 422


def test_garbage_file(client):
    r = client.post("/predict/csv", files={"file": ("x.csv", b"", "text/csv")})
    assert r.status_code == 422
