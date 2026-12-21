"""Input validation must turn every kind of bad input into a readable message - never a crash."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.inference import validate_records  # noqa: E402


def test_valid_minimal_record():
    v = validate_records(pd.DataFrame([{"year": 2015, "manufacturer": "Ford"}]))
    assert v.valid.all()
    assert v.data.loc[0, "manufacturer"] == "ford"            # normalised to lower case
    assert list(v.data.columns) == C.INPUT_COLUMNS            # missing optional columns added
    assert any("not provided" in m for m in v.messages)


def test_reordered_and_extra_columns():
    df = pd.DataFrame([{"price": 1, "odometer": 1000, "Manufacturer": "toyota", " YEAR ": 2020, "foo": "bar"}])
    v = validate_records(df)
    assert v.valid.all()
    assert any("price is never used" in m for m in v.messages)


def test_missing_required_column_raises_clear_error():
    with pytest.raises(ValueError, match="Missing required column"):
        validate_records(pd.DataFrame([{"odometer": 5}]))


@pytest.mark.parametrize("record, expected", [
    ({"year": "abc", "manufacturer": "ford"}, "not a number"),
    ({"year": 2040, "manufacturer": "ford"}, "outside the supported range"),
    ({"year": 2015, "manufacturer": ""}, "manufacturer is required"),
    ({"year": 2015, "manufacturer": "ford", "odometer": -3}, "outside the supported range"),
    ({"year": 2015, "manufacturer": "ford", "odometer": 9_999_999}, "outside the supported range"),
])
def test_invalid_values_are_rejected_with_message(record, expected):
    v = validate_records(pd.DataFrame([record]))
    assert not v.valid.iloc[0]
    assert expected in v.row_errors.iloc[0]


def test_out_of_range_lat_becomes_missing_with_warning():
    v = validate_records(pd.DataFrame([{"year": 2015, "manufacturer": "ford", "lat": 500}]))
    assert v.valid.iloc[0]
    assert np.isnan(v.data.loc[0, "lat"])
    assert "lat" in v.row_warnings.iloc[0]


def test_comma_numbers_and_whitespace_categories():
    v = validate_records(pd.DataFrame([{"year": " 2015 ", "manufacturer": " Jeep ", "odometer": "98,500", "type": "SUV "}]))
    assert v.valid.iloc[0]
    assert v.data.loc[0, "odometer"] == 98500
    assert v.data.loc[0, "type"] == "suv"


def test_empty_input():
    with pytest.raises(ValueError):
        validate_records(pd.DataFrame())
