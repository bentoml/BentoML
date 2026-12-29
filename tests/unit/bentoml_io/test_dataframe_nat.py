import json
from typing import Annotated

import pandas as pd
import pytest
from pydantic import TypeAdapter

from bentoml.validators import DataframeSchema


@pytest.mark.parametrize("orient", ["records", "columns"])
def test_serialize_dataframe_nat_as_null(orient):
    frame = pd.DataFrame(
        {"date": pd.to_datetime(["2026-12-01", None], utc=True), "id": ["0007", "0008"]}
    )
    adapter = TypeAdapter(Annotated[pd.DataFrame, DataframeSchema(orient=orient)])
    result = adapter.dump_python(frame, mode="json")
    date = "2026-12-01T00:00:00Z"
    if orient == "records":
        assert result == [{"date": date, "id": "0007"}, {"date": None, "id": "0008"}]
    else:
        assert result == {"date": [date, None], "id": ["0007", "0008"]}
    assert frame["date"].iloc[1] is pd.NaT


@pytest.mark.parametrize("orient", ["records", "columns"])
def test_serialize_nested_dataframe_nat_as_null(orient):
    populated = pd.Timestamp("2026-12-01", tz="UTC")
    dates = [populated, pd.NaT]
    frame = pd.DataFrame({"payload": [{"dates": dates}]})
    adapter = TypeAdapter(Annotated[pd.DataFrame, DataframeSchema(orient=orient)])

    result = json.loads(adapter.dump_json(frame))

    payload = {"dates": ["2026-12-01T00:00:00Z", None]}
    if orient == "records":
        assert result == [{"payload": payload}]
    else:
        assert result == {"payload": [payload]}
    assert dates[1] is pd.NaT
