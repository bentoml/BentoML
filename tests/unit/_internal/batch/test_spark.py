from unittest.mock import MagicMock

import pytest

from bentoml import Tag
from bentoml._internal.service import Service
from bentoml._internal.utils.circus import Server


@pytest.mark.parametrize(
    "partition_end", ["exhausted", "startup_error", "inference_error", "closed"]
)
def test_partition_closes_server(monkeypatch, partition_end):
    pytest.importorskip("pyspark")
    from bentoml._internal.batch import spark

    service = MagicMock(spec=Service)
    service.apis = {"predict": MagicMock()}
    server = MagicMock(spec=Server, url="http://localhost:1234")
    server.__enter__.return_value = server
    client = MagicMock()
    client.__enter__.return_value = client

    monkeypatch.setattr(spark, "_load_bento_spark", lambda _: service)
    monkeypatch.setattr(spark, "serve", lambda *args, **kwargs: server)
    monkeypatch.setattr(spark, "HTTPClient", lambda *args: client)

    def wait_until_ready(*args):
        if partition_end == "startup_error":
            raise TimeoutError("startup failed")

    monkeypatch.setattr(spark.Client, "wait_until_server_ready", wait_until_ready)

    predict = spark._get_process(Tag("service", "v1"), "predict")
    batches = predict(["first batch", "second batch"])
    expected = service.apis["predict"].output.to_arrow.return_value

    if partition_end == "startup_error":
        with pytest.raises(TimeoutError, match="startup failed"):
            next(batches)
        client.__enter__.assert_not_called()
    elif partition_end == "inference_error":
        client.call.side_effect = RuntimeError("inference failed")
        with pytest.raises(RuntimeError, match="inference failed"):
            next(batches)
    elif partition_end == "closed":
        assert next(batches) == expected
        batches.close()
    else:
        assert list(batches) == [expected, expected]

    server.__exit__.assert_called_once()
    if partition_end != "startup_error":
        client.__exit__.assert_called_once()
