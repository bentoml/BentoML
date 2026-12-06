from __future__ import annotations

import pytest

# OTLPMonitor needs the exporters from the monitor-otlp extra.
pytest.importorskip("opentelemetry.exporter.otlp.proto.http._log_exporter")
pytest.importorskip("opentelemetry.exporter.otlp.proto.grpc._log_exporter")

from opentelemetry.sdk._logs import export as log_export  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402

from bentoml._internal.monitoring import otlp  # noqa: E402

# opentelemetry-sdk 1.39 renamed InMemoryLogExporter and 1.46 removed the old name.
InMemoryLogExporter = getattr(log_export, "InMemoryLogRecordExporter", None) or (
    log_export.InMemoryLogExporter
)


def test_rows_are_exported_as_maps_with_the_request_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemoryLogExporter()
    monkeypatch.setattr(otlp, "OTLPHttpLogExporter", lambda **_: exporter)
    monitor = otlp.OTLPMonitor("test_otlp_monitor_rows", endpoint="http://localhost")

    tracer = TracerProvider().get_tracer(__name__)
    with tracer.start_as_current_span("request") as span:
        monitor.start_record()
        monitor.log(1.5, name="x", role="feature", data_type="numerical")
        monitor.log("setosa", name="pred", role="prediction", data_type="categorical")
        monitor.stop_record()
    assert monitor.logger_provider is not None
    monitor.logger_provider.force_flush()

    [data] = exporter.get_finished_logs()
    record = data.log_record
    assert record.body["x"] == 1.5
    assert record.body["pred"] == "setosa"
    assert record.body["bento_meta"]["monitor_name"] == "test_otlp_monitor_rows"
    assert record.severity_text == "INFO"
    assert record.trace_id == span.get_span_context().trace_id
