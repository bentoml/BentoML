from __future__ import annotations

import logging
import typing as t

import pytest
from opentelemetry._logs import SeverityNumber
from opentelemetry.sdk.trace import TracerProvider

from bentoml._internal.configuration.containers import BentoMLContainer
from bentoml._internal.utils import otlp_logging
from bentoml.exceptions import BentoMLConfigException

try:
    from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter as Exporter
except ImportError:  # opentelemetry-sdk < 1.46
    from opentelemetry.sdk._logs.export import InMemoryLogExporter as Exporter


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> t.Iterator[t.Any]:
    """Configure OTLP logging with an in-memory exporter, and undo it at the end."""
    exporter = Exporter()
    monkeypatch.setattr(otlp_logging, "_create_exporter", lambda _: exporter)
    monkeypatch.setattr(otlp_logging, "_handler", None)
    loggers = [logging.getLogger(), logging.getLogger("bentoml")]
    states = [(logger, logger.handlers[:], logger.propagate) for logger in loggers]
    # it is what the server logging configuration does
    loggers[1].propagate = False
    yield exporter
    for logger, handlers, propagate in states:
        logger.handlers[:] = handlers
        logger.propagate = propagate
    if otlp_logging._handler is not None:
        otlp_logging._handler.provider.shutdown()


def get_records(exporter: t.Any) -> list[t.Any]:
    assert otlp_logging._handler is not None
    otlp_logging._handler.provider.force_flush()
    return [item.log_record for item in exporter.get_finished_logs()]


@pytest.mark.parametrize("config", [None, {}, {"enabled": False}])
def test_disabled(exporter: t.Any, config: dict[str, t.Any] | None):
    handlers = logging.getLogger().handlers[:]
    otlp_logging.configure_otlp_logging(config)
    assert otlp_logging._handler is None
    assert logging.getLogger().handlers == handlers


def test_export_records_with_trace(exporter: t.Any):
    otlp_logging.configure_otlp_logging({"enabled": True})
    # it must not export the records twice if it is called again
    otlp_logging.configure_otlp_logging({"enabled": True})

    with TracerProvider().get_tracer(__name__).start_as_current_span("request") as span:
        logging.getLogger("bentoml.access").error("status=%d", 500)
        logging.getLogger("my_app").warning("100%")
    logging.getLogger("my_app").error("outside of requests")

    records = get_records(exporter)
    assert [(r.body, r.severity_number, r.severity_text) for r in records] == [
        ("status=500", SeverityNumber.ERROR, "ERROR"),
        ("100%", SeverityNumber.WARN, "WARN"),
        ("outside of requests", SeverityNumber.ERROR, "ERROR"),
    ]
    context = span.get_span_context()
    assert [(r.trace_id, r.span_id) for r in records] == [
        (context.trace_id, context.span_id),
        (context.trace_id, context.span_id),
        (0, 0),
    ]


def test_export_exception(exporter: t.Any):
    otlp_logging.configure_otlp_logging({"enabled": True})
    try:
        raise ValueError("bad input")
    except ValueError:
        logging.getLogger("bentoml").exception("failed")

    (record,) = get_records(exporter)
    assert record.body == "failed"
    assert record.attributes["exception.type"] == "ValueError"
    assert record.attributes["exception.message"] == "bad input"
    assert "Traceback" in record.attributes["exception.stacktrace"]


def test_ignore_logs_of_exporter(exporter: t.Any):
    otlp_logging.configure_otlp_logging({"enabled": True})
    logging.getLogger("opentelemetry.exporter").error("failed to export")
    logging.getLogger("urllib3.connectionpool").error("retrying")
    logging.getLogger("grpc_app").error("not the grpc library")
    assert [r.body for r in get_records(exporter)] == ["not the grpc library"]


@pytest.mark.parametrize("protocol", ["http", "grpc"])
@pytest.mark.parametrize("compression", [None, "none", "gzip", "deflate"])
def test_create_exporter(protocol: str, compression: str | None):
    pytest.importorskip(f"opentelemetry.exporter.otlp.proto.{protocol}._log_exporter")
    exporter = otlp_logging._create_exporter(
        {
            "protocol": protocol,
            "endpoint": "http://localhost:4318/v1/logs",
            "headers": {"x-api-key": "secret"},
            "compression": compression,
            "timeout": 5,
        }
    )
    assert callable(exporter.export)
    exporter.shutdown()


def test_invalid_protocol():
    with pytest.raises(BentoMLConfigException, match="logging.otlp.protocol"):
        otlp_logging._create_exporter({"protocol": "udp"})


def test_service_config():
    import bentoml

    config = BentoMLContainer.config.get()
    try:

        @bentoml.service(logging={"otlp": {"enabled": True, "protocol": "grpc"}})
        class LoggingService:
            @bentoml.api
            def predict(self) -> str:
                return ""

        LoggingService.inject_config()
        logging_config = BentoMLContainer.config.api_server.logging.get()
        assert logging_config["otlp"]["enabled"] is True
        assert logging_config["otlp"]["protocol"] == "grpc"
        assert logging_config["otlp"]["endpoint"] is None
        # other configurations keep the defaults
        assert logging_config["access"]["enabled"] is True
    finally:
        BentoMLContainer.config.set(config)
