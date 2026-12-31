from __future__ import annotations

import logging
import time
import traceback
import typing as t

from opentelemetry._logs import SeverityNumber

from ...exceptions import BentoMLConfigException
from ...exceptions import MissingDependencyException
from ..context import server_context

if t.TYPE_CHECKING:
    from opentelemetry.sdk.resources import Resource

logger = logging.getLogger(__name__)

# The loggers whose records must not be exported by the handler, because they may be emitted by
# the exporter itself, which would produce more records to export endlessly.
EXPORTER_LOGGERS = ("opentelemetry", "urllib3", "requests", "grpc")
FLUSH_TIMEOUT = 5.0

_handler: OTLPLogHandler | None = None


def _severity(levelno: int) -> SeverityNumber:
    if levelno >= logging.CRITICAL:
        return SeverityNumber.FATAL
    if levelno >= logging.ERROR:
        return SeverityNumber.ERROR
    if levelno >= logging.WARNING:
        return SeverityNumber.WARN
    if levelno >= logging.INFO:
        return SeverityNumber.INFO
    return SeverityNumber.DEBUG


def _create_resource() -> Resource:
    from opentelemetry.sdk.resources import SERVICE_INSTANCE_ID
    from opentelemetry.sdk.resources import SERVICE_NAME
    from opentelemetry.sdk.resources import SERVICE_NAMESPACE
    from opentelemetry.sdk.resources import SERVICE_VERSION
    from opentelemetry.sdk.resources import OTELResourceDetector
    from opentelemetry.sdk.resources import Resource

    # Same as the resource of traces, so that logs and traces can be correlated.
    attributes: dict[str, t.Any] = {}
    if server_context.service_name:
        attributes[SERVICE_NAME] = server_context.service_name
    if server_context.worker_index:
        attributes[SERVICE_INSTANCE_ID] = server_context.worker_index
    if server_context.bento_name:
        attributes[SERVICE_NAMESPACE] = server_context.bento_name
    if server_context.bento_version:
        attributes[SERVICE_VERSION] = server_context.bento_version
    # The environment variables set by users take precedence
    return Resource.create(attributes).merge(OTELResourceDetector().detect())


class OTLPLogHandler(logging.Handler):
    """Export log records with OpenTelemetry.

    ``LoggingHandler`` of the OpenTelemetry SDK is not used because it is removed in 1.46, and
    it exports all extra attributes of the records, including the internal ones of BentoML.
    """

    def __init__(self, exporter: t.Any) -> None:
        super().__init__()
        try:
            from opentelemetry.sdk.logs import LoggerProvider
            from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
        except ImportError:  # opentelemetry-sdk < 1.46
            from opentelemetry.sdk._logs import LoggerProvider
            from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

        self.resource = _create_resource()
        self.provider = LoggerProvider(resource=self.resource)
        self.provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
        self._loggers: dict[str, t.Any] = {}

    def filter(self, record: logging.LogRecord) -> t.Any:
        if record.name.split(".", 1)[0] in EXPORTER_LOGGERS:
            return False
        return super().filter(record)

    def _create_log_record(self, record: logging.LogRecord) -> t.Any:
        from opentelemetry.context import get_current
        from opentelemetry.trace import get_current_span

        attributes: dict[str, t.Any] = {
            "code.filepath": record.pathname,
            "code.function": record.funcName,
            "code.lineno": record.lineno,
        }
        if record.exc_info and record.exc_info[0] is not None:
            exc_type, exc_value, _ = record.exc_info
            attributes["exception.type"] = exc_type.__name__
            attributes["exception.message"] = str(exc_value)
            attributes["exception.stacktrace"] = "".join(
                traceback.format_exception(*record.exc_info)
            )
        fields: dict[str, t.Any] = {
            "timestamp": int(record.created * 1e9),
            "observed_timestamp": time.time_ns(),
            "severity_number": _severity(record.levelno),
            "severity_text": "WARN"
            if record.levelno == logging.WARNING
            else record.levelname,
            "body": record.getMessage(),
            "attributes": attributes,
        }
        try:
            from opentelemetry.sdk._logs import (
                LogRecord as SDKLogRecord,  # type: ignore
            )
        except ImportError:
            from opentelemetry._logs import LogRecord

            return LogRecord(context=get_current(), **fields)  # type: ignore
        # Older SDKs only accept their own LogRecord
        span_context = get_current_span().get_span_context()
        return SDKLogRecord(
            trace_id=span_context.trace_id,
            span_id=span_context.span_id,
            trace_flags=span_context.trace_flags,
            resource=self.resource,
            **fields,
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if record.name not in self._loggers:
                self._loggers[record.name] = self.provider.get_logger(record.name)
            self._loggers[record.name].emit(self._create_log_record(record))
        except Exception:  # pylint: disable=broad-except
            self.handleError(record)

    def flush(self) -> None:
        # Do nothing here: logging.shutdown() flushes all handlers at exit, when the provider
        # has already been shut down. Use `flush_server_logs()` to export the pending records.
        pass


def _create_exporter(config: dict[str, t.Any]) -> t.Any:
    protocol = config.get("protocol") or "http"
    compression = config.get("compression")
    kwargs: dict[str, t.Any] = {
        "endpoint": config.get("endpoint"),
        "headers": config.get("headers"),
        "timeout": config.get("timeout"),
    }
    try:
        if protocol == "http":
            from opentelemetry.exporter.otlp.proto.http import Compression
            from opentelemetry.exporter.otlp.proto.http._log_exporter import (
                OTLPLogExporter as HTTPExporter,
            )

            if compression:
                kwargs["compression"] = Compression(compression)
            return HTTPExporter(
                certificate_file=config.get("certificate_file"), **kwargs
            )
        elif protocol == "grpc":
            import grpc
            from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
                OTLPLogExporter as GRPCExporter,
            )

            if compression:
                kwargs["compression"] = {
                    "none": grpc.Compression.NoCompression,
                    "gzip": grpc.Compression.Gzip,
                    "deflate": grpc.Compression.Deflate,
                }[compression]
            if certificate_file := config.get("certificate_file"):
                with open(certificate_file, "rb") as f:
                    kwargs["credentials"] = grpc.ssl_channel_credentials(f.read())
            return GRPCExporter(insecure=config.get("insecure"), **kwargs)
    except ImportError as e:
        raise MissingDependencyException(
            "'opentelemetry-exporter-otlp' is required to export logs. Make sure to install it with `pip install 'bentoml[tracing-otlp]'`"
        ) from e
    raise BentoMLConfigException(f"Invalid 'logging.otlp.protocol' value: {protocol}")


def configure_otlp_logging(config: dict[str, t.Any] | None) -> None:
    """Export the server logs of the current process to an OTLP endpoint if it is enabled.

    It should be called after the server context and the server logging are configured.
    """
    global _handler

    if not config or not config.get("enabled") or _handler is not None:
        return
    _handler = OTLPLogHandler(_create_exporter(config))
    # The "bentoml" logger doesn't propagate to the root logger
    logging.getLogger().addHandler(_handler)
    logging.getLogger("bentoml").addHandler(_handler)


async def flush_server_logs() -> None:
    """Export the pending logs. The process may be killed by signal before `atexit` runs."""
    if _handler is None:
        return

    import anyio.to_thread

    # Don't block the shutdown for too long if the endpoint is unreachable. Older SDKs don't
    # respect the timeout argument of `force_flush()`.
    with anyio.move_on_after(FLUSH_TIMEOUT):
        await anyio.to_thread.run_sync(
            _handler.provider.force_flush, abandon_on_cancel=True
        )
