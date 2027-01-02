from __future__ import annotations

import logging

import pytest

import bentoml
from bentoml._internal.configuration.containers import BentoMLContainer
from bentoml._internal.configuration.v2 import _warn_misplaced_monitoring_options

LOGGER = "bentoml._internal.configuration.v2"


@pytest.fixture(autouse=True)
def restore_config():
    _warn_misplaced_monitoring_options.cache_clear()
    before = BentoMLContainer.config.get()
    yield
    BentoMLContainer.config.set(before)


def _make_service(monitoring):
    @bentoml.service(name="monitored", monitoring=monitoring)
    class Monitored:
        pass

    return Monitored


def test_warn_misplaced_option_once(caplog: pytest.LogCaptureFixture):
    svc = _make_service({"enabled": True, "log_config_file": "log.yaml"})
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        svc.inject_config()
        svc.inject_config()
    (message,) = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert "'log_config_file'" in message
    assert "service 'monitored'" in message
    assert "'options': {'log_config_file'" in message


def test_warn_for_config_file(
    caplog: pytest.LogCaptureFixture, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    config = tmp_path / "config.yaml"
    config.write_text("version: 2\nservices:\n  monitoring:\n    log_path: logs\n")
    monkeypatch.setenv("BENTOML_CONFIG", str(config))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _make_service({"enabled": True}).inject_config()
    assert "'log_path'" in caplog.text


def test_no_warning_for_valid_config(caplog: pytest.LogCaptureFixture):
    options = {"log_config_file": "log.yaml", "log_path": "logs"}
    svc = _make_service({"enabled": True, "type": "default", "options": options})
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        svc.inject_config()
    assert not [r for r in caplog.records if r.name == LOGGER]
    assert BentoMLContainer.config.monitoring.options.get() == options
