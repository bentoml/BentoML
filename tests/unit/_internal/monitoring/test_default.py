from __future__ import annotations

import json

import pytest

from bentoml._internal.monitoring.default import DEFAULT_CONFIG_YAML
from bentoml._internal.monitoring.default import DefaultMonitor


def close_handlers(monitors):  # Windows cannot delete open files
    for monitor in monitors:
        for logger in (monitor.data_logger, monitor.schema_logger):
            for handler in logger.handlers if logger else []:
                handler.close()


@pytest.mark.parametrize("names", [("model_a", "model_b"), ("model", "model.v2")])
def test_monitors_write_to_their_own_files(tmp_path, names):
    monitors = [DefaultMonitor(name, log_path=str(tmp_path)) for name in names]
    try:
        for i in (1, 2):
            for monitor in monitors:
                monitor.start_record()
                monitor.log(f"{monitor.name}#{i}", "x", "feature", "categorical")
                monitor.stop_record()

        for name in names:
            data = (tmp_path / name / "data" / "data.0.log").read_text()
            records = [json.loads(line)["x"] for line in data.splitlines()]
            assert records == [f"{name}#1", f"{name}#2"]
            schema = (tmp_path / name / "schema" / "schema.0.log").read_text()
            assert len(schema.splitlines()) == 1
    finally:
        close_handlers(monitors)


def test_monitors_share_a_config_with_fixed_file_names(tmp_path):
    config = DEFAULT_CONFIG_YAML.replace(
        "logging.handlers.TimedRotatingFileHandler", "logging.FileHandler"
    ).replace('when: "D"', "mode: w")
    config = config.replace("{data_filename}", (tmp_path / "all.log").as_posix())
    config = config.replace("{schema_filename}", (tmp_path / "schema.log").as_posix())
    config_file = tmp_path / "log_config.yaml"
    config_file.write_text(config)
    monitors = [
        DefaultMonitor(name, str(tmp_path), log_config_file=str(config_file))
        for name in ("model_a", "model_b")
    ]
    try:
        for i in (1, 2):
            for monitor in monitors:
                monitor.start_record()
                monitor.log(f"{monitor.name}#{i}", "x", "feature", "categorical")
                monitor.stop_record()

        data = (tmp_path / "all.log").read_text()
        records = [json.loads(line)["x"] for line in data.splitlines()]
        assert records == ["model_a#1", "model_b#1", "model_a#2", "model_b#2"]
    finally:
        close_handlers(monitors)
