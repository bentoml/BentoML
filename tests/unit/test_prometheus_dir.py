from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pytest

from bentoml._internal.configuration.containers import BentoMLContainer
from bentoml.serving import ensure_prometheus_dir


@pytest.fixture(name="multiproc_dir")
def fixture_multiproc_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    path = tmp_path / "nested" / "metrics"
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(path))
    provider = BentoMLContainer.prometheus_multiproc_dir
    before = provider.get()
    provider.reset()
    yield path
    provider.set(before)


def test_env_var_overrides_default(multiproc_dir: Path):
    assert ensure_prometheus_dir() == os.path.realpath(multiproc_dir)
    assert multiproc_dir.is_dir()


def test_default_is_under_bentoml_home(
    multiproc_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR")
    assert BentoMLContainer.prometheus_multiproc_dir.get() == os.path.join(
        BentoMLContainer.bentoml_home.get(), "prometheus_multiproc_dir"
    )


def test_only_stale_metrics_are_deleted(multiproc_dir: Path):
    multiproc_dir.mkdir(parents=True)
    metrics = ["counter_1.db", "histogram_23.db", "summary_4.db", "gauge_livesum_5.db"]
    others = ["my.db", "counter_1.db.bak", "notes.txt"]
    for name in metrics + others:
        multiproc_dir.joinpath(name).touch()
    multiproc_dir.joinpath("sub").mkdir()
    inode = multiproc_dir.stat().st_ino

    ensure_prometheus_dir()

    assert sorted(p.name for p in multiproc_dir.iterdir()) == sorted([*others, "sub"])
    # it may be a mount point, which can't be deleted and created again
    assert multiproc_dir.stat().st_ino == inode


def test_matches_files_of_prometheus_client(multiproc_dir: Path):
    """The names of the files are up to prometheus_client, check the real ones."""
    import subprocess

    multiproc_dir.mkdir(parents=True)
    code = """
from prometheus_client import Counter, Gauge, Histogram, Summary
Counter("c", "").inc(); Histogram("h", "").observe(1); Summary("s", "").observe(1)
for mode in ("all", "liveall", "min", "livemax", "sum", "mostrecent"):
    Gauge(f"g_{mode}", "", multiprocess_mode=mode).set(1)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    assert len(list(multiproc_dir.iterdir())) == 9

    ensure_prometheus_dir()

    assert not list(multiproc_dir.iterdir())


def test_not_clean(multiproc_dir: Path):
    multiproc_dir.mkdir(parents=True)
    multiproc_dir.joinpath("counter_1.db").touch()
    with pytest.raises(RuntimeError, match="not empty"):
        ensure_prometheus_dir(clean=False, use_alternative=False)


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="requires file permissions"
)
def test_fall_back_with_warning_if_not_writable(
    multiproc_dir: Path, caplog: pytest.LogCaptureFixture
):
    multiproc_dir.mkdir(parents=True)
    multiproc_dir.chmod(0o500)
    with caplog.at_level(logging.WARNING, logger="bentoml.serving"):
        path = ensure_prometheus_dir()
    assert path != os.path.realpath(multiproc_dir)
    assert os.access(path, os.W_OK)
    assert str(multiproc_dir.name) in caplog.text
