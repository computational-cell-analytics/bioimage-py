"""Tests for the shared progress helper."""
import sys
import threading
import types

import pytest

import bioimage_py.progress as progress_module
from bioimage_py.progress import progress_bar


class _RecordingBar:
    """Stand-in for a ``tqdm`` class that records its use."""

    instances = []

    def __init__(self, total=None, desc=None, unit=None):
        self.total, self.desc, self.unit = total, desc, unit
        self.updates, self.postfix, self.closed = [], None, False
        type(self).instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def update(self, increment):
        self.updates.append(increment)

    def set_postfix(self, refresh=True, **fields):
        self.postfix = fields


def _bar_class():
    return type("Bar", (_RecordingBar,), {"instances": []})


class _Recorder:
    def __init__(self):
        self.starts, self.updates = [], []

    def start(self, total, name):
        self.starts.append((total, name))

    def update(self, increment):
        self.updates.append(increment)


@pytest.fixture(autouse=True)
def no_napari(monkeypatch):
    # A pytest plugin of an installed napari imports it, so remove it for the test.
    for module_name in list(sys.modules):
        if module_name == "napari" or module_name.startswith("napari."):
            monkeypatch.delitem(sys.modules, module_name)


@pytest.fixture
def tqdm_bar(monkeypatch):
    bar = _bar_class()
    monkeypatch.setattr(progress_module, "tqdm", bar)
    return bar


@pytest.fixture
def napari_bar(monkeypatch):
    bar = _bar_class()
    napari = types.ModuleType("napari")
    napari_utils = types.ModuleType("napari.utils")
    napari_utils.progress = bar
    napari.utils = napari_utils
    monkeypatch.setitem(sys.modules, "napari", napari)
    monkeypatch.setitem(sys.modules, "napari.utils", napari_utils)
    return bar


def test_default_uses_tqdm_without_napari(tqdm_bar):
    for progress in (None, True):
        tqdm_bar.instances.clear()
        with progress_bar(7, "pass", progress, unit="item") as reporter:
            reporter.update(3)
            reporter.update(4)
        (bar,) = tqdm_bar.instances
        assert (bar.total, bar.desc, bar.unit) == (7, "pass", "item")
        assert bar.updates == [3, 4]
        assert bar.closed
    assert "napari" not in sys.modules


def test_napari_bar_on_main_thread(tqdm_bar, napari_bar):
    with progress_bar(5, "pass") as reporter:
        reporter.update(5)
    (bar,) = napari_bar.instances
    assert bar.total == 5 and bar.updates == [5] and bar.closed
    assert not tqdm_bar.instances


def test_tqdm_on_other_thread_with_napari(tqdm_bar, napari_bar):
    def work():
        with progress_bar(5, "pass") as reporter:
            reporter.update(5)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert not napari_bar.instances
    (bar,) = tqdm_bar.instances
    assert bar.updates == [5] and bar.closed


def test_tqdm_when_napari_has_no_progress_class(tqdm_bar, monkeypatch):
    monkeypatch.setitem(sys.modules, "napari", types.ModuleType("napari"))
    monkeypatch.setitem(sys.modules, "napari.utils", types.ModuleType("napari.utils"))
    with progress_bar(2, "pass") as reporter:
        reporter.update(2)
    assert len(tqdm_bar.instances) == 1


def test_false_shows_nothing(tqdm_bar, napari_bar):
    with progress_bar(5, "pass", False) as reporter:
        reporter.update(2)
        reporter.advance_to(5)
        reporter.set_status(ok=1)
    assert not tqdm_bar.instances and not napari_bar.instances


def test_progress_object_replaces_bar(tqdm_bar, napari_bar):
    recorder = _Recorder()
    with progress_bar(6, "pass", recorder) as reporter:
        reporter.update(2)
        reporter.set_status(ok=1)
        reporter.update(4)
    assert recorder.starts == [(6, "pass")]
    assert recorder.updates == [2, 4]
    assert not tqdm_bar.instances and not napari_bar.instances


def test_bar_closed_after_error(tqdm_bar):
    with pytest.raises(RuntimeError, match="boom"):
        with progress_bar(3, "pass") as reporter:
            reporter.update(1)
            raise RuntimeError("boom")
    (bar,) = tqdm_bar.instances
    assert bar.closed and bar.updates == [1]


def test_advance_to_reports_positive_deltas_only():
    recorder = _Recorder()
    with progress_bar(10, "pass", recorder) as reporter:
        for completed in (3, 3, 2, 7, 25):
            reporter.advance_to(completed)
    assert recorder.updates == [3, 4, 3]


def test_set_status_updates_bar_postfix(tqdm_bar):
    with progress_bar(1, "pass") as reporter:
        reporter.set_status(ok=2, failed=0)
    assert tqdm_bar.instances[0].postfix == {"ok": 2, "failed": 0}


@pytest.mark.parametrize("invalid", [1, "bar", object()])
def test_invalid_progress_raises(invalid):
    with pytest.raises(TypeError, match="progress must be"):
        with progress_bar(1, "pass", invalid):
            pass
