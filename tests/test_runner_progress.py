"""Tests for progress reporting of the runners and the block-wise operations."""
import threading

import numpy as np
import pytest

import bioimage_py as bp
import bioimage_py.progress as progress_module
from bioimage_py.runner import RunnerError, get_runner
from bioimage_py.util import to_roi


class _Recorder:
    """A `Progress` object that records each call and its thread."""

    def __init__(self):
        self.starts, self.updates, self.threads = [], [], set()

    def start(self, total, name):
        self.starts.append((total, name))
        self.updates.append([])
        self.threads.add(threading.get_ident())

    def update(self, increment):
        self.updates[-1].append(increment)
        self.threads.add(threading.get_ident())

    def check(self, expected):
        """Check the passes: one start for each, complete updates, calling thread only."""
        assert self.starts == expected
        assert [sum(updates) for updates in self.updates] == [total for total, _ in expected]
        assert all(increment > 0 for updates in self.updates for increment in updates)
        assert self.threads <= {threading.get_ident()}


@pytest.fixture
def recorder(monkeypatch):
    """A recorder; the test fails if any bar is created while it is in use."""
    def no_bar():
        raise AssertionError("A progress bar was created although a Progress object was passed.")

    monkeypatch.setattr(progress_module, "_bar_class", no_bar)
    return _Recorder()


def _block_max(block, inputs, outputs, mask):
    return float(np.max(inputs[0][to_roi(block)]))


def _write_block(block, inputs, outputs, mask):
    roi = to_roi(block)
    outputs[0][roi] = inputs[0][roi]


def _square(index):
    return index * index


def _batch_size(batch):
    return batch.size


def _make_block_max():
    """Return a closure, which cloudpickle sends by value to a subprocess worker."""
    def function(block, inputs, outputs, mask):
        return float(np.max(inputs[0][to_roi(block)]))
    return function


def _make_square():
    def function(index):
        return index * index
    return function


def _make_fail_at(bad):
    def function(index):
        if index == bad:
            raise ValueError("boom")
        return index
    return function


class _SumReducer:
    def initial(self):
        return 0

    def update(self, accumulator, value):
        return accumulator + value

    def merge(self, left, right):
        return left + right

    def finalize(self, accumulator):
        return accumulator


@pytest.mark.parametrize("num_workers", [1, 3])
def test_local_run(recorder, rng, num_workers):
    data = rng.random((32, 32))
    results = get_runner("local").run(_block_max, [data], block_shape=(8, 8), num_workers=num_workers,
                                      has_return_val=True, name="blocks", progress=recorder)
    assert len(results) == 16
    recorder.check([(16, "blocks")])


def test_local_run_with_reducer(recorder, rng):
    data = rng.random((32, 32))
    get_runner("local").run(_block_max, [data], block_shape=(8, 8), num_workers=2, has_return_val=True,
                            name="reduce", reducer=_SumReducer(), reduction_batch_size=3,
                            progress=recorder)
    recorder.check([(16, "reduce")])


def test_local_run_with_sharded_output(recorder, zarr_factory, rng):
    data = rng.random((64, 64)).astype("float32")
    out = zarr_factory(shape=(64, 64), chunks=(16, 16), shards=(32, 32), dtype="float32", fill=0.0)
    get_runner("local").run(_write_block, [data], outputs=[out], block_shape=(16, 16), num_workers=2,
                            name="sharded", progress=recorder)
    assert np.array_equal(out[:], data)
    recorder.check([(16, "sharded")])


def test_local_map(recorder):
    results = get_runner("local").map(_square, 9, num_workers=3, name="items", progress=recorder)
    assert results == [index * index for index in range(9)]
    recorder.check([(9, "items")])


def test_local_map_batches(recorder):
    results = get_runner("local").map_batches(_batch_size, 10, batch_size=4, num_workers=2,
                                              has_return_val=True, name="batches", progress=recorder)
    assert results == [4, 4, 2]
    # The total and the updates of a batch pass count the items.
    recorder.check([(10, "batches")])


def test_local_failure_reports_completed_items_only(recorder):
    with pytest.raises(RunnerError):
        get_runner("local").map(_make_fail_at(2), 6, num_workers=1, name="items", progress=recorder)
    assert recorder.starts == [(6, "items")]
    # Items 0 and 1 are complete. Item 3 can complete too, because it starts before item 2 fails.
    assert 2 <= sum(recorder.updates[0]) <= 3
    assert recorder.threads <= {threading.get_ident()}


def test_progress_false_and_default(capfd, rng):
    data = rng.random((16, 16))
    runner = get_runner("local")
    runner.run(_block_max, [data], block_shape=(8, 8), has_return_val=True, name="quiet-pass",
               progress=False)
    assert capfd.readouterr().err == ""
    # The name does not switch the bar off. A pass without a name shows a bar too.
    runner.run(_block_max, [data], block_shape=(8, 8), has_return_val=True)
    assert "4/4" in capfd.readouterr().err
    runner.run(_block_max, [data], block_shape=(8, 8), has_return_val=True, name="loud-pass")
    assert "loud-pass" in capfd.readouterr().err


def test_invalid_progress_raises(rng):
    with pytest.raises(TypeError, match="progress must be"):
        get_runner("local").run(_block_max, [rng.random((16, 16))], block_shape=(8, 8),
                                has_return_val=True, progress="yes")


def test_subprocess_run(recorder, zarr_factory, rng):
    data = zarr_factory(rng.random((32, 32)).astype("float32"), chunks=(8, 8))
    results = get_runner("subprocess").run(_make_block_max(), [data], block_shape=(8, 8), num_workers=3,
                                           has_return_val=True, name="blocks", progress=recorder)
    assert len(results) == 16
    recorder.check([(16, "blocks")])


def test_subprocess_map(recorder):
    results = get_runner("subprocess").map(_make_square(), 7, num_workers=2, name="items",
                                           progress=recorder)
    assert results == [index * index for index in range(7)]
    recorder.check([(7, "items")])


def test_label_reports_each_pass(recorder, rng):
    binary = rng.random((32, 32)) > 0.5
    bp.segmentation.label(binary, connectivity=2, block_shape=(8, 8), num_workers=2, progress=recorder)
    recorder.check([(16, "label-blocks"), (16, "merge-faces"), (16, "relabel")])


def test_label_direct_path_reports_nothing(recorder, rng):
    bp.segmentation.label(rng.random((32, 32)) > 0.5, progress=recorder)
    assert recorder.starts == []


@pytest.mark.parametrize("job_type", ["local", "subprocess"])
def test_edge_features_report_one_pass(recorder, zarr_factory, rng, job_type):
    labels = zarr_factory(rng.integers(0, 6, size=(32, 32)).astype("uint64"), chunks=(8, 8))
    edge_map = zarr_factory(rng.random((32, 32)).astype("float32"), chunks=(8, 8))
    graph, features = bp.graph.distributed_edge_features(
        labels, edge_map, block_shape=(8, 8), num_workers=2, job_type=job_type, progress=recorder)
    assert features.shape == (graph.number_of_edges, 2)
    recorder.check([(16, "distributed-edge_map")])


def test_rag_reports_one_pass(recorder, rng):
    labels = rng.integers(0, 6, size=(32, 32)).astype("uint64")
    bp.graph.distributed_rag(labels, block_shape=(8, 8), num_workers=2, progress=recorder)
    recorder.check([(16, "distributed-rag")])


def test_unique_and_min_max_report(recorder, rng):
    data = rng.integers(0, 50, size=(32, 32)).astype("uint32")
    bp.stats.unique(data, block_shape=(8, 8), num_workers=2, progress=recorder)
    bp.stats.min_and_max(data, block_shape=(8, 8), num_workers=2, progress=recorder)
    recorder.check([(16, "unique"), (16, "min_and_max")])
