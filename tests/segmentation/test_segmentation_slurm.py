"""Cluster-gated slurm parity tests for the block-wise multicut and the segmentation stitching.

These submit real sbatch array jobs, so they are skipped unless ``sbatch`` is on ``PATH`` and
``BIOIMAGE_PY_SHARED_TMP`` points at a shared filesystem (same gate as ``tests/test_slurm_runner.py``).
They extend the ``local`` / ``subprocess`` coverage in ``tests/test_blockwise_multicut.py`` and
``tests/segmentation/test_stitching.py`` to slurm: the slurm results must equal the local ones exactly,
and the temporary data (persisted problem, block store, overlap table, labeling) must be removed.

Partition/account default to this cluster's CPU test queue and can be overridden via the
``BIOIMAGE_PY_SLURM_PARTITION`` / ``BIOIMAGE_PY_SLURM_ACCOUNT`` env vars.
"""
import os
import shutil
import sys

import cloudpickle
import numpy as np
import pytest

import bioimage_cpp as bic
import bioimage_py as bp
from bioimage_py.graph import distributed_rag
from bioimage_py.runner import SlurmConfig

# Skip unless the slurm CLI and a shared filesystem (for the job temp + test arrays) are both
# available; computed here rather than imported from conftest to avoid a fragile module import.
pytestmark = pytest.mark.skipif(
    shutil.which("sbatch") is None or not os.environ.get("BIOIMAGE_PY_SHARED_TMP"),
    reason="needs sbatch on PATH and BIOIMAGE_PY_SHARED_TMP set to a shared-filesystem dir",
)

# The stitching segmentation functions are cloudpickled into the job payload; this module is not
# importable on the compute nodes, so ship its functions by value.
cloudpickle.register_pickle_by_value(sys.modules[__name__])


def _cfg(tmp_root, **overrides):
    """Build a small SlurmConfig for quick CPU test jobs (duplicated from test_slurm_runner.py)."""
    params = dict(
        tmp_root=tmp_root,
        partition=os.environ.get("BIOIMAGE_PY_SLURM_PARTITION", "standard96s:test"),
        account=os.environ.get("BIOIMAGE_PY_SLURM_ACCOUNT", "nim00007"),
        time="00:10:00",
        cpus_per_task=1,
        mem="2G",
        poll_interval=5.0,
    )
    params.update(overrides)
    return SlurmConfig(**params)


def _temporaries(tmp_root):
    """The bioimage_py temp folders left under ``tmp_root`` (the test arrays are named ``arr_*``)."""
    return [name for name in os.listdir(tmp_root) if name.startswith("bioimage_py_")]


# --- block-wise multicut ---

def _same_partition(a, b):
    """Whether two node labelings define the same partition (ids may differ)."""
    a = np.asarray(a)
    b = np.asarray(b)
    return np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])


def _macro_cluster_problem(sp_size=8, grid=4, block_shape=(16, 16)):
    """Superpixels on a grid whose clean multicut is 2x2 macro clusters (as in test_blockwise_multicut.py)."""
    size = sp_size * grid
    sp = (np.arange(size)[:, None] // sp_size * grid + np.arange(size)[None, :] // sp_size).astype("uint32")
    ids = np.arange(grid * grid)
    macro = (ids // grid // 2) * (grid // 2) + (ids % grid) // 2
    graph = distributed_rag(sp, block_shape=block_shape)
    uv = np.asarray(graph.uv_ids())
    costs = np.where(macro[uv[:, 0]] == macro[uv[:, 1]], 10.0, -10.0)
    return sp, macro, graph, costs


def test_slurm_blockwise_multicut_parity(shared_zarr_factory, shared_tmp_path):
    block_shape = (16, 16)
    sp, macro, graph, costs = _macro_cluster_problem(block_shape=block_shape)
    kwargs = dict(block_shape=block_shape, n_levels=2, num_workers=3)

    local = np.asarray(bp.segmentation.blockwise_multicut(graph, costs, sp, **kwargs))
    seg = shared_zarr_factory(sp, chunks=block_shape)
    slurm = np.asarray(bp.segmentation.blockwise_multicut(
        graph, costs, seg, job_type="slurm", job_config=_cfg(shared_tmp_path), **kwargs))

    # The distributed map step is deterministic -> the node labelings are bit-identical.
    np.testing.assert_array_equal(local, slurm)
    assert _same_partition(slurm, macro)
    assert not _temporaries(shared_tmp_path)


# --- stitching ---

def _segment(tile, tile_id=None):
    """Connected-component label the foreground of a tile."""
    return bic.segmentation.label(tile > 0, connectivity=1).astype("uint32")


def _segment_skip_tile_1(tile, tile_id=None):
    """Label a tile, but return only background for tile 1 (a tile that misses its objects)."""
    seg = _segment(tile)
    return np.zeros_like(seg) if tile_id == 1 else seg


# halo: the block store + halo-overlap evidence, with tile 1 missing its objects so that the
# complete_from_halo pass has something to fill; interface: the store-free mode with its in-place write.
@pytest.mark.parametrize("evidence,segmentation_function,complete_from_halo", [
    ("halo", _segment_skip_tile_1, True),
    ("interface", _segment, False),
])
def test_slurm_stitch_segmentation_parity(evidence, segmentation_function, complete_from_halo,
                                          shared_zarr_factory, shared_tmp_path):
    binary_blobs = pytest.importorskip("skimage.data").binary_blobs
    data = binary_blobs(256, blob_size_fraction=0.1, volume_fraction=0.25, n_dim=2, rng=0)
    tile_shape, tile_overlap = (128, 128), (32, 32)
    kwargs = dict(evidence=evidence, complete_from_halo=complete_from_halo, min_size=50)

    local = bp.segmentation.stitch_segmentation(data, segmentation_function, tile_shape, tile_overlap, **kwargs)

    zin = shared_zarr_factory(data.astype("uint8"), chunks=tile_shape)
    zout = shared_zarr_factory(shape=data.shape, chunks=tile_shape, dtype="uint64", fill=0)
    bp.segmentation.stitch_segmentation(
        zin, segmentation_function, tile_shape, tile_overlap, output=zout, num_workers=3, job_type="slurm",
        job_config=_cfg(shared_tmp_path), **kwargs,
    )
    assert np.array_equal(np.asarray(local), zout[:])
    assert not _temporaries(shared_tmp_path)
