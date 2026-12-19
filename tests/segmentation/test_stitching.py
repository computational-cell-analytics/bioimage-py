"""Tests for tile-wise segmentation stitching (multicut over an instance-correspondence graph).

Mirrors elf's ``test/segmentation/test_stitching.py`` (binary-blobs data, compared with the adapted
Rand error after dropping tiny segments that may stitch ambiguously), adds the local/subprocess
parity check that is the core correctness guarantee of bioimage_py, and a suite of synthetic tile
scenarios with prescribed per-tile labels (``_LookupSegmenter``) that isolate the stitching behaviour:
halo correspondences whose cores do not touch, one-to-many splits, tiny overlaps, multi-axis crossings,
the two-phase block-store API, the store-free interface evidence, the size filter, the overlap table, ...
"""
import os
import re
import sys

import cloudpickle
import numpy as np
import pytest

from scipy.ndimage import binary_erosion

import bioimage_cpp as bic
import bioimage_py as bp
from bioimage_py.runner import RunnerConfig, RunnerError
from bioimage_py.segmentation import stitching
from bioimage_py.tables import TableDataset
from bioimage_py.util import get_blocking

# The blob generator lives in scikit-image; skip the whole module if it is not installed.
binary_blobs = pytest.importorskip("skimage.data").binary_blobs

# The subprocess backend cloudpickles the segmentation function. Functions defined in a normal user
# script (``__main__``) or an installed package are shipped by value / re-imported automatically;
# functions defined in a pytest-imported test module are not re-importable on the worker, so ship
# this module's functions by value.
cloudpickle.register_pickle_by_value(sys.modules[__name__])


# --- module-level segmentation functions (picklable, so the subprocess backend can ship them) ---

def _segment(tile, tile_id=None):
    """Connected-component label the foreground of a tile."""
    return bic.segmentation.label(tile > 0, connectivity=1).astype("uint32")


def _segment_no_background(tile, tile_id=None):
    """Label a tile and shift by 1 so there is no background (0) label."""
    return bic.segmentation.label(tile > 0, connectivity=1).astype("uint32") + 1


def _segment_skip_tile_1(tile, tile_id=None):
    """Label a tile, but return only background for tile 1 (a tile that misses its objects)."""
    seg = _segment(tile)
    return np.zeros_like(seg) if tile_id == 1 else seg


def _segment_erode_tile_1(tile, tile_id=None):
    """Label a tile, but erode the foreground of tile 1 first (a tile that segments its objects smaller)."""
    return _segment(binary_erosion(tile > 0, iterations=2) if tile_id == 1 else tile)


def _failing_segment(tile, tile_id=None):
    """Label a tile, but fail for tile 1 (to test the block store preservation)."""
    if tile_id == 1:
        raise RuntimeError("tile 1 failed on purpose")
    return _segment(tile, tile_id)


class _LookupSegmenter:
    """Picklable segmentation function returning prescribed tile-local labels per tile.

    ``labels_by_block`` maps a block id to a full-volume label array (tile-local ids); the haloed tile's
    region is cropped out of it, so border-clipped tiles get the right shape. Blocks without an entry
    return zeros.
    """

    def __init__(self, shape, tile_shape, tile_overlap, labels_by_block):
        self.shape = tuple(shape)
        self.tile_shape = tuple(tile_shape)
        self.tile_overlap = tuple(tile_overlap)
        self.labels_by_block = {int(k): np.asarray(v) for k, v in labels_by_block.items()}

    def __call__(self, tile, block_id):
        blocking = get_blocking(self.shape, self.tile_shape)
        outer = blocking.get_block_with_halo(int(block_id), list(self.tile_overlap)).outer_block
        roi = tuple(slice(int(b), int(e)) for b, e in zip(outer.begin, outer.end))
        labels = self.labels_by_block.get(int(block_id))
        if labels is None:
            return np.zeros(tuple(int(s) for s in outer.shape), dtype="uint32")
        return labels[roi]


# --- data helpers (after elf's TestStitching) ---

def _get_data(size=256, ndim=2, seed=0):
    """A binary blob image, labeled into instances (the blobs are otherwise semantic)."""
    data = binary_blobs(size, blob_size_fraction=0.1, volume_fraction=0.25, n_dim=ndim, rng=seed)
    return bic.segmentation.label(data, connectivity=1).astype("uint64") > 0


def _make_tiled(data, tile_shape):
    """Build a tiled labeling with ids unique across tiles, plus the un-tiled reference."""
    reference = bic.segmentation.label(data, connectivity=1).astype("uint64")
    blocking = bic.utils.Blocking([0] * data.ndim, list(data.shape), list(tile_shape))
    tiled = np.zeros(data.shape, dtype="uint64")
    offset = 0
    for block_id in range(blocking.number_of_blocks):
        block = blocking.get_block(block_id)
        roi = tuple(slice(int(b), int(e)) for b, e in zip(block.begin, block.end))
        tile = bic.segmentation.label(data[roi], connectivity=1).astype("uint64")
        mask = tile != 0
        if mask.sum() > 0:
            tile[mask] += offset
            offset = int(tile.max())
        tiled[roi] = tile
    return tiled, reference


def _check_result(segmentation, expected, rtol=1e-2, atol=1e-2):
    """Assert the stitched result matches the reference up to the adapted Rand error (small-segment tolerant)."""
    segmentation = np.asarray(segmentation).copy()
    expected = np.asarray(expected).copy()
    assert segmentation.shape == expected.shape
    # Drop small segments before evaluation: they can stitch ambiguously.
    ids, sizes = np.unique(segmentation, return_counts=True)
    drop = np.isin(segmentation, ids[sizes < 250])
    segmentation[drop] = 0
    expected[drop] = 0
    are, _ = bp.evaluation.rand_index(segmentation, expected)
    assert np.isclose(are, 0.0, rtol=rtol, atol=atol), f"adapted Rand error too high: {are}"


# --- synthetic scenario helpers ---

# Two tiles along axis 0: tile 0 = rows [0, 32) (haloed: [0, 40)), tile 1 = rows [32, 64) (haloed: [24, 64)).
# The shared halo face is rows [24, 40).
_SHAPE2, _TILE2, _HALO2 = (64, 64), (32, 64), (8, 8)


def _paint(shape, boxes, dtype="uint32"):
    """A full-volume label array with ``label`` painted into each ``(label, roi)`` box."""
    labels = np.zeros(shape, dtype=dtype)
    for label, roi in boxes:
        labels[roi] = label
    return labels


def _stitch(segmenter, **kwargs):
    """Run `stitch_segmentation` with a `_LookupSegmenter` (the input data is irrelevant)."""
    data = np.zeros(segmenter.shape, dtype="uint8")
    return bp.segmentation.stitch_segmentation(data, segmenter, segmenter.tile_shape, segmenter.tile_overlap,
                                               **kwargs)


def _n_objects(segmentation):
    segmentation = np.asarray(segmentation)
    return len(np.unique(segmentation[segmentation != 0]))


def _same_partition(a, b):
    """Whether two label images describe the same partition (equal up to a renaming of the ids)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    pairs = np.unique(np.stack([a, b]), axis=1)
    return len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))


def _fill_store(store, segmenter, shape, tile_shape, tile_overlap):
    """Fill a block store by calling ``segmenter`` on every haloed tile (of a zero input)."""
    data = np.zeros(shape, dtype="uint8")
    blocking = get_blocking(shape, tile_shape)
    for block_id in range(blocking.number_of_blocks):
        outer = blocking.get_block_with_halo(block_id, list(tile_overlap)).outer_block
        roi = tuple(slice(int(b), int(e)) for b, e in zip(outer.begin, outer.end))
        labels = np.asarray(segmenter(data[roi], block_id))
        store[(block_id,) + tuple(slice(0, s) for s in labels.shape)] = labels


# --- stitch_segmentation on blob data ---

@pytest.mark.parametrize("tile_shape", [(128, 128), (256, 256), (128, 256), (224, 224)])
def test_stitch_segmentation(tile_shape):
    for seed in range(3):
        data = _get_data(seed=seed)
        expected = _segment(data).astype("uint64")
        stitched = bp.segmentation.stitch_segmentation(data, _segment, tile_shape, (32, 32))
        _check_result(stitched, expected)


@pytest.mark.parametrize("tile_shape", [(32, 32, 32), (64, 64, 64), (32, 64, 24)])
def test_stitch_segmentation_3d(tile_shape):
    data = _get_data(size=128, ndim=3)
    expected = _segment(data).astype("uint64")
    stitched = bp.segmentation.stitch_segmentation(data, _segment, tile_shape, (8, 8, 8))
    _check_result(stitched, expected, rtol=0.1, atol=0.1)


def test_stitch_segmentation_return_before():
    data = _get_data()
    stitched, pre = bp.segmentation.stitch_segmentation(
        data, _segment, (128, 128), (16, 16), return_before_stitching=True,
    )
    assert stitched.shape == data.shape
    assert pre.shape == data.shape
    # Stitching can only merge ids, so it never increases the object count; its ids are consecutive.
    assert int(stitched.max()) == _n_objects(stitched) <= _n_objects(pre)
    # The pre-stitch ids are compact: tile-local ids offset by the object counts of the preceding
    # (haloed) tiles, not by a per-tile constant.
    blocking = get_blocking(data.shape, (128, 128))
    n_tile_objects = 0
    for block_id in range(blocking.number_of_blocks):
        outer = blocking.get_block_with_halo(block_id, [16, 16]).outer_block
        roi = tuple(slice(int(b), int(e)) for b, e in zip(outer.begin, outer.end))
        n_tile_objects += int(_segment(data[roi]).max())
    assert int(pre.max()) <= n_tile_objects


def test_stitch_segmentation_no_background():
    data = _get_data()
    stitched = bp.segmentation.stitch_segmentation(
        data, _segment_no_background, (128, 128), (16, 16), with_background=False,
    )
    assert stitched.shape == data.shape
    assert not (stitched == 0).any()


def test_stitch_segmentation_channels():
    data = _get_data()
    data_xyc = np.stack([data, data, data], axis=-1).astype("uint8")

    def _segment_c0(tile, tile_id=None):
        return bic.segmentation.label(tile[..., 0] > 0, connectivity=1).astype("uint32")

    expected = _segment(data).astype("uint64")
    stitched = bp.segmentation.stitch_segmentation(
        data_xyc, _segment_c0, (128, 128), (32, 32), shape=data.shape,
    )
    assert stitched.shape == data.shape
    _check_result(stitched, expected)


def test_stitch_segmentation_single_tile_equals_unblocked():
    data = _get_data()
    stitched = bp.segmentation.stitch_segmentation(data, _segment, data.shape, (8, 8))
    expected, _, _ = bic.segmentation.relabel_sequential(_segment(data).astype("uint64"), offset=1)
    assert np.array_equal(stitched, expected)


# --- synthetic scenarios: the stitching decisions in isolation ---

def test_halo_correspondence_without_core_contact():
    # Tile 1's prediction of the object is eroded at the top so that the two written cores do not touch
    # at the seam (rows 32/33 are empty), while both predictions overlap strongly in the shared halo.
    tile0 = _paint(_SHAPE2, [(1, (slice(20, 40), slice(20, 40)))])
    tile1 = _paint(_SHAPE2, [(1, (slice(34, 50), slice(20, 40)))])
    stitched = _stitch(_LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: tile0, 1: tile1}))
    assert _n_objects(stitched) == 1
    assert stitched[25, 25] == stitched[40, 25] != 0
    assert (stitched[32:34, 20:40] == 0).all()  # cores are copied as they are (no seam composition)


def test_one_to_many_is_side_independent():
    whole = _paint(_SHAPE2, [(1, (slice(20, 44), slice(20, 40)))])
    split = _paint(_SHAPE2, [(1, (slice(20, 44), slice(20, 30))), (2, (slice(20, 44), slice(30, 40)))])
    cases = [
        (_LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: whole, 1: split}), (25, 25), [(40, 25), (40, 35)]),
        (_LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: split, 1: whole}), (40, 25), [(25, 25), (25, 35)]),
    ]
    for segmenter, whole_point, half_points in cases:
        # With competition one neighbouring tile cannot override the tile-local split, the whole
        # object joins exactly one of the halves (the other one stays a separate object).
        # (Under the geometric mean each half has p ~ 0.71; under "max" a contained half has p = 1.)
        stitched = _stitch(segmenter, overlap_metric="geometric", competition_disaffinity=0.8)
        assert _n_objects(stitched) == 2
        assert sum(stitched[whole_point] == stitched[p] for p in half_points) == 1
        # Without competition (the default) the correspondences merge transitively.
        assert _n_objects(_stitch(segmenter)) == 1
        assert _n_objects(_stitch(segmenter, overlap_metric="geometric")) == 1


def test_two_agreeing_neighbours_override_split():
    # Three tiles along z; the middle tile splits the object that both its neighbours predict whole.
    shape, tile_shape, halo = (96, 32, 32), (32, 32, 32), (8, 8, 8)
    whole = _paint(shape, [(1, (slice(24, 72), slice(8, 24), slice(8, 24)))])
    split = _paint(shape, [(1, (slice(24, 72), slice(8, 24), slice(8, 16))),
                           (2, (slice(24, 72), slice(8, 24), slice(16, 24)))])
    stitched = _stitch(_LookupSegmenter(shape, tile_shape, halo, {0: whole, 1: split, 2: whole}),
                       overlap_metric="geometric", competition_disaffinity=0.8)
    assert _n_objects(stitched) == 1
    # With a single agreeing neighbour the split is kept (the whole object joins one half).
    stitched = _stitch(_LookupSegmenter((64, 32, 32), tile_shape, halo, {0: whole[:64], 1: split[:64]}),
                       overlap_metric="geometric", competition_disaffinity=0.8)
    assert _n_objects(stitched) == 2


def test_tiny_fragment_needs_support():
    # A one-voxel fragment (id 2) in tile 0's core is fully contained in tile 1's prediction of the
    # object: the containment-based "max" metric (the default) merges it, unless it lacks absolute
    # support; the symmetric metrics keep it separate.
    tile0 = _paint(_SHAPE2, [(1, (slice(20, 40), slice(20, 40))), (2, (slice(31, 32), slice(45, 46)))])
    tile1 = _paint(_SHAPE2, [(1, (slice(24, 50), slice(20, 50)))])
    segmenter = _LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: tile0, 1: tile1})
    assert _n_objects(_stitch(segmenter)) == 1
    assert _n_objects(_stitch(segmenter, min_overlap=2)) == 2
    assert _n_objects(_stitch(segmenter, overlap_metric="geometric")) == 2


def test_accidental_seam_overlap_stays_cut():
    # Two different objects that overlap by a single row at the seam.
    tile0 = _paint(_SHAPE2, [(1, (slice(10, 33), slice(20, 40)))])
    tile1 = _paint(_SHAPE2, [(1, (slice(32, 54), slice(20, 40)))])
    stitched = _stitch(_LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: tile0, 1: tile1}))
    assert _n_objects(stitched) == 2


def test_touching_objects_on_seam_stay_separate():
    truth = _paint(_SHAPE2, [(1, (slice(10, 32), slice(20, 40))), (2, (slice(32, 54), slice(20, 40)))])
    stitched = _stitch(_LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: truth, 1: truth}))
    assert _n_objects(stitched) == 2
    assert stitched[20, 30] != stitched[45, 30]


@pytest.mark.parametrize("box", [
    (slice(20, 44), slice(4, 20), slice(4, 20)),    # crosses the z seam only
    (slice(4, 20), slice(20, 44), slice(4, 20)),    # crosses the y seam only
    (slice(4, 20), slice(4, 20), slice(20, 44)),    # crosses the x seam only
    (slice(20, 44), slice(20, 44), slice(20, 44)),  # crosses all seams, spans all 8 tiles
])
def test_object_crossing_seams_3d(box):
    shape, tile_shape, halo = (64, 64, 64), (32, 32, 32), (8, 8, 8)
    truth = _paint(shape, [(1, box)])
    stitched = _stitch(_LookupSegmenter(shape, tile_shape, halo, {b: truth for b in range(8)}))
    assert _n_objects(stitched) == 1
    assert np.array_equal(stitched != 0, truth != 0)


def test_object_crossing_corner_2d():
    shape, tile_shape, halo = (64, 64), (32, 32), (8, 8)
    truth = _paint(shape, [(1, (slice(24, 40), slice(24, 40)))])
    stitched = _stitch(_LookupSegmenter(shape, tile_shape, halo, {b: truth for b in range(4)}))
    assert _n_objects(stitched) == 1
    assert np.array_equal(stitched != 0, truth != 0)


def test_non_divisible_tiles_with_halo():
    shape, tile_shape, halo = (70, 50), (32, 24), (8, 8)
    truth = _paint(shape, [(1, (slice(20, 50), slice(10, 40)))])
    n_blocks = get_blocking(shape, tile_shape).number_of_blocks
    stitched = _stitch(_LookupSegmenter(shape, tile_shape, halo, {b: truth for b in range(n_blocks)}))
    assert _n_objects(stitched) == 1
    assert np.array_equal(stitched != 0, truth != 0)


def test_zero_overlap_axis_warns_and_does_not_merge():
    shape, tile_shape, halo = (64, 64), (32, 32), (0, 8)
    # Object 1 crosses the axis-0 seam only (no overlap evidence there), object 2 the axis-1 seam only.
    truth = _paint(shape, [(1, (slice(24, 40), slice(4, 20))), (2, (slice(4, 20), slice(24, 40)))])
    segmenter = _LookupSegmenter(shape, tile_shape, halo, {b: truth for b in range(4)})
    with pytest.warns(UserWarning, match="tile_overlap"):
        stitched = _stitch(segmenter)
    assert _n_objects(stitched) == 3
    assert stitched[10, 30] == stitched[10, 35]  # object 2 merged across the axis-1 seam
    assert stitched[28, 10] != stitched[36, 10]  # object 1 split at the axis-0 seam


def test_no_background_label_zero_is_an_object():
    # Without background the tile-local id 0 of tile 0 is a genuine object and must be stitched.
    tile0 = _paint(_SHAPE2, [(0, (slice(0, 28), slice(None))), (1, (slice(28, 64), slice(None)))])
    tile1 = _paint(_SHAPE2, [(5, (slice(0, 28), slice(None))), (7, (slice(28, 64), slice(None)))])
    stitched = _stitch(_LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: tile0, 1: tile1}), with_background=False)
    assert not (stitched == 0).any()
    assert _n_objects(stitched) == 2
    assert stitched[10, 0] == stitched[26, 0]
    assert stitched[30, 0] == stitched[50, 0]
    assert stitched[10, 0] != stitched[50, 0]


# --- validation errors ---

def test_segmentation_function_result_is_validated():
    data = np.zeros(_SHAPE2, dtype="uint8")

    def _wrong_shape(tile, tile_id=None):
        return np.zeros(tuple(s + 1 for s in tile.shape), dtype="uint32")

    def _negative(tile, tile_id=None):
        return -np.ones(tile.shape, dtype="int32")

    def _too_large(tile, tile_id=None):
        labels = np.zeros(tile.shape, dtype="uint64")
        labels[0, 0] = np.iinfo("uint32").max
        return labels

    for func, match in [(_wrong_shape, "haloed tile shape"), (_negative, "non-negative")]:
        with pytest.raises(RunnerError, match=match):
            bp.segmentation.stitch_segmentation(data, func, _TILE2, _HALO2)
            bp.segmentation.stitch_segmentation(data, func, _TILE2, _HALO2, evidence="interface")
    # Large (sparse) tile-local ids are fine: the tiles are relabeled consecutively.
    stitched = bp.segmentation.stitch_segmentation(data, _too_large, _TILE2, _HALO2)
    assert _n_objects(stitched) == 1 and int(stitched.max()) == 1


def test_stitching_arguments_are_validated():
    data = np.zeros(_SHAPE2, dtype="uint8")
    with pytest.raises(ValueError, match="beta"):
        bp.segmentation.stitch_segmentation(data, _segment, _TILE2, _HALO2, beta=1.0)
    with pytest.raises(ValueError, match="overlap_metric"):
        bp.segmentation.stitch_segmentation(data, _segment, _TILE2, _HALO2, overlap_metric="jaccard")
    with pytest.raises(ValueError, match="min_overlap"):
        bp.segmentation.stitch_segmentation(data, _segment, _TILE2, _HALO2, min_overlap=0)
    with pytest.raises(ValueError, match="competition_disaffinity"):
        bp.segmentation.stitch_segmentation(data, _segment, _TILE2, _HALO2, competition_disaffinity=1.5)
    with pytest.raises(ValueError, match="one entry per spatial axis"):
        bp.segmentation.stitch_segmentation(data, _segment, (32,), _HALO2)
    with pytest.raises(ValueError, match="evidence"):
        bp.segmentation.stitch_segmentation(data, _segment, _TILE2, _HALO2, evidence="faces")
    with pytest.raises(ValueError, match="min_size"):
        bp.segmentation.stitch_segmentation(data, _segment, _TILE2, _HALO2, min_size=0)
    with pytest.raises(ValueError, match="with_background"):
        bp.segmentation.stitch_segmentation(data, _segment, _TILE2, _HALO2, min_size=5, with_background=False)
    with pytest.raises(ValueError, match="dtype uint64"):
        bp.segmentation.stitch_segmentation(data, _segment, _TILE2, _HALO2, output=np.zeros(_SHAPE2, "uint32"))
    with pytest.raises(ValueError, match="complete_from_halo"):
        bp.segmentation.stitch_segmentation(data, _segment, _TILE2, _HALO2, complete_from_halo=True,
                                            evidence="interface")
    with pytest.raises(ValueError, match="complete_from_halo"):
        bp.segmentation.stitch_segmentation(data, _segment_no_background, _TILE2, _HALO2, complete_from_halo=True,
                                            with_background=False)


def test_stitch_segmentation_output_required_for_distributed():
    data = _get_data()
    with pytest.raises(ValueError, match="output.*required"):
        bp.segmentation.stitch_segmentation(data, _segment, (128, 128), (32, 32),
                                            job_type="subprocess")


# --- stitch_block_segmentations (the two-phase API) ---

def test_block_store_shape():
    assert bp.segmentation.block_store_shape((256, 256), (128, 128), (32, 32)) == (4, 192, 192)
    assert bp.segmentation.block_store_shape((70, 50), (32, 24), (8, 8)) == (9, 48, 40)


def test_stitch_block_segmentations_matches_stitch_segmentation(zarr_factory):
    shape, tile_shape, tile_overlap = (64, 64, 64), (32, 32, 32), (8, 8, 8)
    truth = _paint(shape, [(1, (slice(20, 44), slice(20, 44), slice(20, 44))),
                           (2, (slice(4, 16), slice(24, 40), slice(4, 20)))])
    # Tile 3 splits object 1 along x; the others predict the truth.
    split = truth.copy()
    split[truth == 1] = 0
    split[20:44, 20:44, 20:32][truth[20:44, 20:44, 20:32] == 1] = 1
    split[20:44, 20:44, 32:44][truth[20:44, 20:44, 32:44] == 1] = 3
    segmenter = _LookupSegmenter(shape, tile_shape, tile_overlap, {b: (split if b == 3 else truth) for b in range(8)})
    expected = _stitch(segmenter)

    store_shape = bp.segmentation.block_store_shape(shape, tile_shape, tile_overlap)
    store = np.zeros(store_shape, dtype="uint32")
    _fill_store(store, segmenter, shape, tile_shape, tile_overlap)
    stitched = bp.segmentation.stitch_block_segmentations(store, shape, tile_shape, tile_overlap)
    assert np.array_equal(stitched, expected)

    zstore = zarr_factory(store, chunks=(1,) + store_shape[1:])
    zout = zarr_factory(shape=shape, chunks=tile_shape, dtype="uint64", fill=0)
    bp.segmentation.stitch_block_segmentations(zstore, shape, tile_shape, tile_overlap, output=zout,
                                               job_type="subprocess", num_workers=3)
    assert np.array_equal(zout[:], expected)


def test_stitch_block_segmentations_validation():
    shape, tile_shape, tile_overlap = _SHAPE2, _TILE2, _HALO2
    store_shape = bp.segmentation.block_store_shape(shape, tile_shape, tile_overlap)
    with pytest.raises(ValueError, match="block_store has shape"):
        bp.segmentation.stitch_block_segmentations(np.zeros((3,) + store_shape[1:], "uint32"), shape,
                                                   tile_shape, tile_overlap)
    with pytest.raises(ValueError, match="integer labels"):
        bp.segmentation.stitch_block_segmentations(np.zeros(store_shape, "float32"), shape, tile_shape,
                                                   tile_overlap)
    store = np.zeros(store_shape, dtype="int64")
    store[0, 0, 0] = -1
    with pytest.raises(RunnerError, match="non-negative"):
        bp.segmentation.stitch_block_segmentations(store, shape, tile_shape, tile_overlap)


def test_block_store_note_on_any_failure(zarr_factory, tmp_path, monkeypatch):
    # A failure outside the runner (here: the in-process solve) also reports the preserved block store.
    def _fail(*args, **kwargs):
        raise MemoryError("solve failed on purpose")

    monkeypatch.setattr(stitching, "_solve_correspondence_graph", _fail)
    data = _get_data()
    zout = zarr_factory(shape=data.shape, chunks=(128, 128), dtype="uint64", fill=0)
    with pytest.raises(MemoryError) as excinfo:
        bp.segmentation.stitch_segmentation(data, _segment, (128, 128), (32, 32), output=zout,
                                            job_config=RunnerConfig(tmp_root=str(tmp_path)))
    notes = getattr(excinfo.value, "__notes__", [])
    path = re.search(r"preserved at (\S+);", notes[0]).group(1)
    assert os.path.exists(path) and path.startswith(str(tmp_path))


def test_block_store_preserved_on_failure(zarr_factory, tmp_path):
    data = _get_data()
    zin = zarr_factory(data.astype("uint8"), chunks=(128, 128))
    zout = zarr_factory(shape=data.shape, chunks=(128, 128), dtype="uint64", fill=0)
    with pytest.raises(RunnerError) as excinfo:
        bp.segmentation.stitch_segmentation(zin, _failing_segment, (128, 128), (32, 32), output=zout,
                                            job_type="subprocess", job_config=RunnerConfig(tmp_root=str(tmp_path)))
    notes = getattr(excinfo.value, "__notes__", [])
    assert any("preserved at" in note for note in notes)
    path = re.search(r"preserved at (\S+);", notes[0]).group(1)
    assert os.path.exists(path)
    assert path.startswith(str(tmp_path))


# --- stitch_tiled_segmentation ---

@pytest.mark.parametrize("tile_shape", [(224, 224), (256, 256), (512, 512)])
def test_stitch_tiled_segmentation(tile_shape):
    data = _get_data(size=512)
    tiled, reference = _make_tiled(data, tile_shape)
    stitched = bp.segmentation.stitch_tiled_segmentation(tiled, tile_shape)
    _check_result(stitched, reference)


def test_stitch_tiled_segmentation_no_background():
    tiled = _paint(_SHAPE2, [(0, (slice(0, 20), slice(None))), (1, (slice(20, 32), slice(None))),
                             (2, (slice(32, 64), slice(None)))], dtype="uint64")
    stitched = bp.segmentation.stitch_tiled_segmentation(tiled, _TILE2, with_background=False)
    assert not (stitched == 0).any()
    assert _n_objects(stitched) == 2
    assert stitched[25, 0] == stitched[40, 0] != stitched[10, 0]
    # The input is not mutated.
    assert tiled[0, 0] == 0


def test_stitch_tiled_segmentation_default_metric_keeps_tapering_object():
    # The object is 20 pixels wide in tile 0's interface row and tapers to 4 pixels in tile 1's: the
    # contact covers all of the smaller cross-section ("max", the default), but only
    # 4 / sqrt(20 * 4) ~ 0.45 of the geometric mean.
    tiled = _paint(_SHAPE2, [(1, (slice(10, 32), slice(20, 40))), (2, (slice(32, 50), slice(28, 32)))],
                   dtype="uint64")
    assert _n_objects(bp.segmentation.stitch_tiled_segmentation(tiled, _TILE2)) == 1
    assert _n_objects(bp.segmentation.stitch_tiled_segmentation(tiled, _TILE2, overlap_metric="geometric")) == 2


def test_halo_default_metric_merges_tile_fragments():
    # An object that leaves and re-enters tile 0's haloed region is two fragments for tile 0 (they are
    # connected only outside its halo) and one object for tile 1. Both fragments are contained in tile
    # 1's object, so the default ("max") merges them; the geometric mean keeps the small one separate.
    u_shape = [(1, (slice(20, 60), slice(10, 14))), (1, (slice(20, 60), slice(40, 60))),
               (1, (slice(56, 60), slice(10, 60)))]
    tile1 = _paint(_SHAPE2, u_shape)
    tile0 = _paint(_SHAPE2, [(1, (slice(20, 40), slice(10, 14))), (2, (slice(20, 40), slice(40, 60)))])
    segmenter = _LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: tile0, 1: tile1})
    stitched = _stitch(segmenter)
    assert _n_objects(stitched) == 1
    assert np.array_equal(stitched != 0, tile1 != 0)
    assert _n_objects(_stitch(segmenter, overlap_metric="geometric")) == 2


# --- the in-process solve ---

@pytest.mark.parametrize("n_threads", [1, 4])
def test_solve_correspondence_graph_independent_conflicts(n_threads):
    # Two independent conflict components (0, 1, 2) and (3, 4, 5): a chain of two attractive edges whose
    # end nodes repel each other, so the weaker attractive edge is cut. (6, 7) is conflict-free and
    # merged as a whole; 8 is isolated.
    uv = np.array([[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5], [6, 7]], dtype="uint64")
    costs = np.array([3.0, -5.0, 1.0, 1.0, -5.0, 3.0, 2.0])
    labels = stitching._solve_correspondence_graph(9, uv, costs, n_threads=n_threads)
    assert labels[0] == labels[1] != labels[2]
    assert labels[3] != labels[4] == labels[5]
    assert labels[6] == labels[7]
    assert len(np.unique(labels)) == 6
    assert set(np.unique(labels).tolist()) == set(range(6))  # dense labels


# --- dense ids, the size filter and the store-free interface evidence ---

def test_tile_relabeling_and_offsets():
    labels = np.array([[0, 7, 7], [3, 0, 9]], dtype="uint32")
    relabeled, sizes = stitching._relabel_consecutive(labels, with_background=True)
    assert np.array_equal(relabeled, [[0, 2, 2], [1, 0, 3]]) and sizes.tolist() == [1, 2, 1]
    relabeled, sizes = stitching._relabel_consecutive(labels, with_background=False)
    assert np.array_equal(relabeled, [[0, 2, 2], [1, 0, 3]]) and sizes.tolist() == [2, 1, 2, 1]
    # Sparse ids take the sort-based path and give the same result.
    sparse = labels.astype("uint64") * np.uint64(10 ** 12)
    for with_background in (True, False):
        expected = stitching._relabel_consecutive(labels, with_background)
        result = stitching._relabel_consecutive(sparse, with_background)
        assert np.array_equal(result[0], expected[0]) and np.array_equal(result[1], expected[1])

    offsets, total = stitching._compact_offsets([3, 0, 2])
    assert offsets.tolist() == [0, 3, 3] and total == 5
    assert stitching._to_global(np.array([0, 1, 2]), 3, True).tolist() == [0, 4, 5]
    assert stitching._to_global(np.array([0, 1, 2]), 3, False).tolist() == [4, 5, 6]


def test_labeling_is_dense_for_compact_ids_only():
    node_ids = np.array([1, 2, 5], dtype="uint64")
    final_ids = np.array([1, 1, 2], dtype="uint64")
    dense = stitching._make_labeling(node_ids, final_ids, 5, True)
    assert isinstance(dense, np.ndarray) and dense.tolist() == [0, 1, 1, 0, 0, 2]
    sparse = stitching._make_labeling(node_ids * np.uint64(10 ** 12), final_ids, 5 * 10 ** 12, True)
    assert sparse == {0: 0, 10 ** 12: 1, 2 * 10 ** 12: 1, 5 * 10 ** 12: 2}


def test_stitch_block_segmentations_sparse_ids():
    # External tile segmentations with sparse tile-local ids give the same result as compact ones
    # (through the id-mapping fallback of the final relabeling).
    data = _get_data()
    shape, tile_shape, tile_overlap = data.shape, (128, 128), (16, 16)

    class _Blobs:
        def __call__(self, tile, block_id):
            return _segment(tile)

    store = np.zeros(bp.segmentation.block_store_shape(shape, tile_shape, tile_overlap), dtype="uint64")
    blocking = get_blocking(shape, tile_shape)
    for block_id in range(blocking.number_of_blocks):
        outer = blocking.get_block_with_halo(block_id, list(tile_overlap)).outer_block
        labels = _segment(data[tuple(slice(int(b), int(e)) for b, e in zip(outer.begin, outer.end))])
        store[(block_id,) + tuple(slice(0, s) for s in labels.shape)] = labels
    expected = bp.segmentation.stitch_block_segmentations(store, shape, tile_shape, tile_overlap)
    assert np.array_equal(expected, bp.segmentation.stitch_segmentation(data, _segment, tile_shape, tile_overlap))
    sparse = bp.segmentation.stitch_block_segmentations(store * np.uint64(10 ** 9), shape, tile_shape, tile_overlap)
    assert np.array_equal(sparse, expected)


@pytest.mark.parametrize("evidence", ["halo", "interface"])
def test_stitch_segmentation_min_size(evidence):
    data = _get_data()
    kwargs = dict(tile_shape=(128, 128), tile_overlap=(16, 16), evidence=evidence)
    stitched = bp.segmentation.stitch_segmentation(data, _segment, **kwargs)
    filtered = bp.segmentation.stitch_segmentation(data, _segment, min_size=200, **kwargs)
    expected = bp.segmentation.size_filter(stitched, min_size=200)
    assert _n_objects(filtered) < _n_objects(stitched)
    assert int(filtered.max()) == _n_objects(filtered)  # consecutive ids
    assert np.array_equal(filtered != 0, expected != 0)
    assert _same_partition(filtered, expected)


# --- complete_from_halo (the scenarios of PR #28) ---

def _ball_across_tile_border(ndim):
    """A ball in the tiles 0 and 1 of a tiling with tile shape 64; it crosses their border on the last axis."""
    shape, center = ((128, 128), (30, 62)) if ndim == 2 else ((64, 128, 128), (30, 30, 62))
    return sum((g - c) ** 2 for g, c in zip(np.indices(shape), center)) <= 8 ** 2


@pytest.mark.parametrize("ndim", [2, 3])
def test_complete_from_halo_completes_missed_object(ndim):
    data = _ball_across_tile_border(ndim)
    kwargs = dict(tile_shape=(64,) * ndim, tile_overlap=(16,) * ndim)
    # Tile 0 writes only its core, so the ball is cut at the border to tile 1, which misses it.
    cut = np.asarray(bp.segmentation.stitch_segmentation(data, _segment_skip_tile_1, **kwargs))
    assert np.array_equal(cut > 0, data & (np.arange(data.shape[-1]) < 64))
    completed = np.asarray(bp.segmentation.stitch_segmentation(data, _segment_skip_tile_1,
                                                               complete_from_halo=True, **kwargs))
    assert np.array_equal(completed, data.astype("uint64"))


def test_complete_from_halo_keeps_tile_results():
    # Tile 1 segments the ball smaller. It has its own part of the ball, so its core does not change.
    data = _ball_across_tile_border(2)
    stitched = np.asarray(bp.segmentation.stitch_segmentation(data, _segment_erode_tile_1, (64, 64), (16, 16),
                                                              complete_from_halo=True))
    assert _n_objects(stitched) == 1
    assert np.array_equal(stitched[:64, 64:] > 0, binary_erosion(data, iterations=2)[:64, 64:])

    # Tiles that agree give the same result with and without the completion.
    data = _get_data()
    plain = bp.segmentation.stitch_segmentation(data, _segment, (128, 128), (32, 32))
    completed = bp.segmentation.stitch_segmentation(data, _segment, (128, 128), (32, 32), complete_from_halo=True)
    assert np.array_equal(plain, completed)


def test_complete_from_halo_sparse_ids():
    # Sparse tile-local ids of an external block store use the id-mapping fallback of the completion.
    data = _ball_across_tile_border(2)
    shape, tile_shape, tile_overlap = data.shape, (64, 64), (16, 16)
    store = np.zeros(bp.segmentation.block_store_shape(shape, tile_shape, tile_overlap), dtype="uint64")
    blocking = get_blocking(shape, tile_shape)
    for block_id in range(blocking.number_of_blocks):
        outer = blocking.get_block_with_halo(block_id, list(tile_overlap)).outer_block
        labels = _segment_skip_tile_1(data[tuple(slice(int(b), int(e)) for b, e in zip(outer.begin, outer.end))],
                                      block_id)
        store[(block_id,) + tuple(slice(0, s) for s in labels.shape)] = labels
    completed = bp.segmentation.stitch_block_segmentations(store * np.uint64(10 ** 9), shape, tile_shape,
                                                           tile_overlap, complete_from_halo=True)
    assert np.array_equal(completed, data.astype("uint64"))


def test_stitch_tiled_segmentation_min_size():
    data = _get_data(size=512)
    tiled, _ = _make_tiled(data, (256, 256))
    stitched = bp.segmentation.stitch_tiled_segmentation(tiled, (256, 256))
    min_size = int(np.median(np.unique(stitched[stitched != 0], return_counts=True)[1]))
    filtered = bp.segmentation.stitch_tiled_segmentation(tiled, (256, 256), min_size=min_size)
    expected = bp.segmentation.size_filter(stitched, min_size=min_size)
    assert _n_objects(filtered) < _n_objects(stitched)
    assert np.array_equal(filtered != 0, expected != 0)
    assert _same_partition(filtered, expected)


@pytest.mark.parametrize("tile_shape", [(128, 128), (256, 256), (128, 256), (224, 224)])
def test_stitch_segmentation_interface(tile_shape):
    for seed in range(3):
        data = _get_data(seed=seed)
        expected = _segment(data).astype("uint64")
        stitched = bp.segmentation.stitch_segmentation(data, _segment, tile_shape, (32, 32), evidence="interface")
        _check_result(stitched, expected)
        assert int(stitched.max()) == _n_objects(stitched)


def test_stitch_segmentation_interface_3d():
    data = _get_data(size=128, ndim=3)
    expected = _segment(data).astype("uint64")
    stitched = bp.segmentation.stitch_segmentation(data, _segment, (64, 64, 64), (8, 8, 8), evidence="interface")
    _check_result(stitched, expected, rtol=0.1, atol=0.1)


def test_stitch_segmentation_interface_needs_no_block_store(monkeypatch):
    def _no_store(*args, **kwargs):
        raise AssertionError("the interface evidence must not create a block store")

    monkeypatch.setattr(stitching, "_make_block_store", _no_store)
    shape, tile_shape, halo = (64, 64, 64), (32, 32, 32), (8, 8, 8)
    truth = _paint(shape, [(1, (slice(20, 44), slice(20, 44), slice(20, 44))),
                           (2, (slice(4, 16), slice(4, 16), slice(4, 16)))])
    segmenter = _LookupSegmenter(shape, tile_shape, halo, {b: truth for b in range(8)})
    stitched, pre = _stitch(segmenter, evidence="interface", return_before_stitching=True)
    assert _n_objects(stitched) == 2
    assert np.array_equal(stitched != 0, truth != 0)
    # The pre-stitch ids are unique per tile core: object 1 spans all 8 tiles, object 2 only one.
    assert _n_objects(pre) == int(pre.max()) == 9


def test_stitch_segmentation_interface_no_background():
    tile0 = _paint(_SHAPE2, [(0, (slice(0, 28), slice(None))), (1, (slice(28, 64), slice(None)))])
    tile1 = _paint(_SHAPE2, [(5, (slice(0, 28), slice(None))), (7, (slice(28, 64), slice(None)))])
    stitched = _stitch(_LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: tile0, 1: tile1}), with_background=False,
                       evidence="interface")
    # Tile 0's core holds both objects, tile 1's core only the lower one, which continues tile 0's.
    assert not (stitched == 0).any()
    assert _n_objects(stitched) == 2
    assert stitched[10, 0] != stitched[30, 0] == stitched[50, 0]


def test_stitch_segmentation_interface_touching_objects_stay_separate():
    # Two objects that abut exactly at the seam are in full contact; no face rule can separate them.
    # A thin strip left by two misaligned boundaries, in contrast, is rejected.
    tile0 = _paint(_SHAPE2, [(1, (slice(10, 32), slice(4, 60)))])
    tile1 = _paint(_SHAPE2, [(1, (slice(32, 54), slice(4, 6))), (2, (slice(32, 54), slice(40, 60)))])
    # Tile 1's object 1 (2 pixels wide) touches tile 0's object over its whole width: merged ("max").
    stitched = _stitch(_LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: tile0, 1: tile1}), evidence="interface")
    assert _n_objects(stitched) == 1
    # A strip: tile 1's object 2 touches only 2 of its 20 pixels of tile 0's (narrow) object.
    tile0 = _paint(_SHAPE2, [(1, (slice(10, 32), slice(20, 42)))])
    stitched = _stitch(_LookupSegmenter(_SHAPE2, _TILE2, _HALO2, {0: tile0, 1: tile1}), evidence="interface")
    assert _n_objects(stitched) == 3
    assert stitched[20, 30] != stitched[40, 50]


# --- the overlap table ---

def test_overlap_table_tiled(zarr_factory, tmp_path, monkeypatch):
    data = _get_data(size=512)
    tile_shape = (256, 256)
    tiled, _ = _make_tiled(data, tile_shape)
    expected = bp.segmentation.stitch_tiled_segmentation(tiled, tile_shape)
    zin = zarr_factory(tiled, chunks=tile_shape)
    table_path = str(tmp_path / "overlaps")
    stitched = bp.segmentation.stitch_tiled_segmentation(zin, tile_shape, overlap_table=table_path, num_workers=2)
    assert np.array_equal(stitched, expected)
    table = TableDataset.open(table_path)
    assert table.complete and table.row_count > 0
    assert table.schema.equals(stitching.OVERLAP_SCHEMA)

    # A second call reuses the complete table (no overlap is counted), also with other parameters.
    def _no_counting(*args, **kwargs):
        raise AssertionError("the overlaps must not be counted again")

    monkeypatch.setattr(stitching, "_face_overlap_rows", _no_counting)
    assert np.array_equal(bp.segmentation.stitch_tiled_segmentation(zin, tile_shape, overlap_table=table_path),
                          expected)
    unstitched = bp.segmentation.stitch_tiled_segmentation(zin, tile_shape, overlap_table=table_path,
                                                           min_overlap=10 ** 6)
    assert _n_objects(unstitched) == _n_objects(tiled) > _n_objects(expected)
    # An in-memory input has no identity, and an in-place run overwrites its input: no reuse.
    with pytest.raises(ValueError, match="already exists"):
        bp.segmentation.stitch_tiled_segmentation(tiled, tile_shape, overlap_table=table_path)
    with pytest.raises(ValueError, match="already exists"):
        bp.segmentation.stitch_tiled_segmentation(zin, tile_shape, output=zin, overlap_table=table_path)


def test_overlap_table_block_store(zarr_factory, tmp_path, monkeypatch):
    data = _get_data()
    shape, tile_shape, tile_overlap = data.shape, (128, 128), (16, 16)
    expected = bp.segmentation.stitch_segmentation(data, _segment, tile_shape, tile_overlap)

    store = np.zeros(bp.segmentation.block_store_shape(shape, tile_shape, tile_overlap), dtype="uint32")
    blocking = get_blocking(shape, tile_shape)
    for block_id in range(blocking.number_of_blocks):
        outer = blocking.get_block_with_halo(block_id, list(tile_overlap)).outer_block
        labels = _segment(data[tuple(slice(int(b), int(e)) for b, e in zip(outer.begin, outer.end))])
        store[(block_id,) + tuple(slice(0, s) for s in labels.shape)] = labels
    zstore = zarr_factory(store, chunks=(1,) + store.shape[1:])
    table_path = str(tmp_path / "overlaps")
    stitched = bp.segmentation.stitch_block_segmentations(zstore, shape, tile_shape, tile_overlap,
                                                          overlap_table=table_path)
    assert np.array_equal(stitched, expected)

    monkeypatch.setattr(stitching, "_face_overlap_rows", None)  # counting again would fail
    stitched = bp.segmentation.stitch_block_segmentations(zstore, shape, tile_shape, tile_overlap,
                                                          overlap_table=table_path, min_size=200)
    assert _same_partition(stitched, bp.segmentation.size_filter(expected, min_size=200))


@pytest.mark.parametrize("evidence", ["halo", "interface"])
def test_overlap_table_stitch_segmentation(evidence, tmp_path):
    data = _get_data()
    kwargs = dict(tile_shape=(128, 128), tile_overlap=(16, 16), evidence=evidence)
    expected = bp.segmentation.stitch_segmentation(data, _segment, **kwargs)
    table_path = str(tmp_path / "overlaps")
    stitched = bp.segmentation.stitch_segmentation(data, _segment, overlap_table=table_path, **kwargs)
    assert np.array_equal(stitched, expected)
    assert TableDataset.open(table_path).row_count > 0
    # The tile segmentations are recomputed by every call, so the table path must be new.
    with pytest.raises(ValueError, match="already exists"):
        bp.segmentation.stitch_segmentation(data, _segment, overlap_table=table_path, **kwargs)


# --- local / subprocess parity (the headline correctness guarantee) ---

@pytest.mark.parametrize("job_type,num_workers,tasks_per_worker", [
    ("local", 1, 1), ("local", 4, 1), ("subprocess", 3, 1), ("subprocess", 2, 3),
])
def test_stitch_segmentation_parity(job_type, num_workers, tasks_per_worker, zarr_factory):
    data = _get_data()
    local = bp.segmentation.stitch_segmentation(data, _segment, (128, 128), (32, 32))

    zin = zarr_factory(data.astype("uint8"), chunks=(128, 128))
    zout = zarr_factory(shape=data.shape, chunks=(128, 128), dtype="uint64", fill=0)
    bp.segmentation.stitch_segmentation(
        zin, _segment, (128, 128), (32, 32), output=zout, job_type=job_type, num_workers=num_workers,
        job_config=RunnerConfig(tasks_per_worker=tasks_per_worker),
    )
    assert np.array_equal(np.asarray(local), zout[:])


@pytest.mark.parametrize("job_type,num_workers", [("local", 4), ("subprocess", 3)])
def test_stitch_segmentation_interface_parity(job_type, num_workers, zarr_factory, tmp_path):
    data = _get_data()
    local = bp.segmentation.stitch_segmentation(data, _segment, (128, 128), (32, 32), evidence="interface",
                                                min_size=50)

    zin = zarr_factory(data.astype("uint8"), chunks=(128, 128))
    zout = zarr_factory(shape=data.shape, chunks=(128, 128), dtype="uint64", fill=0)
    bp.segmentation.stitch_segmentation(
        zin, _segment, (128, 128), (32, 32), output=zout, evidence="interface", min_size=50, job_type=job_type,
        num_workers=num_workers, job_config=RunnerConfig(tmp_root=str(tmp_path)),
    )
    assert np.array_equal(np.asarray(local), zout[:])
    # Nothing is left behind: no block store, and the temporary overlap table and labeling are removed.
    assert not [name for name in os.listdir(tmp_path) if name.startswith("bioimage_py_")]


def test_complete_from_halo_parity(zarr_factory, tmp_path):
    data = _ball_across_tile_border(2)
    local = bp.segmentation.stitch_segmentation(data, _segment_skip_tile_1, (64, 64), (16, 16),
                                                complete_from_halo=True)

    zin = zarr_factory(data.astype("uint8"), chunks=(64, 64))
    zout = zarr_factory(shape=data.shape, chunks=(64, 64), dtype="uint64", fill=0)
    bp.segmentation.stitch_segmentation(
        zin, _segment_skip_tile_1, (64, 64), (16, 16), output=zout, job_type="subprocess", num_workers=3,
        complete_from_halo=True, job_config=RunnerConfig(tmp_root=str(tmp_path)),
    )
    assert np.array_equal(np.asarray(local), zout[:])
    assert not [name for name in os.listdir(tmp_path) if name.startswith("bioimage_py_")]


def test_distributed_temporaries_are_removed(zarr_factory, tmp_path):
    data = _get_data()
    zin = zarr_factory(data.astype("uint8"), chunks=(128, 128))
    zout = zarr_factory(shape=data.shape, chunks=(128, 128), dtype="uint64", fill=0)
    bp.segmentation.stitch_segmentation(zin, _segment, (128, 128), (32, 32), output=zout, job_type="subprocess",
                                        num_workers=2, job_config=RunnerConfig(tmp_root=str(tmp_path)))
    # The block store, the temporary overlap table and the persisted labeling are removed on success.
    assert not [name for name in os.listdir(tmp_path) if name.startswith("bioimage_py_")]


@pytest.mark.parametrize("job_type,num_workers", [("local", 4), ("subprocess", 3)])
def test_stitch_tiled_segmentation_parity(job_type, num_workers, zarr_factory):
    data = _get_data(size=512)
    tile_shape = (256, 256)
    tiled, _ = _make_tiled(data, tile_shape)
    local = bp.segmentation.stitch_tiled_segmentation(tiled, tile_shape)

    zin = zarr_factory(tiled, chunks=tile_shape)
    zout = zarr_factory(shape=data.shape, chunks=tile_shape, dtype="uint64", fill=0)
    bp.segmentation.stitch_tiled_segmentation(
        zin, tile_shape, output=zout, job_type=job_type, num_workers=num_workers,
    )
    assert np.array_equal(np.asarray(local), zout[:])


# --- multicut solver unit test ---

def test_multicut_decomposition_merges_attractive_edge():
    # Four superpixels in a 2x2 grid; force the (1, 2) edge to be strongly attractive.
    seg = np.array([[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]], dtype="uint32")
    rag = bic.graph.region_adjacency_graph(seg)
    disaffinities = np.full(rag.number_of_edges, 0.9, dtype="float32")
    disaffinities[rag.find_edges(np.array([[1, 2]], dtype="uint64"))] = 0.0
    costs = bp.segmentation.compute_edge_costs(disaffinities, beta=0.5)
    node_labels = np.asarray(bp.segmentation.multicut_decomposition(rag, costs))
    assert node_labels[1] == node_labels[2]
    assert node_labels[1] != node_labels[4]
