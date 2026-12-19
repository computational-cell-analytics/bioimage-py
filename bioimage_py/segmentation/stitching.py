"""Stitch a tile-wise over-segmentation into a globally consistent one (multicut over tile overlaps).

When a large image is segmented tile by tile, the same physical object gets a different id in each
tile it spans. The functions here reconcile the tiles by measuring how strongly the tile-local objects
overlap where two tiles describe the same (or abutting) voxels, and by solving a multicut (see
:mod:`bioimage_py.segmentation.multicut`) over the resulting *instance-correspondence graph* -- one
node per tile-local object, one edge per measured correspondence -- to decide which objects are one
and the same.

- `stitch_segmentation` runs a user segmentation function tile-wise (each tile read with a halo) and
  stitches the results. With ``evidence="halo"`` the halo region -- segmented by a tile but by default
  not written into the result -- is where the two neighbouring predictions of the *same* voxels are
  compared (``complete_from_halo`` also uses it to complete objects that a tile did not segment); with
  ``evidence="interface"`` only the tile cores are kept and the objects are compared by their contact
  across the tile interfaces, which needs no temporary store of the haloed tiles.
- `stitch_block_segmentations` stitches haloed tile segmentations that were produced externally and
  written into a *block store* (one slot per tile, see `block_store_shape`), e.g. by a pool of
  persistent GPU workers. It is the second half of `stitch_segmentation` with ``evidence="halo"``.
- `stitch_tiled_segmentation` stitches an already-tiled segmentation (unique ids per tile, tiles
  non-overlapping) by measuring the overlap of objects *touching* across tile interfaces.

Compared to elf's stitcher, correspondences are used directly as graph edges (two objects that agree
in the halo are merged even if their written cores do not touch at the tile boundary), the overlap
confidence is support-aware (``overlap_metric``, ``min_overlap``), and *competing* correspondences --
two objects of one tile that both match the same object of the neighbouring tile -- can be represented
by soft repulsive edges (``competition_disaffinity``, off by default).

The per-voxel phases (tile segmentation, core assembly, overlap counting, the final relabeling) run
through the `bioimage_py` runner and scale across the ``local`` / ``subprocess`` / ``slurm`` backends.
Only the compact correspondence graph -- O(number of tile-local objects), not O(voxels) -- is built and
solved in the orchestrating process. The tile-local ids are made globally unique with *compact*
per-tile offsets (the cumulative number of ids of the preceding tiles), so the solved node labeling is
a dense 1D array that the canonical node-label writer :func:`bioimage_py.segmentation.relabel` applies
with ``numpy.take``. The measured correspondences can be kept as a Parquet table (``overlap_table``),
and objects below ``min_size`` can be removed with the same final write.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import bioimage_cpp as bic
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..progress import ProgressLike
from ..runner import get_runner
from ..runner.base import Runner
from ..runner.config import RunnerConfig
from ..runner.reducer import _resolve_reduction_batch_size
from ..sources import Source, SourceLike, SourceSpec, as_source, capture_source, from_spec, resolve_source
from ..stats.unique import unique
from ..tables import TableDataset
from ..util import (BlockDescriptor, ComputeFn, full_roi, get_blocking, is_inmemory_numpy, same_array,
                    to_roi)
from .multicut import compute_edge_costs, multicut_decomposition
from .relabel import _make_cleanup, _persist_labeling, relabel

__all__ = ["block_store_shape", "stitch_block_segmentations", "stitch_segmentation",
           "stitch_tiled_segmentation"]

#: The supported overlap metrics (see the ``overlap_metric`` argument of `stitch_segmentation`).
OVERLAP_METRICS = ("geometric", "iou", "dice", "min", "max")

#: The kinds of evidence `stitch_segmentation` can measure the correspondences on.
EVIDENCE = ("halo", "interface")


# Column layout of the per-face correspondence rows returned by the overlap stages (all uint64): the two
# ids, their overlap count, their sizes within the face, the face axis and the two tile ids the labels
# belong to. The ids are tile-local when the rows are measured (the offsets are added in the
# orchestrator, see `_globalize_rows`); `stitch_tiled_segmentation` measures global ids.
_LABEL_A, _LABEL_B, _COUNT, _SIZE_A, _SIZE_B, _AXIS, _BLOCK_A, _BLOCK_B = range(8)
_N_COLUMNS = 8
_OVERLAP_COLUMNS = ("label_a", "label_b", "count", "size_a", "size_b", "axis", "block_a", "block_b")
#: The schema of the overlap table (see the ``overlap_table`` argument of `stitch_segmentation`).
OVERLAP_SCHEMA = pa.schema([pa.field(name, pa.uint64(), nullable=False) for name in _OVERLAP_COLUMNS])

# A label image whose largest id is at most `_COMPACT_FACTOR * size + _COMPACT_MIN` is counted / relabeled
# with a lookup table over its id range (O(size)); otherwise by sorting.
_COMPACT_FACTOR, _COMPACT_MIN = 4, 2 ** 16
# The node labeling is a dense array over the global id range when that range is at most
# `_DENSE_LABELING_FACTOR * number_of_nodes + _DENSE_LABELING_MIN` long, otherwise a dict (sparse ids).
_DENSE_LABELING_FACTOR, _DENSE_LABELING_MIN = 8, 2 ** 20


# ---------------------------------------------------------------------------------------------
# Tile-local label images: validation, counting, consecutive relabeling and the compact id offsets.
# ---------------------------------------------------------------------------------------------

def _validate_tile_labels(labels: np.ndarray, expected_shape: Tuple[int, ...], what: str) -> None:
    """Validate a tile-local label image: shape, integer dtype and non-negative ids."""
    if tuple(labels.shape) != tuple(expected_shape):
        raise ValueError(f"{what} has shape {tuple(labels.shape)}, expected the haloed tile shape "
                         f"{tuple(expected_shape)}.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{what} must be an integer label image, got dtype {labels.dtype}.")
    if labels.size and np.issubdtype(labels.dtype, np.signedinteger) and int(labels.min()) < 0:
        raise ValueError(f"{what} has negative ids; tile-local ids must be non-negative.")


def _is_compact(labels: np.ndarray) -> bool:
    """Whether the id range of a (non-empty, non-negative) label image is small enough for a lookup table."""
    return int(labels.max()) <= _COMPACT_FACTOR * labels.size + _COMPACT_MIN


def _label_counts(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The sorted ids of a non-negative label image and their voxel counts (both uint64)."""
    flat = labels.reshape(-1)
    if flat.size == 0:
        return np.zeros((0,), dtype="uint64"), np.zeros((0,), dtype="uint64")
    if _is_compact(flat):
        counts = np.bincount(flat.astype(np.intp, copy=False))
        ids = np.flatnonzero(counts)
        return ids.astype("uint64"), counts[ids].astype("uint64")
    ids, counts = np.unique(flat, return_counts=True)
    return ids.astype("uint64"), counts.astype("uint64")


def _object_counts(labels: np.ndarray, with_background: bool) -> Tuple[np.ndarray, np.ndarray]:
    """The object ids of a label image and their sizes (as `_label_counts`, without the background 0)."""
    ids, counts = _label_counts(labels)
    if with_background and len(ids) and ids[0] == 0:
        ids, counts = ids[1:], counts[1:]
    return ids, counts


def _relabel_consecutive(labels: np.ndarray, with_background: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Relabel a tile-local label image consecutively; returns ``(labels, object sizes)``.

    With background the objects get the ids ``1 .. n`` (0 stays 0), without the ids ``0 .. n - 1``; the
    order of the ids is kept. The sizes (uint64, one per object, in id order) give ``n``.
    """
    ids, sizes = _object_counts(labels, with_background)
    first = 1 if with_background else 0
    if len(ids) == 0:
        return np.zeros(labels.shape, dtype="uint64"), sizes
    new_ids = np.arange(first, first + len(ids), dtype="uint64")
    if _is_compact(labels):
        lookup = np.zeros(int(ids[-1]) + 1, dtype="uint64")
        lookup[ids.astype(np.intp)] = new_ids
        return lookup[labels], sizes
    relabeled = new_ids[np.searchsorted(ids, labels.astype("uint64", copy=False)).clip(max=len(ids) - 1)]
    if with_background:
        relabeled[labels == 0] = 0
    return relabeled, sizes


def _id_range(labels: np.ndarray, with_background: bool) -> int:
    """The number of id slots a tile-local label image needs: its largest id (plus 1 without background)."""
    if labels.size == 0:
        return 0
    return int(labels.max()) + (0 if with_background else 1)


def _compact_offsets(id_ranges: Sequence[int]) -> Tuple[np.ndarray, int]:
    """The per-tile id offsets (the cumulative id ranges of the preceding tiles) and the total id count.

    With the offsets the tile-local id ``l`` of tile ``t`` becomes the global id ``offsets[t] + l`` (with
    background; 0 stays 0) or ``offsets[t] + l + 1`` (without, so that no object has id 0): the global
    ids are ``1 .. total``, and dense when the tile-local ids are consecutive.
    """
    total = 0
    offsets = []
    for id_range in id_ranges:
        offsets.append(total)
        total += int(id_range)
    if total >= int(np.iinfo(np.uint64).max):
        raise ValueError("Label id overflow: the total number of tile-local ids exceeds uint64.")
    return np.asarray(offsets, dtype="uint64"), total


def _to_global(labels: np.ndarray, offset: int, with_background: bool) -> np.ndarray:
    """Return tile-local ``labels`` as global uint64 ids (see `_compact_offsets`)."""
    labels = labels.astype("uint64", copy=True)
    if with_background:
        if offset:
            labels[labels != 0] += np.uint64(offset)
    else:
        labels += np.uint64(offset + 1)
    return labels


def _block_id(blocking: "bic.utils.Blocking", begin: Sequence[int]) -> int:
    """The id of the tile that starts at ``begin``."""
    return int(blocking.coordinates_to_block_id([int(c) for c in begin]))


# ---------------------------------------------------------------------------------------------
# Overlap counting: the shared face kernel and the per-tile row functions.
# ---------------------------------------------------------------------------------------------

def _group_sums(keys: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Per-element sum of ``values`` over all elements sharing the element's key."""
    _, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros(int(inverse.max()) + 1, dtype="uint64")
    np.add.at(sums, inverse, values)
    return sums[inverse]


def _face_overlap_rows(face_a: np.ndarray, face_b: np.ndarray, axis: int, block_a: int, block_b: int,
                       with_background: bool) -> Optional[np.ndarray]:
    """Return the ``(K, 8)`` uint64 correspondence rows of one face (see the column layout above).

    The sizes are the label sizes within the face: both faces cover the same voxels, so a label's size
    is the sum of its overlap counts over *all* partners (background included, hence computed before
    the background rows are dropped). Returns ``None`` when there is no (foreground) overlap.
    """
    face_a = np.ascontiguousarray(face_a, dtype="uint64")
    face_b = np.ascontiguousarray(face_b, dtype="uint64")
    table = bic.utils.segmentation_overlap(face_a, face_b).overlap_table()
    if table.shape[0] == 0:
        return None
    label_a = np.asarray(table["label_a"], dtype="uint64")
    label_b = np.asarray(table["label_b"], dtype="uint64")
    count = np.asarray(table["count"], dtype="uint64")
    size_a = _group_sums(label_a, count)
    size_b = _group_sums(label_b, count)
    if with_background:
        keep = (label_a != 0) & (label_b != 0)
        if not keep.any():
            return None
        label_a, label_b, count, size_a, size_b = (x[keep] for x in (label_a, label_b, count, size_a, size_b))
    rows = np.empty((len(label_a), _N_COLUMNS), dtype="uint64")
    rows[:, _LABEL_A] = label_a
    rows[:, _LABEL_B] = label_b
    rows[:, _COUNT] = count
    rows[:, _SIZE_A] = size_a
    rows[:, _SIZE_B] = size_b
    rows[:, _AXIS] = axis
    rows[:, _BLOCK_A] = block_a
    rows[:, _BLOCK_B] = block_b
    return rows


# A per-tile row function: ``tile id -> (K, 8) rows or None``. It is cloudpickled for the distributed
# backends, so it captures the compared source as a handle (see `capture_source`).
RowsFn = Callable[[int], Optional[np.ndarray]]


def _make_interface_rows(shape: Tuple[int, ...], tile_shape: Tuple[int, ...], width: int, with_background: bool,
                         seg_handle: Union[Source, SourceSpec]) -> RowsFn:
    """Build the row function over abutting interface slabs of a tiled label image (``width`` voxels thick)."""
    ndim = len(shape)

    def _rows(block_id: int) -> Optional[np.ndarray]:
        seg = resolve_source(seg_handle)
        blocking = get_blocking(shape, tile_shape)
        block = blocking.get_block(int(block_id))
        beg = [int(b) for b in block.begin]
        end = [int(e) for e in block.end]
        rows: List[np.ndarray] = []
        for axis in range(ndim):
            ngb_id = blocking.get_neighbor_id(int(block_id), axis, True)
            if ngb_id == -1:
                continue
            # This tile's first `width` slab along the axis (clipped to the tile) and the lower
            # neighbour's abutting slab of the same width just below it; the full tile on the other axes.
            w = min(int(width), end[axis] - beg[axis])
            this_roi = tuple(slice(beg[d], beg[d] + w) if d == axis else slice(beg[d], end[d])
                             for d in range(ndim))
            ngb_roi = tuple(slice(beg[d] - w, beg[d]) if d == axis else slice(beg[d], end[d])
                            for d in range(ndim))
            r = _face_overlap_rows(seg[this_roi], seg[ngb_roi], axis, int(block_id), int(ngb_id), with_background)
            if r is not None:
                rows.append(r)
        return np.concatenate(rows, axis=0) if rows else None

    return _rows


def _make_store_rows(shape: Tuple[int, ...], tile_shape: Tuple[int, ...], tile_overlap: Tuple[int, ...],
                     with_background: bool, store_handle: Union[Source, SourceSpec]) -> RowsFn:
    """Build the row function over haloed tiles (reads the shared halo faces from the block store)."""
    ndim = len(shape)
    halo = [int(h) for h in tile_overlap]

    def _rows(block_id: int) -> Optional[np.ndarray]:
        store = resolve_source(store_handle)
        blocking = get_blocking(shape, tile_shape)
        block_id = int(block_id)
        rows: List[np.ndarray] = []
        for axis in range(ndim):
            ngb_id = blocking.get_neighbor_id(block_id, axis, True)
            if ngb_id == -1:
                continue
            # The region both haloed tiles segmented, in each tile's local (store slot) coordinates.
            overlaps = blocking.get_local_overlaps(block_id, ngb_id, halo)
            if overlaps is None:  # no shared region: zero overlap along this axis
                continue
            begin_a, end_a, begin_b, end_b = overlaps
            face_a = store[(block_id,) + tuple(slice(int(b), int(e)) for b, e in zip(begin_a, end_a))]
            face_b = store[(int(ngb_id),) + tuple(slice(int(b), int(e)) for b, e in zip(begin_b, end_b))]
            if face_a.shape != face_b.shape:
                raise RuntimeError(f"Internal error: mismatching face shapes {face_a.shape} / {face_b.shape} "
                                   f"for tiles {block_id} / {ngb_id}.")
            r = _face_overlap_rows(face_a, face_b, axis, block_id, int(ngb_id), with_background)
            if r is not None:
                rows.append(r)
        return np.concatenate(rows, axis=0) if rows else None

    return _rows


def _collect_rows(results: Optional[Sequence[Optional[np.ndarray]]]) -> np.ndarray:
    """Concatenate per-tile correspondence rows into one ``(K, 8)`` uint64 array."""
    rows = [r for r in (results or []) if r is not None and len(r)]
    if not rows:
        return np.zeros((0, _N_COLUMNS), dtype="uint64")
    return np.concatenate(rows, axis=0)


def _globalize_rows(rows: np.ndarray, offsets: np.ndarray, with_background: bool) -> np.ndarray:
    """Turn the tile-local ids of correspondence rows into global ids (see `_compact_offsets`)."""
    if len(rows) == 0:
        return rows
    shift = np.uint64(0 if with_background else 1)
    rows = rows.copy()
    rows[:, _LABEL_A] += offsets[rows[:, _BLOCK_A].astype(np.intp)] + shift
    rows[:, _LABEL_B] += offsets[rows[:, _BLOCK_B].astype(np.intp)] + shift
    return rows


# ---------------------------------------------------------------------------------------------
# The overlap table: a durable Parquet sink for the correspondence rows.
# ---------------------------------------------------------------------------------------------

def _make_overlap_batch(rows_fn: RowsFn) -> Callable[[Any, Any], None]:
    """Build the batch function that writes the rows of a batch of tiles as one table part."""

    def _batch(batch: Any, writer: Any) -> None:
        rows = _collect_rows([rows_fn(int(block_id)) for block_id in batch])
        columns = {name: np.ascontiguousarray(rows[:, i]) for i, name in enumerate(_OVERLAP_COLUMNS)}
        writer.write(pa.table(columns, schema=OVERLAP_SCHEMA))

    return _batch


def _read_overlap_table(dataset: TableDataset, min_overlap: int) -> np.ndarray:
    """Read the overlap table part by part into ``(K, 8)`` rows, dropping rows below ``min_overlap``."""
    parts: List[np.ndarray] = []
    for part in dataset.iter_parts():
        if part.row_count == 0:
            continue
        table = pq.read_table(part.path, columns=list(_OVERLAP_COLUMNS))
        rows = np.stack([np.asarray(table.column(name).to_numpy()) for name in _OVERLAP_COLUMNS], axis=1)
        parts.append(rows[rows[:, _COUNT] >= np.uint64(int(min_overlap))])
    return _collect_rows(parts).astype("uint64", copy=False)


def _overlap_identity(source: Source) -> Tuple[Dict[str, Any], bool]:
    """The identity of the label source the overlaps are measured on, and whether it is reopenable."""
    from ..morphology._table_utils import source_identity

    try:
        return source_identity(source.to_spec(), source), True
    except ValueError:  # an in-memory array has no identity beyond its layout
        return {"kind": "memory", "shape": [int(s) for s in source.shape],
                "dtype": np.dtype(source.dtype).str}, False


def _count_overlaps(runner: Runner, rows_fn: RowsFn, n_tiles: int, source: Source, parameters: Mapping[str, Any],
                    *, overlap_table: Optional[Union[str, os.PathLike]], reusable: bool, min_overlap: int,
                    num_workers: int, job_type: str, progress: ProgressLike) -> np.ndarray:
    """Run the overlap stage over all tiles and return the ``(K, 8)`` correspondence rows.

    Without ``overlap_table`` a local run collects the rows in memory. Otherwise they are written to a
    Parquet table dataset, one part per batch of tiles: at ``overlap_table`` if given (kept), else -- for
    the distributed backends -- in a temporary folder under the runner temp root (removed on success).
    A complete table at ``overlap_table`` with an identical definition is reused if ``reusable`` and the
    measured source is reopenable; otherwise the path must be new.
    """
    if overlap_table is None and job_type == "local":
        results = runner.map(rows_fn, n_tiles, num_workers=num_workers, has_return_val=True,
                             name="stitch-overlaps", progress=progress)
        return _collect_rows(results)

    identity, reopenable = _overlap_identity(source)
    tmp_dir: Optional[str] = None
    if overlap_table is None:
        tmp_dir = tempfile.mkdtemp(prefix="bioimage_py_stitch_overlaps_", dir=runner.config.tmp_root)
        path = os.path.join(tmp_dir, "overlaps")
    else:
        path = os.path.abspath(os.fspath(overlap_table))
        if not (reusable and reopenable) and os.path.isdir(path) and os.listdir(path):
            raise ValueError(
                f"overlap_table {path!r} already exists. The labels the overlaps are measured on are "
                "recomputed, overwritten or held in memory by this call, so an existing table cannot be "
                "reused; pass a new path."
            )
    batch_size = _resolve_reduction_batch_size(None, n_tiles)
    dataset = TableDataset.create(
        path, schema=OVERLAP_SCHEMA, schema_version=1, operation="stitch-overlaps", operation_version="1",
        input_identities={"labels": identity}, parameters={**parameters, "tiles_per_batch": batch_size},
    )
    try:
        dataset = runner.map_batches(_make_overlap_batch(rows_fn), n_items=n_tiles, batch_size=batch_size,
                                     num_workers=num_workers, name="stitch-overlaps", result_sink=dataset,
                                     progress=progress)
        rows = _read_overlap_table(dataset, min_overlap)
    except BaseException as err:
        if tmp_dir is not None:
            err.add_note(f"The temporary overlap table of this run is preserved at {path}.")
        raise
    if tmp_dir is not None:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return rows


# ---------------------------------------------------------------------------------------------
# Per-block compute functions (the stages that read or write voxels through the runner).
# ---------------------------------------------------------------------------------------------

def _segment_tile(block: BlockDescriptor, seg_func: Callable, input_: Source, block_id: int, ndim: int,
                  in_ndim: int) -> np.ndarray:
    """Run the segmentation function on a haloed tile and validate its result."""
    outer_roi = to_roi(block.outer_block)
    if in_ndim > ndim:  # the input carries trailing channel axes beyond the spatial shape
        outer_roi = outer_roi + tuple(slice(None) for _ in range(in_ndim - ndim))
    tile_seg = np.asarray(seg_func(input_[outer_roi], block_id))
    _validate_tile_labels(tile_seg, tuple(int(s) for s in block.outer_block.shape),
                          f"The segmentation of tile {block_id}")
    return tile_seg


def _make_segment(shape: Tuple[int, ...], tile_shape: Tuple[int, ...], seg_func: Callable, with_background: bool,
                  store_handle: Union[Source, SourceSpec], input_handle: Union[Source, SourceSpec], ndim: int,
                  in_ndim: int) -> ComputeFn:
    """Build the tile-segmentation stage of the halo evidence: segment each haloed tile into its store slot.

    The tile-local ids are relabeled consecutively, so the global id range stays dense; the stage
    returns the tile's id range.
    """

    def _compute(block: BlockDescriptor, inputs: Sequence[Source], outputs: Sequence[Source],
                 mask: Optional[Source]) -> int:
        store = resolve_source(store_handle)
        block_id = _block_id(get_blocking(shape, tile_shape), block.inner_block.begin)
        tile_seg = _segment_tile(block, seg_func, resolve_source(input_handle), block_id, ndim, in_ndim)
        tile_seg, sizes = _relabel_consecutive(tile_seg, with_background)
        # Persist the haloed tile (tile-local ids) at the leading corner of its store slot.
        store[(block_id,) + tuple(slice(0, s) for s in tile_seg.shape)] = tile_seg.astype(store.dtype, copy=False)
        return len(sizes)

    return _compute


def _make_segment_core(shape: Tuple[int, ...], tile_shape: Tuple[int, ...], seg_func: Callable,
                       with_background: bool, input_handle: Union[Source, SourceSpec], ndim: int,
                       in_ndim: int) -> ComputeFn:
    """Build the tile-segmentation stage of the interface evidence: segment the haloed tile, keep its core.

    The core is written into the output with consecutive tile-local ids (the offsets are only known
    once all tiles are counted); the stage returns the sizes of the core's objects, in id order.
    """

    def _compute(block: BlockDescriptor, inputs: Sequence[Source], outputs: Sequence[Source],
                 mask: Optional[Source]) -> np.ndarray:
        block_id = _block_id(get_blocking(shape, tile_shape), block.inner_block.begin)
        tile_seg = _segment_tile(block, seg_func, resolve_source(input_handle), block_id, ndim, in_ndim)
        core, sizes = _relabel_consecutive(tile_seg[to_roi(block.inner_block_local)], with_background)
        outputs[0][to_roi(block.inner_block)] = core
        return sizes

    return _compute


def _make_count(shape: Tuple[int, ...], tile_shape: Tuple[int, ...], with_background: bool,
                store_handle: Union[Source, SourceSpec]) -> ComputeFn:
    """Build the counting stage over an external block store: validate each slot, return its id range."""

    def _compute(block: BlockDescriptor, inputs: Sequence[Source], outputs: Sequence[Source],
                 mask: Optional[Source]) -> int:
        store = resolve_source(store_handle)
        block_id = _block_id(get_blocking(shape, tile_shape), block.inner_block.begin)
        outer_shape = tuple(int(s) for s in block.outer_block.shape)
        tile_seg = np.asarray(store[(block_id,) + tuple(slice(0, s) for s in outer_shape)])
        _validate_tile_labels(tile_seg, outer_shape, f"block_store slot {block_id}")
        return _id_range(tile_seg, with_background)

    return _compute


def _make_assemble(shape: Tuple[int, ...], tile_shape: Tuple[int, ...], offsets: np.ndarray,
                   with_background: bool, store_handle: Union[Source, SourceSpec]) -> ComputeFn:
    """Build the core-assembly stage: write a tile's core with global ids, return the core's ids and sizes."""

    def _compute(block: BlockDescriptor, inputs: Sequence[Source], outputs: Sequence[Source],
                 mask: Optional[Source]) -> Optional[np.ndarray]:
        store = resolve_source(store_handle)
        block_id = _block_id(get_blocking(shape, tile_shape), block.inner_block.begin)
        offset = int(offsets[block_id])

        outer_shape = tuple(int(s) for s in block.outer_block.shape)
        tile_seg = np.asarray(store[(block_id,) + tuple(slice(0, s) for s in outer_shape)])
        core = tile_seg[to_roi(block.inner_block_local)]
        outputs[0][to_roi(block.inner_block)] = _to_global(core, offset, with_background)
        # The ids that contribute to the output (i.e. the graph nodes); halo-only ids are not nodes.
        ids, sizes = _object_counts(core, with_background)
        if len(ids) == 0:
            return None
        return np.stack([ids + np.uint64(offset + (0 if with_background else 1)), sizes])

    return _compute


def _make_labeling_loader(labeling: Optional[np.ndarray], spec: Optional[SourceSpec]) -> Callable[[], np.ndarray]:
    """Build the loader of a dense labeling: the array itself, or the array read once per worker from ``spec``."""
    cache: Dict[str, np.ndarray] = {}

    def _labeling() -> np.ndarray:
        labels = cache.get("labeling")
        if labels is None:
            labels = labeling if labeling is not None else np.asarray(from_spec(spec)[full_roi(1)])
            cache["labeling"] = labels
        return labels

    return _labeling


def _make_offset_write(shape: Tuple[int, ...], tile_shape: Tuple[int, ...], offsets: np.ndarray,
                       with_background: bool, labeling: Optional[np.ndarray],
                       spec: Optional[SourceSpec]) -> ComputeFn:
    """Build the final write of the interface evidence: map tile-local ids to stitched ids, in place.

    The per-block kernel is `relabel`'s dense one (``numpy.take``) preceded by the per-tile id offset,
    which a plain `relabel` cannot apply. Exactly one of ``labeling`` (local execution) and ``spec``
    (reopened once per worker, distributed execution) is set.
    """
    _labeling = _make_labeling_loader(labeling, spec)

    def _compute(block: BlockDescriptor, inputs: Sequence[Source], outputs: Sequence[Source],
                 mask: Optional[Source]) -> None:
        block_id = _block_id(get_blocking(shape, tile_shape), block.begin)
        roi = to_roi(block)
        local = inputs[0][roi]
        outputs[0][roi] = np.take(_labeling(), _to_global(local, int(offsets[block_id]), with_background))
        return None

    return _compute


def _make_complete(shape: Tuple[int, ...], tile_shape: Tuple[int, ...], tile_overlap: Tuple[int, ...],
                   offsets: np.ndarray, store_handle: Union[Source, SourceSpec],
                   labeling: Optional[Union[np.ndarray, Dict[int, int]]], spec: Optional[SourceSpec]) -> ComputeFn:
    """Build the completion stage: fill the background of a tile core from the halos of the other tiles.

    A voxel of the core gets the stitched id that another tile predicts for it in its halo only if:

    - the voxel is background, and
    - the stitched id does not occur in the core before the completion.

    Thus a tile that segments an object keeps its own result for that object. The tiles nearest in the
    tile grid fill first (face neighbours before diagonal ones, then the lower tile id), and each tile
    reads only the block store and its own core. The result is therefore independent of the execution
    order, and a repeated run changes nothing.

    Exactly one of ``labeling`` (a dense array or an id dict) and ``spec`` (a persisted dense array,
    reopened once per worker) is set. Ids without a stitched id (halo-only objects) are not filled.
    """
    halo = [int(h) for h in tile_overlap]
    mapping = labeling if isinstance(labeling, dict) else None
    dense = None if mapping is not None else _make_labeling_loader(labeling, spec)

    def _stitched_ids(global_ids: np.ndarray) -> np.ndarray:
        if dense is not None:
            return np.take(dense(), global_ids)
        ids, inverse = np.unique(global_ids, return_inverse=True)
        return np.asarray([mapping.get(i, 0) for i in ids.tolist()], dtype="uint64")[inverse.reshape(-1)]

    def _compute(block: BlockDescriptor, inputs: Sequence[Source], outputs: Sequence[Source],
                 mask: Optional[Source]) -> None:
        store = resolve_source(store_handle)
        blocking = get_blocking(shape, tile_shape)
        block_id = _block_id(blocking, block.begin)
        begin = np.asarray(block.begin, dtype="int64")
        end = np.asarray(block.end, dtype="int64")

        # The tiles whose haloed region reaches into this core, nearest in the tile grid first.
        position = np.asarray(blocking.block_grid_position(block_id), dtype="int64")
        source_ids = blocking.get_block_ids_overlapping_bounding_box(
            np.maximum(begin - halo, 0).tolist(), np.minimum(end + halo, shape).tolist())
        source_ids = sorted(
            (int(s) for s in source_ids if int(s) != block_id),
            key=lambda s: (int(np.abs(np.asarray(blocking.block_grid_position(s), dtype="int64") - position).sum()), s),
        )

        sources = []
        for source_id in source_ids:
            outer = blocking.get_block_with_halo(source_id, halo).outer_block
            outer_begin = np.asarray(outer.begin, dtype="int64")
            low = np.maximum(outer_begin, begin)
            high = np.minimum(np.asarray(outer.end, dtype="int64"), end)
            if np.any(low >= high):
                continue
            slot_roi = tuple(slice(int(lo), int(hi)) for lo, hi in zip(low - outer_begin, high - outer_begin))
            prediction = np.asarray(store[(source_id,) + slot_roi])
            if prediction.any():
                core_roi = tuple(slice(int(lo), int(hi)) for lo, hi in zip(low - begin, high - begin))
                sources.append((source_id, core_roi, prediction))
        if not sources:
            return None

        roi = to_roi(block)
        core = np.array(inputs[0][roi])
        present: Optional[np.ndarray] = None
        changed = False
        for source_id, core_roi, prediction in sources:
            target = core[core_roi]
            candidates = (prediction != 0) & (target == 0)
            if not candidates.any():
                continue
            if present is None:  # the ids of the core before the first fill
                present = np.unique(core)
            ids = _stitched_ids(_to_global(prediction[candidates], int(offsets[source_id]), True))
            ids[np.isin(ids, present)] = 0
            if ids.any():
                target[candidates] = ids
                changed = True
        if changed:
            outputs[0][roi] = core
        return None

    return _compute


# ---------------------------------------------------------------------------------------------
# Orchestration helpers.
# ---------------------------------------------------------------------------------------------

def _prepare_output(output: Optional[SourceLike], shape: Tuple[int, ...], job_type: str) -> SourceLike:
    """Resolve the output array: allocate a numpy array for local, require a file-backed one otherwise."""
    if output is not None:
        return output
    if job_type != "local":
        raise ValueError(
            f"'output' is required for distributed execution (job_type={job_type!r}); "
            "pass a file-backed (zarr/n5) output array."
        )
    return np.zeros(tuple(shape), dtype="uint64")


def _check_output(out_array: SourceLike, shape: Tuple[int, ...]) -> Source:
    """Validate the (uint64) output array of the haloed stitchers against the spatial shape."""
    out = as_source(out_array)
    if tuple(int(s) for s in out.shape) != tuple(shape):
        raise ValueError(f"output has shape {tuple(out.shape)}, expected {tuple(shape)}.")
    if out.dtype != np.dtype("uint64"):
        raise ValueError(f"output must have dtype uint64, got {out.dtype}.")
    return out


def _check_tiling(shape: Tuple[int, ...], tile_shape: Sequence[int], tile_overlap: Sequence[int],
                  warn_zero_overlap: bool = True) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Normalize and validate ``tile_shape`` / ``tile_overlap`` against the spatial shape."""
    ndim = len(shape)
    tile_shape = tuple(int(t) for t in tile_shape)
    tile_overlap = tuple(int(t) for t in tile_overlap)
    if len(tile_shape) != ndim or len(tile_overlap) != ndim:
        raise ValueError(f"tile_shape {tile_shape} and tile_overlap {tile_overlap} must have one entry per "
                         f"spatial axis ({ndim}).")
    if any(t <= 0 for t in tile_shape):
        raise ValueError(f"tile_shape must be positive, got {tile_shape}.")
    if any(o < 0 for o in tile_overlap):
        raise ValueError(f"tile_overlap must be non-negative, got {tile_overlap}.")
    if warn_zero_overlap and any(o == 0 for o in tile_overlap):
        warnings.warn(
            f"tile_overlap {tile_overlap} is 0 along some axis: no overlap evidence is measured across the "
            "tile seams of that axis, so objects are never merged across them.", stacklevel=3,
        )
    return tile_shape, tile_overlap


def _check_stitching_args(beta: float, overlap_metric: str, min_overlap: int,
                          competition_disaffinity: Optional[float], min_size: Optional[int],
                          with_background: bool, complete_from_halo: bool = False) -> None:
    """Validate the stitching hyper-parameters shared by the public functions."""
    if complete_from_halo and not with_background:
        raise ValueError("complete_from_halo requires with_background=True: the completion fills the "
                         "background label 0.")
    if not 0.0 < float(beta) < 1.0:
        raise ValueError(f"beta must be in the exclusive range (0, 1), got {beta}.")
    if overlap_metric not in OVERLAP_METRICS:
        raise ValueError(f"overlap_metric must be one of {OVERLAP_METRICS}, got {overlap_metric!r}.")
    if int(min_overlap) < 1:
        raise ValueError(f"min_overlap must be at least 1, got {min_overlap}.")
    if competition_disaffinity is not None and not 0.0 < float(competition_disaffinity) < 1.0:
        raise ValueError("competition_disaffinity must be None or in the exclusive range (0, 1), got "
                         f"{competition_disaffinity}.")
    if min_size is not None:
        if int(min_size) < 1:
            raise ValueError(f"min_size must be None or at least 1, got {min_size}.")
        if not with_background:
            raise ValueError("min_size requires with_background=True: the removed objects are set to the "
                             "background label 0.")


def _store_shape(shape: Tuple[int, ...], tile_shape: Tuple[int, ...], tile_overlap: Tuple[int, ...]) -> Tuple[int, ...]:
    """The block store shape ``(number_of_tiles, *haloed tile shape)`` of validated tiling arguments."""
    blocking = get_blocking(shape, tile_shape)
    return (int(blocking.number_of_blocks),) + tuple(ts + 2 * ov for ts, ov in zip(tile_shape, tile_overlap))


def _make_block_store(store_shape: Tuple[int, ...], dtype: str, in_memory: bool, job_type: str,
                      job_config: Optional[RunnerConfig]) -> Tuple[Source, Callable[[], None], object, Optional[str]]:
    """Create the block store of `stitch_segmentation`: ``(store, cleanup, capture handle, path)``.

    Slot ``block_id`` is one chunk, so concurrent per-tile writes never touch the same chunk. A numpy
    array backs the in-memory store (local execution into an in-memory output); a temporary zarr array
    (under ``job_config.tmp_root`` when set) backs it otherwise, so distributed workers can reopen it.
    """
    if in_memory:
        store = as_source(np.zeros(store_shape, dtype=dtype))
        return store, (lambda: None), store, None

    import zarr

    tmp_root = job_config.tmp_root if job_config is not None else None
    if job_type == "slurm" and not tmp_root:
        raise ValueError("Distributed stitching on slurm requires job_config.tmp_root on a shared "
                         "filesystem (it holds the temporary per-tile block store).")
    tmp_dir = tempfile.mkdtemp(prefix="bioimage_py_stitch_", dir=tmp_root)
    path = os.path.join(tmp_dir, "blocks.zarr")
    z = zarr.open_array(path, mode="w", shape=store_shape, chunks=(1,) + tuple(store_shape[1:]), dtype=dtype)
    store = as_source(z)

    def _cleanup() -> None:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return store, _cleanup, capture_source(store, job_type), path


def _merge_nodes(results: Optional[list]) -> Tuple[np.ndarray, np.ndarray]:
    """Merge the per-tile ``(2, K)`` id / size arrays into the sorted node ids and their sizes (uint64)."""
    arrays = [a for a in (results or []) if a is not None and a.shape[1]]
    if not arrays:
        return np.zeros((0,), dtype="uint64"), np.zeros((0,), dtype="uint64")
    merged = np.concatenate(arrays, axis=1).astype("uint64", copy=False)
    order = np.argsort(merged[0], kind="stable")  # every id belongs to one tile, so the ids are unique
    return merged[0][order], merged[1][order]


# ---------------------------------------------------------------------------------------------
# The instance-correspondence graph: construction, solve, projection.
# ---------------------------------------------------------------------------------------------

def _overlap_probability(count: np.ndarray, size_a: np.ndarray, size_b: np.ndarray, metric: str) -> np.ndarray:
    """The merge probability of a correspondence from its overlap count and the two label sizes (float64)."""
    if metric == "geometric":
        p = count / np.sqrt(size_a * size_b)
    elif metric == "iou":
        p = count / (size_a + size_b - count)
    elif metric == "dice":
        p = 2.0 * count / (size_a + size_b)
    elif metric == "min":
        p = np.minimum(count / size_a, count / size_b)
    else:  # "max": the overlap coefficient
        p = np.maximum(count / size_a, count / size_b)
    return np.clip(p, 0.0, 1.0)


def _map_to_nodes(node_ids: np.ndarray, ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Map label ids to node indices via the sorted ``node_ids``; returns ``(indices, valid mask)``."""
    if len(node_ids) == 0:
        return np.zeros(len(ids), dtype="int64"), np.zeros(len(ids), dtype=bool)
    idx = np.minimum(np.searchsorted(node_ids, ids), len(node_ids) - 1)
    return idx, node_ids[idx] == ids


def _competition_pairs(uv: np.ndarray, block_a: np.ndarray, block_b: np.ndarray,
                       attractive: np.ndarray) -> np.ndarray:
    """Pairs of same-tile nodes that compete for one node of the neighbouring tile via attractive edges.

    For every node ``u`` with attractive edges to two or more nodes of the *same* neighbouring tile, all
    pairs among those competitors are returned (canonical ``u < v``, lexicographically sorted, unique).
    Competitors are same-tile objects, so these pairs are disjoint from the (cross-tile)
    correspondence edges.
    """
    empty = np.zeros((0, 2), dtype="uint64")
    uv, block_a, block_b = uv[attractive], block_a[attractive], block_b[attractive]
    if len(uv) < 2:
        return empty
    # Both directions: for the anchor u the competitors are the v's in tile block_b, and vice versa.
    anchor = np.concatenate([uv[:, 0], uv[:, 1]])
    tile = np.concatenate([block_b, block_a])
    competitor = np.concatenate([uv[:, 1], uv[:, 0]])
    order = np.lexsort((competitor, tile, anchor))
    anchor, tile, competitor = anchor[order], tile[order], competitor[order]
    new_group = np.concatenate(([True], (anchor[1:] != anchor[:-1]) | (tile[1:] != tile[:-1])))
    group = np.cumsum(new_group) - 1
    sizes = np.bincount(group)
    if sizes.max() < 2:
        return empty
    # Pair every element with the k-th next element of its group, for all lags k (vectorized per lag).
    pairs: List[np.ndarray] = []
    for k in range(1, int(sizes.max())):
        same = group[k:] == group[:-k]
        if same.any():
            pairs.append(np.stack([competitor[:-k][same], competitor[k:][same]], axis=1))
    pairs = np.concatenate(pairs, axis=0)
    pairs = np.stack([np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])], axis=1)
    return np.unique(pairs, axis=0).astype("uint64", copy=False)


def _build_correspondence_graph(rows: np.ndarray, node_ids: np.ndarray, overlap_metric: str, min_overlap: int,
                                beta: float, competition_disaffinity: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Build the edges and costs of the instance-correspondence graph from the correspondence rows.

    Returns ``(uv, costs)``: the unique edges as sorted ``(E, 2)`` uint64 node-index pairs with ``u < v``
    (valid input for ``UndirectedGraph.from_unique_edges``) and their float64 multicut costs (positive =
    attractive). Rows whose ids are not nodes (halo-only objects) or whose overlap is below
    ``min_overlap`` are dropped; the reduction is independent of the block / row order.
    """
    empty = (np.zeros((0, 2), dtype="uint64"), np.zeros((0,), dtype="float64"))
    if len(rows) == 0 or len(node_ids) == 0:
        return empty
    u, ok_u = _map_to_nodes(node_ids, rows[:, _LABEL_A])
    v, ok_v = _map_to_nodes(node_ids, rows[:, _LABEL_B])
    keep = ok_u & ok_v & (u != v) & (rows[:, _COUNT] >= np.uint64(int(min_overlap)))
    if not keep.any():
        return empty
    rows, u, v = rows[keep], u[keep], v[keep]

    # Canonicalise u < v (swapping the per-side statistics along), sort, and merge duplicate pairs. The
    # statistics are float64 from here on: uint64 products would overflow silently.
    swap = u > v
    uu = np.where(swap, v, u).astype("uint64")
    vv = np.where(swap, u, v).astype("uint64")
    count = rows[:, _COUNT].astype("float64")
    size_a = np.where(swap, rows[:, _SIZE_B], rows[:, _SIZE_A]).astype("float64")
    size_b = np.where(swap, rows[:, _SIZE_A], rows[:, _SIZE_B]).astype("float64")
    block_a = np.where(swap, rows[:, _BLOCK_B], rows[:, _BLOCK_A])
    block_b = np.where(swap, rows[:, _BLOCK_A], rows[:, _BLOCK_B])
    order = np.lexsort((vv, uu))
    uu, vv, count, size_a, size_b, block_a, block_b = (
        x[order] for x in (uu, vv, count, size_a, size_b, block_a, block_b)
    )
    starts = np.flatnonzero(np.concatenate(([True], (uu[1:] != uu[:-1]) | (vv[1:] != vv[:-1]))))
    uv = np.stack([uu[starts], vv[starts]], axis=1)
    count, size_a, size_b = (np.add.reduceat(x, starts) for x in (count, size_a, size_b))
    block_a, block_b = block_a[starts], block_b[starts]

    p_merge = _overlap_probability(count, size_a, size_b, overlap_metric)
    costs = np.asarray(compute_edge_costs(1.0 - p_merge, beta=beta), dtype="float64")

    if competition_disaffinity is not None:
        competition = _competition_pairs(uv, block_a, block_b, costs > 0)
        if len(competition):
            competition_costs = np.asarray(
                compute_edge_costs(np.full(len(competition), float(competition_disaffinity), dtype="float64"),
                                   beta=beta), dtype="float64")
            uv = np.concatenate([uv, competition], axis=0)
            costs = np.concatenate([costs, competition_costs])
            order = np.lexsort((uv[:, 1], uv[:, 0]))
            uv, costs = uv[order], costs[order]
    return uv, costs


def _solve_correspondence_graph(n_nodes: int, uv: np.ndarray, costs: np.ndarray,
                                n_threads: int = 1) -> np.ndarray:
    """Solve the multicut on the correspondence graph; returns dense ``uint64`` node labels.

    This is the seam for a distributed solve: everything before it produces ``(uv, costs)``, everything
    after it only consumes the node labeling. ``n_threads`` is the number of threads used to solve the
    independent sub-problems.
    """
    if n_nodes == 0:
        return np.zeros((0,), dtype="uint64")
    if len(uv) == 0:
        return np.arange(n_nodes, dtype="uint64")
    graph = bic.graph.UndirectedGraph.from_unique_edges(int(n_nodes), np.ascontiguousarray(uv, dtype="uint64"))
    graph.freeze()

    # Components held together by attractive edges only are merged as a whole: cutting any of their
    # edges only adds cost. (A zero-cost edge inside such a component is a tie; it is merged.) Only the
    # components containing a non-attractive edge between two of their own nodes need a solver; a
    # repulsive edge between two different components is cut for free and needs no decision. These
    # conflict components are independent sub-problems, which the decomposition solver solves in
    # parallel (it splits the sub-graph at its repulsive edges and solves each part on its own).
    attractive = costs > 0
    components = np.asarray(bic.graph.connected_components(graph, edge_mask=attractive), dtype="uint64")
    internal = components[uv[:, 0]] == components[uv[:, 1]]
    conflict = ~attractive & internal
    if not conflict.any():
        return components

    conflict_components = np.unique(components[uv[conflict, 0]])
    node_mask = np.isin(components, conflict_components)
    sub_nodes = np.flatnonzero(node_mask)  # sorted
    edge_mask = node_mask[uv[:, 0]] & node_mask[uv[:, 1]]
    # The node compaction is monotone, so the edges stay canonical (u < v) and lexicographically sorted.
    sub_uv = np.searchsorted(sub_nodes, uv[edge_mask]).astype("uint64")
    sub_graph = bic.graph.UndirectedGraph.from_unique_edges(len(sub_nodes), np.ascontiguousarray(sub_uv))
    sub_labels = np.asarray(multicut_decomposition(sub_graph, costs[edge_mask], n_threads=max(1, int(n_threads))),
                            dtype="uint64")

    labels = components.copy()
    labels[sub_nodes] = np.uint64(int(components.max()) + 1) + sub_labels
    _, dense = np.unique(labels, return_inverse=True)
    return dense.reshape(-1).astype("uint64")


def _final_labels(node_labels: np.ndarray, sizes: Optional[np.ndarray], min_size: Optional[int]) -> np.ndarray:
    """The stitched id of every node: consecutive ids from 1, or 0 for objects below ``min_size``.

    The size of a stitched object is the sum of the sizes of its nodes (``sizes``, required with
    ``min_size``).
    """
    _, dense = np.unique(node_labels, return_inverse=True)
    dense = dense.reshape(-1)
    if min_size is None or len(dense) == 0:
        return (dense + 1).astype("uint64")
    object_sizes = np.bincount(dense, weights=sizes.astype("float64"))
    keep = object_sizes >= float(min_size)
    final = np.zeros(len(object_sizes), dtype="uint64")
    final[keep] = np.arange(1, int(keep.sum()) + 1, dtype="uint64")
    return final[dense]


def _solve_node_labels(rows: np.ndarray, node_ids: np.ndarray, sizes: Optional[np.ndarray], *, beta: float,
                       overlap_metric: str, min_overlap: int, competition_disaffinity: Optional[float],
                       min_size: Optional[int], n_threads: int) -> np.ndarray:
    """Build and solve the correspondence graph in-process; returns the stitched id of every node."""
    uv, costs = _build_correspondence_graph(rows, node_ids, overlap_metric, int(min_overlap), float(beta),
                                            competition_disaffinity)
    node_labels = _solve_correspondence_graph(len(node_ids), uv, costs, n_threads=n_threads)
    return _final_labels(node_labels, sizes, min_size)


def _make_labeling(node_ids: np.ndarray, final_ids: np.ndarray, n_total: int,
                   with_background: bool) -> Union[np.ndarray, Dict[int, int]]:
    """The labeling for `relabel`: a dense array over the ids ``0 .. n_total``, or a dict for sparse ids.

    Ids that are not nodes (the background, halo-only objects) map to 0 in the dense array; they do not
    occur in the pixels (except the background, which stays 0).
    """
    if n_total + 1 <= _DENSE_LABELING_FACTOR * len(node_ids) + _DENSE_LABELING_MIN:
        labeling = np.zeros(n_total + 1, dtype="uint64")
        labeling[node_ids.astype(np.intp)] = final_ids
        return labeling
    mapping = dict(zip(node_ids.tolist(), final_ids.tolist()))
    if with_background:
        mapping[0] = 0
    return mapping


def _stitch_from_store(store_handle: Union[Source, SourceSpec], store: Source, id_ranges: Sequence[int],
                       shape: Tuple[int, ...], tile_shape: Tuple[int, ...], tile_overlap: Tuple[int, ...],
                       out_array: SourceLike, *, beta: float, with_background: bool, overlap_metric: str,
                       min_overlap: int, competition_disaffinity: Optional[float], min_size: Optional[int],
                       complete_from_halo: bool, overlap_table: Optional[Union[str, os.PathLike]], reusable: bool,
                       num_workers: int, job_type: str, job_config: Optional[RunnerConfig],
                       return_before_stitching: bool,
                       progress: ProgressLike = None) -> Union[SourceLike, Tuple[SourceLike, np.ndarray]]:
    """The shared stitching pipeline over a filled block store (see `stitch_block_segmentations`).

    ``id_ranges`` are the per-tile id ranges (see `_id_range`) that define the compact id offsets.
    """
    ndim = len(shape)
    n_tiles = int(get_blocking(shape, tile_shape).number_of_blocks)
    offsets, n_total = _compact_offsets(id_ranges)
    runner = get_runner(job_type, job_config)

    # Stage 1: write the tile cores with global ids into the output; the core ids are the graph nodes.
    assemble = _make_assemble(shape, tile_shape, offsets, with_background, store_handle)
    node_results = runner.run(assemble, [], outputs=[out_array], block_shape=tile_shape, halo=tile_overlap,
                              num_workers=num_workers, has_return_val=True, name="stitch-assemble", progress=progress)
    node_ids, sizes = _merge_nodes(node_results)

    # Stage 2: count the object overlaps in the shared halo faces of face-neighbouring tiles.
    rows_fn = _make_store_rows(shape, tile_shape, tile_overlap, with_background, store_handle)
    parameters = {"evidence": "halo", "shape": list(shape), "tile_shape": list(tile_shape),
                  "tile_overlap": list(tile_overlap), "with_background": bool(with_background)}
    rows = _count_overlaps(runner, rows_fn, n_tiles, store, parameters, overlap_table=overlap_table,
                           reusable=reusable, min_overlap=min_overlap, num_workers=num_workers, job_type=job_type,
                           progress=progress)
    rows = _globalize_rows(rows, offsets, with_background)

    pre_stitch = np.asarray(as_source(out_array)[full_roi(ndim)]).copy() if return_before_stitching else None

    # Stage 3: the correspondence graph (in-process) and the block-wise relabeling of the output.
    if len(node_ids):
        final_ids = _solve_node_labels(rows, node_ids, sizes, beta=beta, overlap_metric=overlap_metric,
                                       min_overlap=min_overlap, competition_disaffinity=competition_disaffinity,
                                       min_size=min_size, n_threads=num_workers)
        labeling = _make_labeling(node_ids, final_ids, n_total, with_background)
        spec: Optional[SourceSpec] = None
        pre_cleanup: Optional[Callable[[str], None]] = None
        if complete_from_halo and job_type != "local" and isinstance(labeling, np.ndarray):
            # Persist the labeling once: the relabeling and the completion both reopen it on the workers.
            spec, tmp_dir = _persist_labeling(labeling, runner.config.tmp_root)
            pre_cleanup = _make_cleanup(tmp_dir)
        relabel(out_array, labeling if spec is None else from_spec(spec), output=out_array, block_shape=tile_shape,
                job_type=job_type, job_config=job_config, num_workers=num_workers, progress=progress)

        # Stage 4 (optional): fill the background of each core from the halo predictions of the other tiles.
        if complete_from_halo:
            complete = _make_complete(shape, tile_shape, tile_overlap, offsets, store_handle,
                                      labeling if spec is None else None, spec)
            runner.run(complete, [out_array], outputs=[out_array], block_shape=tile_shape, num_workers=num_workers,
                       pre_cleanup=pre_cleanup, name="stitch-complete", progress=progress)
    if return_before_stitching:
        return out_array, pre_stitch
    return out_array


def _stitch_interface(src: Source, segmentation_function: Callable, shape: Tuple[int, ...],
                      tile_shape: Tuple[int, ...], tile_overlap: Tuple[int, ...], out_array: SourceLike, *,
                      beta: float, with_background: bool, overlap_metric: str, min_overlap: int,
                      competition_disaffinity: Optional[float], min_size: Optional[int],
                      overlap_table: Optional[Union[str, os.PathLike]], num_workers: int, job_type: str,
                      job_config: Optional[RunnerConfig], return_before_stitching: bool,
                      progress: ProgressLike = None) -> Union[SourceLike, Tuple[SourceLike, np.ndarray]]:
    """The store-free pipeline of `stitch_segmentation` (``evidence="interface"``)."""
    ndim = len(shape)
    out = as_source(out_array)
    blocking = get_blocking(shape, tile_shape)
    n_tiles = int(blocking.number_of_blocks)
    runner = get_runner(job_type, job_config)

    # Stage 0: segment each haloed tile and write its core with consecutive tile-local ids.
    segment = _make_segment_core(shape, tile_shape, segmentation_function, with_background,
                                 capture_source(src, job_type), ndim, src.ndim)
    size_results = runner.run(segment, [], outputs=[out_array], block_shape=tile_shape, halo=tile_overlap,
                              num_workers=num_workers, has_return_val=True, name="stitch-segment", progress=progress)
    # Every core object is a node: the global ids 1 .. n_total, with the sizes in id order.
    offsets, n_total = _compact_offsets([len(s) for s in size_results])
    node_ids = np.arange(1, n_total + 1, dtype="uint64")
    sizes = (np.concatenate(size_results).astype("uint64", copy=False) if n_total
             else np.zeros((0,), dtype="uint64"))

    pre_stitch = None
    if return_before_stitching:
        pre_stitch = np.asarray(out[full_roi(ndim)]).copy()
        for block_id in range(n_tiles):
            roi = to_roi(blocking.get_block(block_id))
            pre_stitch[roi] = _to_global(pre_stitch[roi], int(offsets[block_id]), with_background)

    # Stage 1: count the contact of the core objects across the tile interfaces (one voxel plane each).
    rows_fn = _make_interface_rows(shape, tile_shape, 1, with_background, capture_source(out, job_type))
    parameters = {"evidence": "interface", "shape": list(shape), "tile_shape": list(tile_shape), "overlap": 1,
                  "with_background": bool(with_background)}
    rows = _count_overlaps(runner, rows_fn, n_tiles, out, parameters, overlap_table=overlap_table,
                           reusable=False, min_overlap=min_overlap, num_workers=num_workers, job_type=job_type,
                           progress=progress)
    rows = _globalize_rows(rows, offsets, with_background)

    # Stage 2: the correspondence graph (in-process) and the single in-place write of the stitched ids.
    if n_total:
        final_ids = _solve_node_labels(rows, node_ids, sizes, beta=beta, overlap_metric=overlap_metric,
                                       min_overlap=min_overlap, competition_disaffinity=competition_disaffinity,
                                       min_size=min_size, n_threads=num_workers)
        labeling = np.zeros(n_total + 1, dtype="uint64")
        labeling[1:] = final_ids
        spec: Optional[SourceSpec] = None
        pre_cleanup: Optional[Callable[[str], None]] = None
        if job_type != "local":  # persist the labeling so the worker tasks can reopen it
            spec, tmp_dir = _persist_labeling(labeling, runner.config.tmp_root)
            pre_cleanup = _make_cleanup(tmp_dir)
        write = _make_offset_write(shape, tile_shape, offsets, with_background,
                                   labeling if spec is None else None, spec)
        try:
            runner.run(write, [out_array], outputs=[out_array], block_shape=tile_shape, num_workers=num_workers,
                       pre_cleanup=pre_cleanup, name="stitch-write", progress=progress)
        except BaseException as err:
            err.add_note("The final write of stitch_segmentation(evidence='interface') maps the tile-local ids "
                         "in place, so the output now mixes tile-local and stitched ids and cannot be "
                         "completed; re-run the stitching.")
            raise
    if return_before_stitching:
        return out_array, pre_stitch
    return out_array


# ---------------------------------------------------------------------------------------------
# Public functions.
# ---------------------------------------------------------------------------------------------

def block_store_shape(shape: Sequence[int], tile_shape: Sequence[int], tile_overlap: Sequence[int]) -> Tuple[int, ...]:
    """The shape of the block store expected by `stitch_block_segmentations`.

    The store has one slot per tile along its first axis, followed by the haloed tile shape
    ``tile_shape + 2 * tile_overlap``. Slot ``block_id`` holds the segmentation of the haloed tile
    ``block_id`` -- in the tile ordering of ``bioimage_cpp.utils.Blocking`` over ``shape`` with
    ``tile_shape`` (see :func:`bioimage_py.util.get_blocking`) -- written at the slot's leading corner
    (tiles clipped at the volume border are smaller than the slot; the rest stays 0). Chunk a
    file-backed store as ``(1, *haloed tile shape)`` so that every tile writes its own chunk.

    Args:
        shape: The spatial shape of the volume.
        tile_shape: The shape of the individual tiles.
        tile_overlap: The halo added on each side of a tile.

    Returns:
        The store shape ``(number_of_tiles, *haloed tile shape)``.
    """
    shape = tuple(int(s) for s in shape)
    tile_shape, tile_overlap = _check_tiling(shape, tile_shape, tile_overlap, warn_zero_overlap=False)
    return _store_shape(shape, tile_shape, tile_overlap)


def stitch_block_segmentations(
    block_store: SourceLike,
    shape: Sequence[int],
    tile_shape: Sequence[int],
    tile_overlap: Sequence[int],
    output: Optional[SourceLike] = None,
    *,
    beta: float = 0.5,
    with_background: bool = True,
    overlap_metric: str = "max",
    min_overlap: int = 1,
    competition_disaffinity: Optional[float] = None,
    min_size: Optional[int] = None,
    complete_from_halo: bool = False,
    overlap_table: Optional[Union[str, os.PathLike]] = None,
    num_workers: int = 1,
    job_type: str = "local",
    job_config: Optional[RunnerConfig] = None,
    return_before_stitching: bool = False,
    progress: ProgressLike = None,
) -> Union[SourceLike, Tuple[SourceLike, np.ndarray]]:
    """Stitch precomputed segmentations of haloed tiles into one consistent segmentation.

    This is the second half of `stitch_segmentation` for tiles that were segmented externally -- e.g.
    by a pool of persistent GPU workers that cannot be shipped as a per-tile callback -- and written
    into a block store laid out as described in `block_store_shape`: slot ``block_id`` holds the
    label image of the haloed tile ``block_id``, with ids unique *within* the tile (0 is background
    when ``with_background``; any integer dtype). The tile cores (the non-overlapping inner blocks)
    are copied into the output, the two predictions of every shared halo region are compared, and
    objects that correspond are merged via a multicut over the instance-correspondence graph (see the
    module docstring and `stitch_segmentation` for the parameters).

    The tile-local ids are made globally unique by adding the cumulative id ranges (the largest id) of
    the preceding tiles, which a first pass over the store determines. Consecutive ids per tile
    (``1 .. n``) therefore keep the global id range dense and the final relabeling an array lookup; with
    sparse tile-local ids the relabeling falls back to a (slower) id mapping.

    Args:
        block_store: The block store (a numpy/zarr/n5 array or a `Source`) of shape
            ``block_store_shape(shape, tile_shape, tile_overlap)``; must be integer-typed with
            non-negative ids and, for distributed execution, file-backed (reopenable). It is only read.
        shape: The spatial shape of the segmentation / volume.
        tile_shape: The shape of the individual tiles (the inner, non-overlapping blocks).
        tile_overlap: The halo added on each side of a tile; the haloed tiles have shape
            ``tile_shape + 2 * tile_overlap`` and the overlap is measured where two of them share voxels.
        output: The ``uint64`` output array. Optional for local execution -- a numpy array is
            allocated and returned if omitted; **required** (file-backed) for distributed execution.
            Its chunks must divide ``tile_shape``.
        beta: The boundary bias of the multicut in the exclusive range ``(0, 1)``: a correspondence with
            merge probability ``p`` (see ``overlap_metric``) is attractive iff ``p > beta``, so ``> 0.5``
            biases towards over-segmentation and ``< 0.5`` towards under-segmentation.
        with_background: Whether the problem has a background label (hard-coded ``0``) that is never
            stitched. Without background every id is an object, including ``0``.
        overlap_metric: How the merge probability of two objects is computed from their overlap in the
            shared region, with ``c`` the overlap count and ``|A|``, ``|B|`` the two object sizes there:
            ``"geometric"`` (``c / sqrt(|A| |B|)``, balanced), ``"iou"`` (``c / (|A| + |B| - c)``),
            ``"dice"`` (``2c / (|A| + |B|)``), ``"min"`` (``min(c/|A|, c/|B|)``) or ``"max"``
            (``c / min(|A|, |B|)``, the overlap coefficient, the default). ``"max"`` merges an object
            with a larger one that contains it. That is the common case at a tile seam: a tile sees
            only the part of an object inside its halo, which may be a fragment of what the
            neighbouring tile sees as one object, and an object that tapers towards a tile interface
            has a small cross-section on one side. The symmetric metrics leave such fragments
            separate; prefer them (or raise ``min_overlap``) if small objects contained in a
            neighbouring tile's larger object should stay separate.
        min_overlap: Correspondences with fewer overlapping voxels are ignored (absolute support).
        competition_disaffinity: The soft repulsion between two objects of one tile that both match the
            same object of the neighbouring tile (a one-to-many correspondence), as a disaffinity in
            the exclusive range ``(0, 1)``, or ``None`` (the default) to disable it, in which case
            correspondences merge transitively whenever they are attractive themselves. With a value,
            merging both competitors with their common match beats keeping only the stronger one iff
            the *weaker* match's merge probability exceeds it (several agreeing neighbours add up):
            with ``0.8`` one neighbouring tile cannot override a tile-local split of a cleanly halved
            object (each half has ``p ~ 0.71`` under the geometric mean), two agreeing neighbours can.
            It acts mainly together with a symmetric ``overlap_metric``: under ``"max"`` a fully
            contained competitor has ``p = 1`` and always merges.
            It is off by default because a one-to-many correspondence is more often one object that a
            tile over-split than two objects that a tile merged: on ground-truth-annotated tile faces
            of a large watershed segmentation, ``0.8`` rejected many more true continuations than it
            prevented false merges.
        min_size: Remove stitched objects with fewer voxels in the output (they become background), in
            the same final write as the stitching. Requires ``with_background``. ``None`` keeps all.
        complete_from_halo: Whether to complete objects that a tile did not segment. Each tile writes
            only its core, so an object that the neighbouring tile misses ends in a straight line at
            the tile border. If set, an additional pass fills the background of each tile core with
            the halo predictions of the other tiles, but only with stitched objects that do not occur
            in that core. A tile that segments an object therefore keeps its own result for it. The
            fill reaches at most ``tile_overlap`` into a core. If two tiles predict different objects
            for a voxel, the nearest tile in the tile grid wins (face neighbours before diagonal ones,
            then the lower tile id). Objects that a tile sees only in its halo are not filled.
            ``min_size`` uses the object sizes before the completion. Requires ``with_background``.
        overlap_table: An optional path for the measured correspondences, kept as a Parquet table
            dataset (`bioimage_py.tables.TableDataset`, schema `OVERLAP_SCHEMA`: the two tile-local ids,
            their overlap count, their sizes in the shared region, the axis and the two tile ids). A
            complete table that was written for the same file-backed block store and tiling is reused,
            so ``beta`` / ``overlap_metric`` / ``min_overlap`` / ``competition_disaffinity`` /
            ``min_size`` can be changed without counting again. Without a path a local run keeps the
            correspondences in memory and a distributed run writes them to a temporary table under
            ``job_config.tmp_root`` (removed on success).
        num_workers: Number of parallel workers (threads for ``local``, tasks for distributed backends)
            for the block-wise phases, and the number of threads of the in-process multicut.
        job_type: Execution backend: one of ``"local"``, ``"subprocess"`` or ``"slurm"``.
        job_config: Backend configuration (a `RunnerConfig` / `SlurmConfig`).
        return_before_stitching: Also return the pre-stitch segmentation (the assembled tile cores with
            globally unique ids), for debugging. It is an in-memory numpy copy of the whole output.
        progress: The progress display. ``None`` or ``True`` shows a bar, ``False`` shows nothing, and a
            `bioimage_py.progress.Progress` object receives the reports in place of a bar.

    Returns:
        The output array with the stitched segmentation (consecutive ids from 1), or
        ``(output, pre_stitch)`` if ``return_before_stitching`` is set.
    """
    shape = tuple(int(s) for s in shape)
    tile_shape, tile_overlap = _check_tiling(shape, tile_shape, tile_overlap)
    _check_stitching_args(beta, overlap_metric, min_overlap, competition_disaffinity, min_size, with_background,
                          complete_from_halo)

    store = as_source(block_store)
    expected_shape = _store_shape(shape, tile_shape, tile_overlap)
    if tuple(int(s) for s in store.shape) != expected_shape:
        raise ValueError(f"block_store has shape {tuple(store.shape)}, expected block_store_shape(...) = "
                         f"{expected_shape}.")
    if not np.issubdtype(np.dtype(store.dtype), np.integer):
        raise ValueError(f"block_store must hold integer labels, got dtype {store.dtype}.")

    out_array = _prepare_output(output, shape, job_type)
    _check_output(out_array, shape)
    store_handle = capture_source(store, job_type)

    # The id ranges of the tiles (their largest ids) define the compact global id offsets.
    runner = get_runner(job_type, job_config)
    count = _make_count(shape, tile_shape, with_background, store_handle)
    id_ranges = runner.run(count, [out_array], block_shape=tile_shape, halo=tile_overlap, num_workers=num_workers,
                           has_return_val=True, name="stitch-count", progress=progress)
    return _stitch_from_store(
        store_handle, store, id_ranges, shape, tile_shape, tile_overlap, out_array, beta=beta,
        with_background=with_background, overlap_metric=overlap_metric, min_overlap=min_overlap,
        competition_disaffinity=competition_disaffinity, min_size=min_size,
        complete_from_halo=complete_from_halo, overlap_table=overlap_table,
        reusable=True, num_workers=num_workers, job_type=job_type, job_config=job_config,
        return_before_stitching=return_before_stitching, progress=progress,
    )


def stitch_segmentation(
    input: SourceLike,
    segmentation_function: Callable,
    tile_shape: Sequence[int],
    tile_overlap: Sequence[int],
    output: Optional[SourceLike] = None,
    *,
    beta: float = 0.5,
    shape: Optional[Sequence[int]] = None,
    with_background: bool = True,
    evidence: str = "halo",
    overlap_metric: str = "max",
    min_overlap: int = 1,
    competition_disaffinity: Optional[float] = None,
    min_size: Optional[int] = None,
    complete_from_halo: bool = False,
    overlap_table: Optional[Union[str, os.PathLike]] = None,
    num_workers: int = 1,
    job_type: str = "local",
    job_config: Optional[RunnerConfig] = None,
    return_before_stitching: bool = False,
    progress: ProgressLike = None,
) -> Union[SourceLike, Tuple[SourceLike, np.ndarray]]:
    """Run a segmentation function tile-wise and stitch the results.

    Each tile is read with a halo (``tile_shape + 2 * tile_overlap``) and segmented independently, and
    the non-overlapping tile cores are written into the output. Tile-local objects that correspond are
    then merged via a multicut over the instance-correspondence graph. ``evidence`` selects where the
    correspondence is measured:

    - ``"halo"`` (default): where two haloed tiles share voxels, their two predictions of these voxels
      are compared object by object, so objects are merged whether or not their written cores touch at
      the tile boundary. The haloed tile segmentations are kept in a temporary block store (an
      in-memory array when the output is an in-memory numpy array, else a temporary zarr under
      ``job_config.tmp_root``; ``prod(tile_shape + 2 * tile_overlap) / prod(tile_shape)`` times the
      volume). It is removed on success and preserved on failure, so the already segmented tiles can be
      stitched with `stitch_block_segmentations`.
    - ``"interface"``: only the tile cores are kept, and the objects are compared by their contact
      across the tile interfaces (the two adjacent voxel planes), as in `stitch_tiled_segmentation`.
      The halo only gives the segmentation function context, so that both tiles place an object
      boundary near the interface consistently. No block store is needed and the output is written
      once and relabeled in place once, which makes this the cheap mode for large volumes; two objects
      must touch across the interface to be merged. A failure of the final (in-place) write leaves the
      output partially relabeled, with no store to recover from.

    Args:
        input: The input data (a numpy/zarr/n5 array or a `Source`). If it has channels they must be
            the last (trailing) axes, and `shape` must give the spatial shape.
        segmentation_function: The per-tile segmentation function with signature
            ``f(tile_input, tile_id) -> labels``. It receives the haloed tile input and the tile id
            (passed in case the segmentation depends on the tile; ignore it otherwise) and returns an
            integer label image of the tile's (haloed) spatial shape with non-negative ids unique
            within the tile (0 is background when ``with_background``). It is cloudpickled for
            distributed execution, so it must be picklable.
        tile_shape: The shape of the individual tiles.
        tile_overlap: The halo added on each side of a tile; the input to the segmentation function
            has size ``tile_shape + 2 * tile_overlap``. With ``evidence="halo"`` the overlap is
            measured in the halo, and a zero overlap along an axis means objects are never merged
            across the seams of that axis.
        output: The ``uint64`` output array. Optional for local execution -- a numpy array is
            allocated and returned if omitted; **required** (file-backed) for distributed execution.
            Its chunks must divide ``tile_shape``.
        beta: The boundary bias of the multicut in the exclusive range ``(0, 1)``: a correspondence with
            merge probability ``p`` (see ``overlap_metric``) is attractive iff ``p > beta``, so ``> 0.5``
            biases towards over-segmentation and ``< 0.5`` towards under-segmentation.
        shape: The spatial shape of the segmentation. Defaults to the input shape; must be passed if
            the input has trailing channel axes.
        with_background: Whether the problem has a background label (hard-coded ``0``) that is never
            stitched. Without background every id is an object, including ``0``.
        evidence: Where the correspondence of two tile-local objects is measured: ``"halo"`` (the
            overlap of the two predictions of the shared halo region) or ``"interface"`` (the contact
            of the tile cores across the tile interfaces, without a block store). See above.
        overlap_metric: How the merge probability of two objects is computed from their overlap; one of
            ``"geometric"``, ``"iou"``, ``"dice"``, ``"min"`` or ``"max"`` (the default: the overlap
            relative to the smaller of the two objects). See `stitch_block_segmentations` for the
            definitions.
        min_overlap: Correspondences with fewer overlapping voxels are ignored (absolute support).
        competition_disaffinity: The soft repulsion between two objects of one tile that both match the
            same object of the neighbouring tile, as a disaffinity in ``(0, 1)``, or ``None`` (the
            default) to disable it. See `stitch_block_segmentations` for the semantics.
        min_size: Remove stitched objects with fewer voxels in the output (they become background), in
            the same final write as the stitching. Requires ``with_background``. ``None`` keeps all.
        complete_from_halo: Whether to complete objects that a tile did not segment: fill the
            background of each tile core with the halo predictions of the other tiles, for stitched
            objects that do not occur in that core. Requires ``evidence="halo"`` and
            ``with_background``. See `stitch_block_segmentations` for the rule.
        overlap_table: An optional path for the measured correspondences, kept as a Parquet table
            dataset (`bioimage_py.tables.TableDataset`, schema `OVERLAP_SCHEMA`, with tile-local ids).
            The path must be new, since the tile segmentations are recomputed by every call. Without
            a path a local run keeps the correspondences in memory and a distributed run writes them
            to a temporary table under ``job_config.tmp_root`` (removed on success).
        num_workers: Number of parallel workers (threads for ``local``, tasks for distributed
            backends) for the block-wise phases, and the number of threads of the in-process multicut.
        job_type: Execution backend: one of ``"local"``, ``"subprocess"`` or ``"slurm"``.
        job_config: Backend configuration (a `RunnerConfig` / `SlurmConfig`). For distributed
            backends the temporary block store is created under ``job_config.tmp_root`` (required on
            slurm, where it must be on a shared filesystem).
        return_before_stitching: Also return the pre-stitch segmentation (the assembled tile cores with
            globally unique ids), for debugging. It is an in-memory numpy copy of the whole output.
        progress: The progress display. ``None`` or ``True`` shows a bar, ``False`` shows nothing, and a
            `bioimage_py.progress.Progress` object receives the reports in place of a bar.

    Returns:
        The output array with the stitched segmentation (consecutive ids from 1), or
        ``(output, pre_stitch)`` if ``return_before_stitching`` is set.
    """
    src = as_source(input)
    in_ndim = src.ndim
    shape = tuple(int(s) for s in (src.shape if shape is None else shape))
    ndim = len(shape)
    if in_ndim < ndim or tuple(int(s) for s in src.shape[:ndim]) != shape:
        raise ValueError(f"The input shape {tuple(src.shape)} does not start with the spatial shape {shape}.")
    if evidence not in EVIDENCE:
        raise ValueError(f"evidence must be one of {EVIDENCE}, got {evidence!r}.")
    tile_shape, tile_overlap = _check_tiling(shape, tile_shape, tile_overlap,
                                             warn_zero_overlap=evidence == "halo")
    _check_stitching_args(beta, overlap_metric, min_overlap, competition_disaffinity, min_size, with_background,
                          complete_from_halo)
    if complete_from_halo and evidence != "halo":
        raise ValueError('complete_from_halo requires evidence="halo": the halo predictions are only kept in '
                         "the block store of the halo evidence.")

    out_array = _prepare_output(output, shape, job_type)
    out = _check_output(out_array, shape)

    if evidence == "interface":
        return _stitch_interface(
            src, segmentation_function, shape, tile_shape, tile_overlap, out_array, beta=beta,
            with_background=with_background, overlap_metric=overlap_metric, min_overlap=min_overlap,
            competition_disaffinity=competition_disaffinity, min_size=min_size, overlap_table=overlap_table,
            num_workers=num_workers, job_type=job_type, job_config=job_config,
            return_before_stitching=return_before_stitching, progress=progress,
        )

    store_shape = _store_shape(shape, tile_shape, tile_overlap)
    # The tile-local ids are consecutive, so they fit uint32 unless the haloed tile is enormous.
    store_dtype = "uint32" if int(np.prod(store_shape[1:])) <= int(np.iinfo(np.uint32).max) else "uint64"
    in_memory = job_type == "local" and is_inmemory_numpy(out)

    runner = get_runner(job_type, job_config)
    input_handle = capture_source(src, job_type)
    store, store_cleanup, store_handle, store_path = _make_block_store(store_shape, store_dtype, in_memory,
                                                                       job_type, job_config)
    try:
        # Stage 0: segment each haloed tile into its block store slot (consecutive tile-local ids).
        segment = _make_segment(shape, tile_shape, segmentation_function, with_background, store_handle,
                                input_handle, ndim, in_ndim)
        id_ranges = runner.run(segment, [out_array], block_shape=tile_shape, halo=tile_overlap,
                               num_workers=num_workers, has_return_val=True, name="stitch-segment",
                               progress=progress)
        # Stages 1-4: assemble the cores, count the halo overlaps, solve and relabel, complete.
        result = _stitch_from_store(
            store_handle, store, id_ranges, shape, tile_shape, tile_overlap, out_array, beta=beta,
            with_background=with_background, overlap_metric=overlap_metric, min_overlap=min_overlap,
            competition_disaffinity=competition_disaffinity, min_size=min_size,
            complete_from_halo=complete_from_halo, overlap_table=overlap_table,
            reusable=False, num_workers=num_workers, job_type=job_type, job_config=job_config,
            return_before_stitching=return_before_stitching, progress=progress,
        )
    except BaseException as err:
        # The store is preserved on any failure (also an interrupt or an error of the in-process solve).
        if store_path is not None:
            err.add_note(f"The per-tile block store of this run is preserved at {store_path}; after fixing the "
                         "failure, the already segmented tiles can be stitched with stitch_block_segmentations(...).")
        raise
    store_cleanup()
    return result


def stitch_tiled_segmentation(
    segmentation: SourceLike,
    tile_shape: Sequence[int],
    output: Optional[SourceLike] = None,
    *,
    overlap: int = 1,
    with_background: bool = True,
    beta: float = 0.5,
    overlap_metric: str = "max",
    min_overlap: int = 1,
    competition_disaffinity: Optional[float] = None,
    min_size: Optional[int] = None,
    overlap_table: Optional[Union[str, os.PathLike]] = None,
    num_workers: int = 1,
    job_type: str = "local",
    job_config: Optional[RunnerConfig] = None,
    progress: ProgressLike = None,
) -> SourceLike:
    """Stitch a segmentation that is already split into tiles with unique ids per tile.

    The ids in the tiles of the input have to be unique (the segmentations are separate across
    tiles). Objects that touch across a tile interface are merged based on how strongly they overlap
    there -- measured between this tile's first ``overlap`` slab and the neighbouring tile's abutting
    last ``overlap`` slab -- via a multicut over the instance-correspondence graph (see the module
    docstring and `stitch_segmentation` for the parameters).

    Args:
        segmentation: The input tiled segmentation (a numpy/zarr/n5 array or a `Source`); must be
            integer-typed with ids unique across tiles.
        tile_shape: The shape of the tiles (the block shape of the tiling).
        output: The output array. Optional for local execution -- a ``uint64`` numpy array is allocated
            and returned if omitted; **required** (file-backed) for distributed execution. Its chunks
            must divide ``tile_shape``.
        overlap: The thickness (in pixels) of the tile-interface slabs used to measure object overlap.
        with_background: Whether the problem has a background label (hard-coded ``0``) that is never
            stitched. Without background every id is an object, including ``0``.
        beta: The boundary bias of the multicut; ``> 0.5`` biases towards over-segmentation,
            ``< 0.5`` towards under-segmentation. Must be in the exclusive range ``(0, 1)``.
        overlap_metric: How the merge probability of two touching objects is computed from their overlap
            in the interface slabs; one of ``"geometric"``, ``"iou"``, ``"dice"``, ``"min"`` or
            ``"max"``. The default is ``"max"`` (the contact relative to the smaller of the two
            cross-sections): a real continuation has almost all of its smaller cross-section in
            contact, also when the object tapers towards the interface, while the strip left by two
            misaligned boundaries covers only a few percent of either object. See
            `stitch_block_segmentations` for the definitions.
        min_overlap: Correspondences with fewer overlapping voxels are ignored (absolute support).
        competition_disaffinity: The soft repulsion between two objects of one tile that both match the
            same object of the neighbouring tile, as a disaffinity in ``(0, 1)``, or ``None`` (the
            default) to disable it. See `stitch_block_segmentations` for the semantics.
        min_size: Remove stitched objects with fewer voxels (they become background), in the same final
            write as the stitching. Requires ``with_background``. ``None`` keeps all objects.
        overlap_table: An optional path for the measured correspondences, kept as a Parquet table
            dataset (`bioimage_py.tables.TableDataset`, schema `OVERLAP_SCHEMA`). A complete table that
            was written for the same file-backed input and tiling is reused -- unless the input is
            stitched in place -- so ``beta`` / ``overlap_metric`` / ``min_overlap`` /
            ``competition_disaffinity`` / ``min_size`` can be changed without counting again. Without a
            path a local run keeps the correspondences in memory and a distributed run writes them to
            a temporary table under ``job_config.tmp_root`` (removed on success).
        num_workers: Number of parallel workers (threads for ``local``, tasks for distributed
            backends) for the block-wise phases, and the number of threads of the in-process multicut.
        job_type: Execution backend: one of ``"local"``, ``"subprocess"`` or ``"slurm"``.
        job_config: Backend configuration (a `RunnerConfig` / `SlurmConfig`).
        progress: The progress display. ``None`` or ``True`` shows a bar, ``False`` shows nothing, and a
            `bioimage_py.progress.Progress` object receives the reports in place of a bar.

    Returns:
        The output array with merged labels (consecutive ids from 1; 0 stays background when there is one).
    """
    src = as_source(segmentation)
    if not np.issubdtype(np.dtype(src.dtype), np.integer):
        raise ValueError(f"stitch_tiled_segmentation expects an integer label image, got {src.dtype}.")
    ndim = src.ndim
    shape = tuple(int(s) for s in src.shape)
    tile_shape = tuple(int(t) for t in tile_shape)
    if len(tile_shape) != ndim:
        raise ValueError(f"tile_shape {tile_shape} must have one entry per axis ({ndim}).")
    if int(overlap) < 1:
        raise ValueError(f"overlap must be at least 1, got {overlap}.")
    _check_stitching_args(beta, overlap_metric, min_overlap, competition_disaffinity, min_size, with_background)
    out_array = _prepare_output(output, shape, job_type)

    # The graph nodes are all ids of the segmentation (a block-wise reduction, no whole-volume pass);
    # their sizes are only needed for the size filter.
    sizes: Optional[np.ndarray] = None
    node_ids = unique(segmentation, return_counts=min_size is not None, num_workers=num_workers,
                      block_shape=tile_shape, job_type=job_type, job_config=job_config, progress=progress)
    if min_size is not None:
        node_ids, sizes = node_ids
        sizes = np.asarray(sizes).astype("uint64")
    node_ids = np.asarray(node_ids).astype("uint64")
    if with_background:
        keep = node_ids != 0
        node_ids, sizes = node_ids[keep], (None if sizes is None else sizes[keep])

    runner = get_runner(job_type, job_config)
    n_tiles = int(get_blocking(shape, tile_shape).number_of_blocks)
    rows_fn = _make_interface_rows(shape, tile_shape, int(overlap), with_background, capture_source(src, job_type))
    parameters = {"evidence": "interface", "shape": list(shape), "tile_shape": list(tile_shape),
                  "overlap": int(overlap), "with_background": bool(with_background)}
    rows = _count_overlaps(runner, rows_fn, n_tiles, src, parameters, overlap_table=overlap_table,
                           reusable=not same_array(src, as_source(out_array)), min_overlap=min_overlap,
                           num_workers=num_workers, job_type=job_type, progress=progress)

    final_ids = _solve_node_labels(rows, node_ids, sizes, beta=beta, overlap_metric=overlap_metric,
                                   min_overlap=min_overlap, competition_disaffinity=competition_disaffinity,
                                   min_size=min_size, n_threads=num_workers)
    labeling = _make_labeling(node_ids, final_ids, int(node_ids.max()) if len(node_ids) else 0, with_background)
    relabel(segmentation, labeling, output=out_array, block_shape=tile_shape, job_type=job_type,
            job_config=job_config, num_workers=num_workers, progress=progress)
    return out_array
