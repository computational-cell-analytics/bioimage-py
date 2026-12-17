"""Block-wise connected-component labeling (multi-stage: label -> merge -> relabel).

The block-wise path runs three :meth:`~bioimage_py.runner.base.Runner.run` calls plus one
in-process reduction, with the labeled volume persisted in the ``output`` source between
stages. This mirrors cluster_tools' connected-components workflow.

Inter-stage data visibility (distributed/slurm): stage N+1 is only launched after every stage-N
task's ``.success`` sentinel is visible, i.e. after all stage-N workers have exited and flushed
their writes. Stage N+1 then reads the output's chunks by direct path (zarr/n5 address a chunk by
key, with no directory listing), so NFS close-to-open consistency guarantees it sees the fresh
data -- the attribute-cache lag that affects sentinel *discovery* does not apply to reads of an
already-named chunk file.
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence, Tuple

import bioimage_cpp as bic
import numpy as np

from ..progress import ProgressLike
from ..runner import get_runner
from ..runner.config import RunnerConfig
from ..sources import Source, SourceLike, as_source
from ..util import BlockDescriptor, ComputeFn, full_roi, get_blocking, is_direct, to_roi
from .relabel import relabel

__all__ = ["label"]


def _binarize(data: np.ndarray, threshold: Optional[float]) -> np.ndarray:
    """Binarize ``data`` by threshold, or interpret it as a boolean foreground mask."""
    if threshold is not None:
        return data > threshold
    return data if data.dtype == np.dtype(bool) else data.astype(bool)


def _resolve_block_shape(src: Source, out: Source,
                         block_shape: Optional[Sequence[int]]) -> Tuple[int, ...]:
    """Resolve the block shape from the explicit value or the input/output chunks."""
    if block_shape is not None:
        return tuple(int(b) for b in block_shape)
    chunks = src.chunks or out.chunks
    if chunks is None:
        raise ValueError("block_shape is required for block-wise labeling of an unchunked array.")
    return tuple(int(c) for c in chunks)


# --- per-block stage functions (built as closures, capturing only picklable values) ----

def _make_stage1(shape: Tuple[int, ...], block_shape: Tuple[int, ...], connectivity: int,
                 threshold: Optional[float], offset_factor: int) -> ComputeFn:
    """Build stage 1: label each block independently and apply a globally-unique offset."""

    def _compute(block: BlockDescriptor, inputs: Sequence[Source], outputs: Sequence[Source],
                 mask: Optional[Source]) -> Optional[np.ndarray]:
        input_, output_ = inputs[0], outputs[0]
        roi = to_roi(block)
        blocking = get_blocking(shape, block_shape)
        block_id = blocking.coordinates_to_block_id([int(c) for c in block.begin])

        binary = _binarize(input_[roi], threshold)
        if mask is not None:
            binary = binary & mask[roi].astype(bool)

        if not binary.any():
            output_[roi] = np.zeros(binary.shape, dtype="uint64")
            return None

        comp = bic.segmentation.label(binary, connectivity=connectivity).astype("uint64", copy=False)
        offset = np.uint64(int(block_id) * int(offset_factor))
        comp[comp != 0] += offset
        output_[roi] = comp
        # Return the block's actual (globally-unique) labels so stage 3 can relabel only
        # over labels that exist, not over the sparse offset space.
        return np.unique(comp[comp != 0])

    return _compute


def _face_offsets(ndim: int, connectivity: int) -> List[Tuple[int, ...]]:
    """Return the in-face neighbor offsets across a block face for the given connectivity.

    Two voxels on opposite sides of a face differ by one along the face axis. They are neighbors
    if at most ``connectivity - 1`` of the other axes differ, each by one.
    """
    return [offset for offset in itertools.product((-1, 0, 1), repeat=ndim - 1)
            if sum(o != 0 for o in offset) <= connectivity - 1]


def _make_stage2(shape: Tuple[int, ...], block_shape: Tuple[int, ...], connectivity: int) -> ComputeFn:
    """Build stage 2: collect label equivalences across lower block faces."""
    ndim = len(shape)
    offsets = _face_offsets(ndim, connectivity)
    # Diagonal neighbors of a face voxel can lie in a block next to the face, also across block
    # edges and corners. One extra voxel along each in-face axis covers them.
    extend = 1 if connectivity > 1 else 0

    def _compute(block: BlockDescriptor, inputs: Sequence[Source], outputs: Sequence[Source],
                 mask: Optional[Source]) -> Optional[np.ndarray]:
        output_ = inputs[0]  # the labeled volume, passed as a read-only input
        blocking = get_blocking(shape, block_shape)
        block_id = blocking.coordinates_to_block_id([int(c) for c in block.begin])

        pairs = []
        for axis in range(ndim):
            if blocking.get_neighbor_id(block_id, axis, True) == -1:  # no lower neighbor
                continue
            b0 = int(block.begin[axis])
            slab_roi = [slice(max(0, int(b) - extend), min(int(s), int(e) + extend))
                        for b, e, s in zip(block.begin, block.end, shape)]
            slab_roi[axis] = slice(b0 - 1, b0 + 1)  # 2-thick slab straddling the boundary
            slab = output_[tuple(slab_roi)]
            lo = tuple(slice(0, 1) if d == axis else slice(None) for d in range(ndim))
            hi = tuple(slice(1, 2) if d == axis else slice(None) for d in range(ndim))
            lower = np.squeeze(slab[lo], axis=axis)  # neighbor side
            upper = np.squeeze(slab[hi], axis=axis)  # this block side
            for offset in offsets:
                # The upper voxel at in-face position p is paired with the lower voxel at p + offset.
                upper_view = tuple(slice(None) if o == 0 else slice(None, -1) if o > 0 else slice(1, None)
                                   for o in offset)
                lower_view = tuple(slice(None) if o == 0 else slice(1, None) if o > 0 else slice(None, -1)
                                   for o in offset)
                labels_a, labels_b = upper[upper_view], lower[lower_view]
                keep = (labels_a != 0) & (labels_b != 0)
                if keep.any():
                    pairs.append(np.stack([labels_a[keep], labels_b[keep]], axis=1).astype("uint64"))

        if not pairs:
            return None
        return np.unique(np.concatenate(pairs, axis=0), axis=0)

    return _compute


def label(
    input: SourceLike,
    output: Optional[SourceLike] = None,
    *,
    threshold: Optional[float] = None,
    connectivity: Optional[int] = None,
    block_shape: Optional[Tuple[int, ...]] = None,
    job_type: str = "local",
    job_config: Optional[RunnerConfig] = None,
    num_workers: int = 1,
    mask: Optional[SourceLike] = None,
    progress: ProgressLike = None,
) -> SourceLike:
    """Label connected components of (optionally thresholded) data, block-wise.

    Unlike the single-pass operations, ``label`` is multi-stage with a global cross-block merge
    (per-block labeling, then a union-find over neighboring components across block borders), so it
    does **not** accept ``block_ids`` or ``resume_from``: a failed run must be re-run whole (it is
    idempotent given the same ``output``).

    Args:
        input: The input data (a numpy/zarr/n5 array or a `Source`).
        output: The ``uint64`` output array to write the labels into. Optional for local
            execution — a numpy array is allocated and returned if omitted; **required** for
            distributed execution.
        threshold: If given, the input is binarized as ``input > threshold``; otherwise the
            input is treated as a binary foreground mask.
        connectivity: Neighbour connectivity in ``[1, ndim]`` (``1`` = orthogonal, ``ndim`` = full).
            Defaults to ``1``.
        block_shape: Shape of the processing blocks. Defaults to the input/output chunk shape;
            required for unchunked data.
        job_type: Execution backend: one of ``"local"``, ``"subprocess"`` or ``"slurm"``.
        job_config: Backend configuration (a `RunnerConfig` / `SlurmConfig`).
        num_workers: Number of parallel workers (threads for ``local``, tasks for distributed
            backends).
        mask: Optional binary mask; values outside the mask are excluded from the foreground.
        progress: The progress display. ``None`` or ``True`` shows a bar, ``False`` shows nothing, and a
            `bioimage_py.progress.Progress` object receives the reports in place of a bar.

    Returns:
        The output array (the provided ``output``, or a newly allocated numpy array), labeled
        with consecutive ids (background stays ``0``).
    """
    src = as_source(input)
    ndim = src.ndim
    conn = 1 if connectivity is None else int(connectivity)
    if not 1 <= conn <= ndim:
        raise ValueError(f"connectivity must be in [1, {ndim}], got {conn}.")

    direct = is_direct(job_type, num_workers, block_shape) and mask is None

    if output is None:
        if job_type != "local":
            raise ValueError(
                f"'output' is required for distributed execution (job_type={job_type!r}); "
                "pass a file-backed (zarr/n5) output array."
            )
        out_array: SourceLike = np.zeros(tuple(src.shape), dtype="uint64")
    else:
        out_array = output

    out = as_source(out_array)
    if out.dtype != np.dtype("uint64"):
        raise ValueError(f"output must have dtype uint64, got {out.dtype}.")

    if direct:
        binary = _binarize(src[full_roi(ndim)], threshold)
        comp = bic.segmentation.label(binary, connectivity=conn).astype("uint64", copy=False)
        out[full_roi(ndim)] = comp
        return out_array

    block_shape = _resolve_block_shape(src, out, block_shape)
    offset_factor = int(np.prod(block_shape))
    blocking = get_blocking(src.shape, block_shape)
    n_blocks = int(blocking.number_of_blocks)
    if (n_blocks * offset_factor) >= int(np.iinfo(np.uint64).max):
        raise ValueError(
            "Label id overflow: number_of_blocks * prod(block_shape) exceeds uint64. "
            "Reduce the block shape or the volume size."
        )

    runner = get_runner(job_type, job_config)

    # Stage 1: label each block independently with a globally-unique offset.
    stage1 = _make_stage1(tuple(src.shape), block_shape, conn, threshold, offset_factor)
    id_results = runner.run(stage1, [input], outputs=[out_array], block_shape=block_shape,
                            mask=mask, num_workers=num_workers, has_return_val=True,
                            name="label-blocks", progress=progress)
    id_arrays = [a for a in id_results if a is not None and len(a)]
    real_labels = np.unique(np.concatenate(id_arrays)) if id_arrays else np.zeros((0,), dtype="uint64")

    # Stage 2: collect label equivalences across lower block faces.
    stage2 = _make_stage2(tuple(src.shape), block_shape, conn)
    pair_results = runner.run(stage2, [out_array], block_shape=block_shape,
                              num_workers=num_workers, has_return_val=True, name="merge-faces", progress=progress)
    pairs = [p for p in pair_results if p is not None]
    assignments = (np.unique(np.concatenate(pairs, axis=0), axis=0)
                   if pairs else np.zeros((0, 2), dtype="uint64"))

    # Stage 3 (in process): union-find merge, then relabel the labels that exist to consecutive ids.
    # The stage-1 offset space is sparse (ids run up to ~voxel count), so the union-find is built over
    # a dense [0..K) compaction of the labels that actually exist -- sized to the component count K,
    # not the max offset id -- keeping this in-process step O(components) rather than O(voxels). Every
    # id in `assignments` exists in `real_labels` (stage 2 only reads what stage 1 wrote), so the
    # compaction covers all pair ids.
    mapping: Dict[int, int] = {0: 0}
    if real_labels.size:
        n_components = int(real_labels.size)
        dense = {int(lab): idx for idx, lab in enumerate(real_labels.tolist())}
        uf = bic.utils.UnionFind(n_components)
        if len(assignments):
            pu = bic.utils.take_dict(dense, np.ascontiguousarray(assignments[:, 0].astype("uint64")))
            pv = bic.utils.take_dict(dense, np.ascontiguousarray(assignments[:, 1].astype("uint64")))
            uf.merge(np.stack([pu, pv], axis=1).astype("uint64"))
        roots = np.asarray(uf.find(np.arange(n_components, dtype="uint64")))
        _, new_ids = np.unique(roots, return_inverse=True)  # consecutive component ranks (0-based)
        for lab, new_id in zip(real_labels.tolist(), new_ids.tolist()):
            mapping[int(lab)] = int(new_id) + 1  # reserve 0 for background

    # Stage 4: apply the mapping in place through the canonical node-label writer (relabel).
    out_array = relabel(out_array, mapping, output=out_array, block_shape=block_shape,
                        job_type=job_type, job_config=job_config, num_workers=num_workers, progress=progress)
    return out_array
