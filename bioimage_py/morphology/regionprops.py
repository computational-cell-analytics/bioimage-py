"""Compute per-object morphology features from a base morphology table."""
from __future__ import annotations

import bisect
import functools
import math
import numbers
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import bioimage_cpp as bic
import numpy as np
import pandas as pd
import pyarrow as pa

from ..progress import ProgressLike
from ..runner import get_runner
from ..runner._diagnostics import load_manifest
from ..runner._work import BatchPlan, BoundaryBatchPlan, RegularBatchPlan
from ..runner.config import RunnerConfig
from ..sources import Source, SourceLike, as_source
from ..tables import (
    TableDataset,
    _describe_parquet_input,
    _iter_parquet_rows,
    _persist_parquet_input_layout,
)
from ..util import check_rerun_args
from ._table_utils import overlapping_paths, resolve_source, source_identity
from .morphology import _axis_names

__all__ = ["regionprops"]

_COST_SCAN_ROWS = 1_000_000
_MAX_UINT64 = int(np.iinfo(np.uint64).max)
_BATCH_COST_MODEL = "bounding_box_voxels_v2"


def _read_table(path: str) -> "pd.DataFrame":
    """Read a serialized table from a ``.csv`` / ``.xlsx`` path."""
    lower = str(path).lower()
    if lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if lower.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table format: {path!r} (use .csv or .xlsx/.xls).")


def _load_table(table: Union[str, "pd.DataFrame"]) -> "pd.DataFrame":
    """Return ``table`` as a DataFrame (pass-through, or read from a path)."""
    if isinstance(table, pd.DataFrame):
        return table
    return _read_table(str(table))


def _required_columns(axes: Sequence[str], *, include_size: bool = False) -> List[str]:
    """The base-morphology columns this op consumes."""
    columns = ["label"]
    if include_size:
        columns.append("size")
    return (columns + [f"com_{a}" for a in axes]
            + [f"bb_min_{a}" for a in axes] + [f"bb_max_{a}" for a in axes])


def _column_arrays(df: "pd.DataFrame", axes: Sequence[str]) -> Dict[str, np.ndarray]:
    """Extract the consumed columns as numpy arrays (built once, indexed by row position).

    Indexing these arrays by position avoids per-object pandas scalar access, which dominates the
    cost when there are many objects. Returns ``label`` (``(N,)``) and ``com`` / ``bb_min`` /
    ``bb_max`` (each ``(N, ndim)``).
    """
    return {
        "label": df["label"].to_numpy(dtype="int64"),
        "com": np.stack([df[f"com_{a}"].to_numpy(dtype="float64") for a in axes], axis=1),
        "bb_min": np.stack([df[f"bb_min_{a}"].to_numpy(dtype="int64") for a in axes], axis=1),
        "bb_max": np.stack([df[f"bb_max_{a}"].to_numpy(dtype="int64") for a in axes], axis=1),
    }


def _surface_area(mask: np.ndarray, resolution: Sequence[float]) -> float:
    """Physical surface area (nm² etc.) of a 3D mask via marching cubes; 0.0 if degenerate."""
    from skimage.measure import marching_cubes, mesh_surface_area
    if not mask.any():
        return 0.0
    # Pad by 1 so border voxels produce closed faces; spacing makes the area physical.
    padded = np.pad(mask, 1).astype("float32")
    try:
        verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=tuple(resolution))
        return float(mesh_surface_area(verts, faces))
    except (RuntimeError, ValueError):
        # Objects too thin/small for a closed surface.
        return 0.0


def _axis_lengths(coords: np.ndarray, spacing: np.ndarray, ndim: int) -> "tuple[float, float]":
    """Major/minor axis lengths (physical) of the inertia-equivalent ellipse/ellipsoid.

    Mirrors scikit-image: the inertia tensor is ``trace(C) * I - C`` for the population covariance
    ``C`` of the (physical) voxel coordinates; the axis lengths derive from its eigenvalues (sorted
    descending). Returns ``(0.0, 0.0)`` for an empty object.
    """
    n = coords.shape[0]
    if n == 0:
        return 0.0, 0.0
    x = coords.astype("float64") * spacing
    xc = x - x.mean(axis=0)
    cov = (xc.T @ xc) / n  # population covariance == central second moments / area.
    inertia = np.trace(cov) * np.eye(ndim) - cov
    ev = np.sort(np.clip(np.linalg.eigvalsh(inertia), 0.0, None))[::-1]  # descending.
    if ndim == 3:
        major = float(np.sqrt(max(0.0, 10.0 * (ev[0] + ev[1] - ev[2]))))
        minor = float(np.sqrt(max(0.0, 10.0 * (-ev[0] + ev[1] + ev[2]))))
        return major, minor
    # 2D (and the nD fallback): the ellipse axes are 4 * sqrt(extreme eigenvalues).
    return float(4.0 * np.sqrt(ev[0])), float(4.0 * np.sqrt(ev[-1]))


def _corrected_centroid(mask: np.ndarray, com_global_vox: np.ndarray, origin: np.ndarray,
                        resolution: Sequence[float]) -> np.ndarray:
    """Return the corrected centroid in physical units.

    Keeps the center-of-mass when it lands inside the object; otherwise uses the deepest-interior
    voxel (argmax of the Euclidean distance transform), then scales to physical units.
    """
    spacing = np.asarray(resolution, dtype="float64")
    if not mask.any():
        return com_global_vox * spacing
    com_local = com_global_vox - origin
    rounded = np.round(com_local).astype(int)
    inside = (np.all(rounded >= 0) and np.all(rounded < np.asarray(mask.shape))
              and bool(mask[tuple(rounded)]))
    if inside:
        centroid_vox = com_global_vox
    else:
        # Deepest-interior point: argmax of the (anisotropic) exact EDT from bioimage_cpp.
        dt = bic.distance.distance_transform(mask.astype("uint8"), sampling=tuple(resolution))
        idx = np.unravel_index(int(np.argmax(dt)), mask.shape)
        centroid_vox = np.asarray(idx, dtype="float64") + origin
    return centroid_vox * spacing


def _compute_object_features(
    seg: Source,
    label: int,
    com: np.ndarray,
    bb_min: np.ndarray,
    bb_max: np.ndarray,
    resolution: Sequence[float],
    ndim: int,
    compute_surface: bool,
) -> tuple:
    res = np.asarray(resolution, dtype="float64")
    crop = np.asarray(seg[tuple(slice(int(lo), int(hi)) for lo, hi in zip(bb_min, bb_max))])
    mask = crop == label
    coords = np.argwhere(mask)
    n_voxels = int(coords.shape[0])
    area = n_voxels * float(np.prod(res))

    bbox_voxels = int(np.prod(bb_max - bb_min))
    major, minor = _axis_lengths(coords, res, ndim)
    extent = (n_voxels / bbox_voxels) if bbox_voxels > 0 else float("nan")
    equivalent_diameter = (
        (2 * ndim * area / np.pi) ** (1.0 / ndim) if area > 0 else 0.0
    )
    surface = _surface_area(mask, resolution) if compute_surface and ndim == 3 else None
    centroid = _corrected_centroid(mask, com, bb_min.astype("float64"), resolution)
    return (n_voxels, area, extent, equivalent_diameter, major, minor, centroid, surface)


def _object_features(index: int, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Compute one feature row for the DataFrame execution path."""
    seg = resolve_source(ctx["seg"])
    axes, ndim = ctx["axes"], ctx["ndim"]
    label = int(ctx["label"][index])
    com = ctx["com"][index]
    bb_min = ctx["bb_min"][index]
    bb_max = ctx["bb_max"][index]
    values = _compute_object_features(
        seg, label, com, bb_min, bb_max, ctx["resolution"], ndim,
        ctx["compute_surface"],
    )
    n_voxels, area, extent, equivalent_diameter, major, minor, centroid, surface = values
    result: Dict[str, Any] = {
        "label": label,
        "n_voxels": n_voxels,
        "area": area,
        "extent": extent,
        "equivalent_diameter_area": equivalent_diameter,
        "axis_major_length": major,
        "axis_minor_length": minor,
    }
    if surface is not None:
        result["surface_area"] = surface
    for a, ax in enumerate(axes):
        result[f"centroid_{ax}"] = float(centroid[a])
    for a, ax in enumerate(axes):
        result[f"bb_min_{ax}"] = int(bb_min[a])
        result[f"bb_max_{ax}"] = int(bb_max[a])
    return result


def _order_columns(axes: Sequence[str], compute_surface: bool, ndim: int) -> List[str]:
    """The fixed output column order: identity, shape features, geometry, then surface."""
    cols = ["label", "n_voxels", "area", "extent", "equivalent_diameter_area",
            "axis_major_length", "axis_minor_length"]
    cols += [f"centroid_{a}" for a in axes]
    cols += [f"bb_min_{a}" for a in axes] + [f"bb_max_{a}" for a in axes]
    if compute_surface and ndim == 3:
        cols.append("surface_area")
    return cols


def _output_schema(
    axes: Sequence[str],
    compute_surface: bool,
    ndim: int,
    include_exclusion_flag: bool = False,
) -> pa.Schema:
    fields = [
        pa.field("label", pa.uint64(), nullable=False),
        pa.field("n_voxels", pa.uint64(), nullable=False),
        pa.field("area", pa.float64(), nullable=False),
        pa.field("extent", pa.float64(), nullable=False),
        pa.field("equivalent_diameter_area", pa.float64(), nullable=False),
        pa.field("axis_major_length", pa.float64(), nullable=False),
        pa.field("axis_minor_length", pa.float64(), nullable=False),
    ]
    fields.extend(pa.field(f"centroid_{axis}", pa.float64(), nullable=False)
                  for axis in axes)
    fields.extend(pa.field(f"bb_min_{axis}", pa.int64(), nullable=False)
                  for axis in axes)
    fields.extend(pa.field(f"bb_max_{axis}", pa.int64(), nullable=False)
                  for axis in axes)
    if compute_surface and ndim == 3:
        fields.append(pa.field("surface_area", pa.float64(), nullable=False))
    if include_exclusion_flag:
        fields.append(pa.field("regionprops_excluded", pa.bool_(), nullable=False))
    return pa.schema(fields)


def _validate_file_table_schema(
    schema: pa.Schema,
    axes: Sequence[str],
    *,
    require_size: bool = False,
) -> None:
    missing = [
        name for name in _required_columns(axes, include_size=require_size)
        if name not in schema.names
    ]
    if missing:
        raise ValueError(
            f"table is missing required columns {missing}; pass the output of "
            "bioimage_py.morphology.morphology."
        )
    integer_columns = ["label"]
    if require_size:
        integer_columns.append("size")
    integer_columns.extend(f"bb_min_{axis}" for axis in axes)
    integer_columns.extend(f"bb_max_{axis}" for axis in axes)
    for name in integer_columns:
        if not pa.types.is_integer(schema.field(name).type):
            raise ValueError(f"table column {name!r} must have an integer type.")
    for axis in axes:
        name = f"com_{axis}"
        column_type = schema.field(name).type
        if not (pa.types.is_integer(column_type) or pa.types.is_floating(column_type)):
            raise ValueError(f"table column {name!r} must have a numeric type.")


def _batch_column(table: pa.Table, name: str, dtype: pa.DataType) -> np.ndarray:
    column = table[name]
    if column.null_count:
        raise ValueError(f"table column {name!r} contains null values.")
    try:
        cast = column.cast(dtype, safe=True)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
        raise ValueError(f"table column {name!r} cannot be converted to {dtype}.") from error
    return cast.to_numpy(zero_copy_only=False)


def _bounding_box_costs(
    table: pa.Table,
    axes: Sequence[str],
    shape: Sequence[int],
    row_offset: int,
) -> np.ndarray:
    """Return checked bounding-box voxel counts for one bounded table chunk."""
    bb_min = np.stack([
        _batch_column(table, f"bb_min_{axis}", pa.int64()) for axis in axes
    ], axis=1)
    bb_max = np.stack([
        _batch_column(table, f"bb_max_{axis}", pa.int64()) for axis in axes
    ], axis=1)
    shape_array = np.asarray(shape, dtype="int64")
    invalid = ((bb_min < 0).any(axis=1) | (bb_max < bb_min).any(axis=1)
               | (bb_max > shape_array).any(axis=1))
    if invalid.any():
        index = int(np.flatnonzero(invalid)[0]) + int(row_offset)
        raise ValueError(f"table row {index} has a bounding box outside the segmentation.")

    extents = (bb_max - bb_min).astype("uint64", copy=False)
    costs = np.ones(table.num_rows, dtype="uint64")
    for axis in range(len(axes)):
        extent = extents[:, axis]
        nonzero = extent != 0
        if np.any(costs[nonzero] > np.uint64(_MAX_UINT64) // extent[nonzero]):
            index = int(np.flatnonzero(
                nonzero & (costs > np.uint64(_MAX_UINT64) // np.maximum(extent, 1))
            )[0]) + int(row_offset)
            raise ValueError(f"table row {index} has a bounding-box cost above uint64.")
        costs *= extent
    return costs


def _extend_cost_boundaries(
    boundaries: List[int],
    completed_costs: List[int],
    costs: np.ndarray,
    row_offset: int,
    target_cost: int,
    max_rows: int,
    batch_cost: int,
) -> int:
    """Greedily extend contiguous cost batches and return the open batch cost."""
    n_rows = len(costs)
    # One prefix sum serves all batches in a window. A cost above the target is clipped to
    # ``target_cost + 1``: this value is above each capacity, so the row never joins a batch.
    # The row limit keeps ``(window_rows + 1) * (target_cost + 1)`` in uint64.
    clip = target_cost + 1
    window_rows = max(1, _MAX_UINT64 // clip - 1)
    window_start = 0
    window_stop = 0
    cumulative = np.empty(0, dtype="uint64")
    position = 0
    while position < n_rows:
        global_position = row_offset + position
        batch_rows = global_position - boundaries[-1]
        if batch_rows == max_rows:
            completed_costs.append(batch_cost)
            boundaries.append(global_position)
            batch_cost = 0
            batch_rows = 0

        cost = int(costs[position])
        if cost > target_cost:
            if batch_rows:
                completed_costs.append(batch_cost)
                boundaries.append(global_position)
                batch_cost = 0
            boundaries.append(global_position + 1)
            completed_costs.append(cost)
            position += 1
            continue

        capacity = target_cost - batch_cost
        if cost > capacity:
            completed_costs.append(batch_cost)
            boundaries.append(global_position)
            batch_cost = 0
            continue

        if position >= window_stop:
            window_start = position
            window_stop = min(n_rows, position + window_rows)
            window = costs[window_start:window_stop]
            if clip <= _MAX_UINT64:
                window = np.minimum(window, np.uint64(clip))
            cumulative = np.cumsum(window, dtype="uint64")
        local = position - window_start
        base = int(cumulative[local - 1]) if local else 0
        take = min(max_rows - batch_rows, window_stop - position)
        accepted = int(np.searchsorted(
            cumulative[local:local + take], np.uint64(base + capacity), side="right",
        ))
        if accepted == 0:
            raise RuntimeError("The cost batch planner did not make progress.")
        batch_cost += int(cumulative[local + accepted - 1]) - base
        position += accepted
        global_position += accepted
        if accepted < take or global_position - boundaries[-1] == max_rows:
            completed_costs.append(batch_cost)
            boundaries.append(global_position)
            batch_cost = 0
    return batch_cost


def _plan_regionprops_cost_batches(
    descriptor: Any,
    axes: Sequence[str],
    shape: Sequence[int],
    rows_per_batch: int,
    target_batch_cost: int,
    max_bbox_voxels: Optional[int] = None,
) -> tuple[BoundaryBatchPlan, tuple[int, ...]]:
    """Plan fine cost batches and retain one estimated cost per batch."""
    columns = ([f"bb_min_{axis}" for axis in axes]
               + [f"bb_max_{axis}" for axis in axes])
    boundaries = [0]
    completed_costs: List[int] = []
    batch_cost = 0
    start = 0
    for record_batch in _iter_parquet_rows(
        descriptor, 0, descriptor.row_count, columns, batch_size=_COST_SCAN_ROWS,
    ):
        table = pa.Table.from_batches([record_batch])
        costs = _bounding_box_costs(table, axes, shape, start)
        if max_bbox_voxels is not None:
            costs = np.where(costs > np.uint64(max_bbox_voxels), 1, costs).astype(
                "uint64", copy=False,
            )
        batch_cost = _extend_cost_boundaries(
            boundaries, completed_costs, costs, start, target_batch_cost,
            rows_per_batch, batch_cost,
        )
        start += table.num_rows
    if start != descriptor.row_count:
        raise ValueError(
            f"Regionprops planning read {start} rows, expected {descriptor.row_count}."
        )
    if boundaries[-1] != descriptor.row_count:
        boundaries.append(descriptor.row_count)
        completed_costs.append(batch_cost)
    plan = BoundaryBatchPlan(tuple(boundaries))
    if len(completed_costs) != len(plan):
        raise RuntimeError("Regionprops planning produced inconsistent batch costs.")
    return plan, tuple(completed_costs)


def _plan_regionprops_batches(
    descriptor: Any,
    axes: Sequence[str],
    shape: Sequence[int],
    rows_per_batch: int,
    target_batch_cost: int,
) -> BoundaryBatchPlan:
    """Plan deterministic cost-bounded compute batches."""
    return _plan_regionprops_cost_batches(
        descriptor, axes, shape, rows_per_batch, target_batch_cost,
    )[0]


def _group_cost_batches(
    plan: BoundaryBatchPlan,
    costs: Sequence[int],
    target_part_count: int,
) -> BoundaryBatchPlan:
    """Combine fine batches into cost-balanced contiguous durable parts."""
    n_batches = len(plan)
    n_parts = min(int(target_part_count), n_batches)
    if n_parts == n_batches:
        return plan
    if n_parts == 0:
        return BoundaryBatchPlan((0,))
    if len(costs) != n_batches:
        raise ValueError("Fine batch costs do not match the batch plan.")

    cumulative = []
    total = 0
    for cost in costs:
        total += int(cost)
        cumulative.append(total)
    selected = [0]
    previous = 0
    for part_index in range(1, n_parts):
        if total:
            target = (total * part_index + n_parts - 1) // n_parts
            fine_index = bisect.bisect_left(cumulative, target) + 1
        else:
            fine_index = (n_batches * part_index) // n_parts
        fine_index = max(previous + 1, fine_index)
        fine_index = min(fine_index, n_batches - (n_parts - part_index))
        selected.append(int(plan.boundaries[fine_index]))
        previous = fine_index
    selected.append(int(plan.boundaries[-1]))
    return BoundaryBatchPlan(tuple(selected))


def _regionprops_output_table(
    table: pa.Table,
    *,
    ctx: Dict[str, Any],
    row_offset: int,
) -> pa.Table:
    axes = ctx["axes"]
    ndim = ctx["ndim"]

    labels = _batch_column(table, "label", pa.uint64()).astype("uint64", copy=False)
    com = np.stack([
        _batch_column(table, f"com_{axis}", pa.float64()) for axis in axes
    ], axis=1)
    bb_min = np.stack([
        _batch_column(table, f"bb_min_{axis}", pa.int64()) for axis in axes
    ], axis=1)
    bb_max = np.stack([
        _batch_column(table, f"bb_max_{axis}", pa.int64()) for axis in axes
    ], axis=1)
    if not np.isfinite(com).all():
        index = int(np.flatnonzero(~np.isfinite(com).all(axis=1))[0]) + row_offset
        raise ValueError(f"table row {index} has a non-finite center of mass.")

    seg = resolve_source(ctx["seg"])
    costs = _bounding_box_costs(table, axes, seg.shape, row_offset)
    threshold = ctx["max_bbox_voxels"]
    excluded = (
        np.zeros(table.num_rows, dtype=bool)
        if threshold is None else costs > np.uint64(threshold)
    )

    row_count = int(table.num_rows)
    n_voxels = np.empty(row_count, dtype="uint64")
    area = np.empty(row_count, dtype="float64")
    extent = np.empty(row_count, dtype="float64")
    equivalent_diameter = np.empty(row_count, dtype="float64")
    major = np.empty(row_count, dtype="float64")
    minor = np.empty(row_count, dtype="float64")
    centroid = np.empty((row_count, ndim), dtype="float64")
    surface = (np.empty(row_count, dtype="float64")
               if ctx["compute_surface"] and ndim == 3 else None)

    for index in np.flatnonzero(~excluded):
        values = _compute_object_features(
            seg, int(labels[index]), com[index], bb_min[index], bb_max[index],
            ctx["resolution"], ndim, ctx["compute_surface"],
        )
        (n_voxels[index], area[index], extent[index], equivalent_diameter[index],
         major[index], minor[index], centroid[index], surface_value) = values
        if surface is not None:
            surface[index] = surface_value

    if np.any(excluded):
        sizes = _batch_column(table, "size", pa.uint64()).astype("uint64", copy=False)
        n_voxels[excluded] = sizes[excluded]
        area[excluded] = (
            sizes[excluded].astype("float64") * float(np.prod(ctx["resolution"]))
        )
        extent[excluded] = np.divide(
            sizes[excluded],
            costs[excluded],
            out=np.full(int(excluded.sum()), np.nan, dtype="float64"),
            where=costs[excluded] > 0,
        )
        equivalent_diameter[excluded] = np.where(
            area[excluded] > 0,
            (2 * ndim * area[excluded] / np.pi) ** (1.0 / ndim),
            0.0,
        )
        major[excluded] = np.nan
        minor[excluded] = np.nan
        centroid[excluded] = np.nan
        if surface is not None:
            surface[excluded] = np.nan

    columns: Dict[str, Any] = {
        "label": labels,
        "n_voxels": n_voxels,
        "area": area,
        "extent": extent,
        "equivalent_diameter_area": equivalent_diameter,
        "axis_major_length": major,
        "axis_minor_length": minor,
    }
    columns.update({f"centroid_{axis}": centroid[:, index]
                    for index, axis in enumerate(axes)})
    columns.update({f"bb_min_{axis}": bb_min[:, index]
                    for index, axis in enumerate(axes)})
    columns.update({f"bb_max_{axis}": bb_max[:, index]
                    for index, axis in enumerate(axes)})
    if surface is not None:
        columns["surface_area"] = surface
    if ctx["include_exclusion_flag"]:
        columns["regionprops_excluded"] = excluded
    return pa.table(columns, schema=_output_schema(
        axes, ctx["compute_surface"], ndim, ctx["include_exclusion_flag"],
    ))


def _regionprops_batch(batch: Any, writer: Any, *, ctx: Dict[str, Any]) -> None:
    axes = ctx["axes"]
    required = _required_columns(
        axes, include_size=ctx["max_bbox_voxels"] is not None,
    )
    row_offset = int(batch.start)
    for record_batch in _iter_parquet_rows(
        ctx["table"], batch.start, batch.stop, required,
        batch_size=ctx["rows_per_batch"],
    ):
        table = pa.Table.from_batches([record_batch])
        chunk_boundaries = (0, table.num_rows)
        if ctx["target_batch_cost"] is not None:
            costs = _bounding_box_costs(table, axes, ctx["shape"], row_offset)
            threshold = ctx["max_bbox_voxels"]
            if threshold is not None:
                costs = np.where(costs > np.uint64(threshold), 1, costs).astype(
                    "uint64", copy=False,
                )
            boundaries = [0]
            completed_costs: List[int] = []
            open_cost = _extend_cost_boundaries(
                boundaries, completed_costs, costs, 0,
                ctx["target_batch_cost"], ctx["rows_per_batch"], 0,
            )
            if boundaries[-1] != table.num_rows:
                boundaries.append(table.num_rows)
                completed_costs.append(open_cost)
            chunk_boundaries = tuple(boundaries)
        for start, stop in zip(chunk_boundaries[:-1], chunk_boundaries[1:]):
            writer.append(_regionprops_output_table(
                table.slice(start, stop - start),
                ctx=ctx,
                row_offset=row_offset + start,
            ))
        row_offset += table.num_rows
    if row_offset != batch.stop:
        raise ValueError(
            f"Batch {batch.batch_id} read {row_offset - batch.start} rows, "
            f"expected {batch.size}."
        )


def _write_table(out: "pd.DataFrame", output_path: str) -> None:
    """Write the result table to a ``.csv`` / ``.xlsx`` path (creating parent dirs)."""
    parent = os.path.dirname(os.path.abspath(str(output_path)))
    if parent:
        os.makedirs(parent, exist_ok=True)
    lower = str(output_path).lower()
    if lower.endswith((".xlsx", ".xls")):
        out.to_excel(output_path, index=False)
    elif lower.endswith(".csv"):
        out.to_csv(output_path, index=False)
    else:
        raise ValueError(f"Unsupported output format: {output_path!r} (use .csv or .xlsx/.xls).")


def _dataframe_regionprops(
    src: Source,
    table: Union[str, "pd.DataFrame"],
    *,
    resolution: Sequence[float],
    compute_surface: bool,
    output_path: Optional[str],
    num_workers: int,
    job_type: str,
    name: str,
    job_config: Optional[RunnerConfig],
    item_ids: Optional[Sequence[int]],
    resume_from: Optional[str],
    pre_cleanup: Optional[Callable[[str], None]],
    progress: ProgressLike = None,
) -> "pd.DataFrame":
    ndim = src.ndim
    axes = _axis_names(ndim)
    df = _load_table(table)
    missing = [column for column in _required_columns(axes) if column not in df.columns]
    if missing:
        raise ValueError(
            f"table is missing required columns {missing}; pass the output of "
            "bioimage_py.morphology.morphology (label / com_* / bb_min_* / bb_max_*)."
        )

    n_items = len(df)
    if n_items == 0:
        columns = _order_columns(axes, compute_surface, ndim)
        return pd.DataFrame({column: pd.Series(dtype="float64") for column in columns})

    seg_arg: Any = src
    if job_type != "local":
        try:
            seg_arg = src.to_spec()
        except ValueError as error:
            raise ValueError(
                f"Distributed regionprops requires a file-backed segmentation. {error}"
            ) from error

    ctx = {
        "seg": seg_arg,
        "resolution": resolution,
        "axes": tuple(axes),
        "ndim": ndim,
        "compute_surface": bool(compute_surface),
        **_column_arrays(df, axes),
    }
    runner = get_runner(job_type, job_config)
    results = runner.map(
        functools.partial(_object_features, ctx=ctx),
        n_items,
        item_ids=item_ids,
        resume_from=resume_from,
        num_workers=num_workers,
        has_return_val=True,
        name=name,
        pre_cleanup=pre_cleanup,
        progress=progress,
    )
    out = pd.DataFrame(results)
    out = out[_order_columns(axes, compute_surface, ndim)].sort_values("label")
    out = out.reset_index(drop=True)
    if output_path is not None:
        _write_table(out, output_path)
    return out


def _file_backed_regionprops(
    src: Source,
    table: Any,
    *,
    resolution: Sequence[float],
    compute_surface: bool,
    output_table: Union[str, os.PathLike[str]],
    rows_per_batch: int,
    target_batch_cost: Optional[int],
    target_part_count: Optional[int],
    max_bbox_voxels: Optional[int],
    include_exclusion_flag: bool,
    provenance: Optional[Mapping[str, Any]],
    num_workers: int,
    job_type: str,
    name: str,
    job_config: Optional[RunnerConfig],
    resume_from: Optional[str],
    pre_cleanup: Optional[Callable[[str], None]],
    progress: ProgressLike = None,
) -> TableDataset:
    if isinstance(rows_per_batch, bool) or not isinstance(rows_per_batch, numbers.Integral):
        raise TypeError("rows_per_batch must be an integer.")
    rows_per_batch = int(rows_per_batch)
    if rows_per_batch <= 0:
        raise ValueError("rows_per_batch must be positive.")
    if target_batch_cost is not None:
        if (isinstance(target_batch_cost, bool)
                or not isinstance(target_batch_cost, numbers.Integral)):
            raise TypeError("target_batch_cost must be an integer or None.")
        target_batch_cost = int(target_batch_cost)
        if target_batch_cost <= 0:
            raise ValueError("target_batch_cost must be positive.")
        if target_batch_cost > _MAX_UINT64:
            raise ValueError("target_batch_cost must fit in uint64.")
    if target_part_count is not None:
        if (isinstance(target_part_count, bool)
                or not isinstance(target_part_count, numbers.Integral)):
            raise TypeError("target_part_count must be an integer or None.")
        target_part_count = int(target_part_count)
        if target_part_count <= 0:
            raise ValueError("target_part_count must be positive.")
    if max_bbox_voxels is not None:
        if (isinstance(max_bbox_voxels, bool)
                or not isinstance(max_bbox_voxels, numbers.Integral)):
            raise TypeError("max_bbox_voxels must be an integer or None.")
        max_bbox_voxels = int(max_bbox_voxels)
        if max_bbox_voxels <= 0:
            raise ValueError("max_bbox_voxels must be positive.")
        if max_bbox_voxels > _MAX_UINT64:
            raise ValueError("max_bbox_voxels must fit in uint64.")
    if not isinstance(include_exclusion_flag, bool):
        raise TypeError("include_exclusion_flag must be a boolean.")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise TypeError("provenance must be a mapping or None.")

    runner = get_runner(job_type, job_config)
    try:
        seg_spec = src.to_spec()
    except ValueError as error:
        raise ValueError(
            f"File-backed regionprops requires a reopenable segmentation. {error}"
        ) from error

    axes = tuple(_axis_names(src.ndim))
    required_columns = _required_columns(
        axes, include_size=max_bbox_voxels is not None,
    )
    table_descriptor, table_schema, table_identity, table_parts = _describe_parquet_input(
        table, required_columns,
    )
    _validate_file_table_schema(
        table_schema, axes, require_size=max_bbox_voxels is not None,
    )
    output_path = os.path.abspath(os.fspath(output_table))
    if overlapping_paths(output_path, table_descriptor.path):
        raise ValueError("output_table must not contain or overwrite the input table.")

    stored_sink = None
    if resume_from is not None:
        manifest = load_manifest(resume_from, expected_backend=job_type.lower())
        stored_sink = manifest.get("result_sink")
        if not isinstance(stored_sink, dict):
            raise ValueError("The resumed run has no table result sink.")
        if os.path.abspath(str(stored_sink.get("path", ""))) != output_path:
            raise ValueError("output_table does not match the resumed run result sink.")

    output_schema = _output_schema(
        axes, compute_surface, src.ndim, include_exclusion_flag,
    )
    parameters = {
        "resolution": [float(value) for value in resolution],
        "compute_surface": bool(compute_surface),
        "axes": list(axes),
        "rows_per_batch": rows_per_batch,
        "target_part_count": target_part_count,
        "max_bbox_voxels": max_bbox_voxels,
        "include_exclusion_flag": include_exclusion_flag,
        "provenance": dict(provenance or {}),
    }
    if target_batch_cost is not None:
        parameters.update({
            "target_batch_cost": target_batch_cost,
            "batch_cost_model": _BATCH_COST_MODEL,
        })
    dataset = TableDataset.create(
        output_path,
        schema=output_schema,
        schema_version=4,
        operation="regionprops",
        operation_version="4",
        input_identities={
            "segmentation": source_identity(seg_spec, src),
            "base_table": table_identity,
        },
        parameters=parameters,
    )
    table_descriptor = _persist_parquet_input_layout(
        table_descriptor, table_schema, table_parts, dataset.path,
    )
    if dataset._dataset_record().get("work_plan") is None:
        batches: BatchPlan
        if target_batch_cost is None:
            fine = RegularBatchPlan(table_descriptor.row_count, rows_per_batch)
            if target_part_count is None or len(fine) <= target_part_count:
                batches = fine
            elif table_descriptor.row_count == 0:
                batches = RegularBatchPlan(0, rows_per_batch)
            else:
                part_rows = max(
                    1, math.ceil(table_descriptor.row_count / target_part_count),
                )
                batches = RegularBatchPlan(table_descriptor.row_count, part_rows)
        else:
            fine, costs = _plan_regionprops_cost_batches(
                table_descriptor, axes, src.shape, rows_per_batch, target_batch_cost,
                max_bbox_voxels,
            )
            batches = (
                fine if target_part_count is None
                else _group_cost_batches(fine, costs, target_part_count)
            )
        dataset._bind_batches(batches)
    else:
        batches = dataset._batch_plan()
    if stored_sink is not None and stored_sink != dataset._descriptor():
        raise ValueError("The resumed run uses an incompatible table result sink.")

    ctx = {
        "seg": src if job_type == "local" else seg_spec,
        "table": table_descriptor,
        "resolution": tuple(float(value) for value in resolution),
        "axes": axes,
        "ndim": src.ndim,
        "compute_surface": bool(compute_surface),
        "shape": tuple(int(value) for value in src.shape),
        "rows_per_batch": rows_per_batch,
        "target_batch_cost": target_batch_cost,
        "max_bbox_voxels": max_bbox_voxels,
        "include_exclusion_flag": include_exclusion_flag,
    }
    batch_arguments: Dict[str, Any]
    if isinstance(batches, RegularBatchPlan):
        batch_arguments = {
            "n_items": batches.n_items,
            "batch_size": batches.batch_size,
        }
    else:
        batch_arguments = {"batch_boundaries": batches.boundaries}
    return runner.map_batches(
        functools.partial(_regionprops_batch, ctx=ctx),
        num_workers=num_workers,
        name=name,
        pre_cleanup=pre_cleanup,
        resume_from=resume_from,
        result_sink=dataset,
        progress=progress,
        **batch_arguments,
    )


def regionprops(
    input: SourceLike,
    table: Union[str, os.PathLike[str], "pd.DataFrame", TableDataset],
    *,
    resolution: Optional[Sequence[float]] = None,
    compute_surface: bool = False,
    output_path: Optional[str] = None,
    output_table: Optional[Union[str, os.PathLike[str]]] = None,
    rows_per_batch: int = 100_000,
    target_batch_cost: Optional[int] = None,
    target_part_count: Optional[int] = None,
    max_bbox_voxels: Optional[int] = None,
    include_exclusion_flag: bool = False,
    provenance: Optional[Mapping[str, Any]] = None,
    num_workers: int = 1,
    job_type: str = "local",
    job_config: Optional[RunnerConfig] = None,
    item_ids: Optional[Sequence[int]] = None,
    resume_from: Optional[str] = None,
    pre_cleanup: Optional[Callable[[str], None]] = None,
    progress: ProgressLike = None,
) -> Union["pd.DataFrame", TableDataset]:
    """Compute per-object features for a labeled image.

    Set ``output_table`` to use bounded Parquet batches. Without ``output_table``, the function
    returns the existing label-sorted DataFrame.

    Args:
        input: Integer label image. File-backed output requires a reopenable source.
        table: Base morphology table. The DataFrame path accepts DataFrames, CSV, and XLSX.
            The file-backed path accepts `TableDataset` handles and Parquet paths.
        resolution: Physical voxel size in array-axis order. The default is one for each axis.
        compute_surface: Add 3D marching-cubes surface area.
        output_path: Write the DataFrame result to CSV or XLSX.
        output_table: Write a partitioned Parquet dataset to this directory.
        rows_per_batch: Maximum input rows in each file-backed batch.
        target_batch_cost: Optional target bounding-box voxel count per file-backed batch.
            Objects above the target form one-row batches. The row limit still applies.
        target_part_count: Combine compute batches into at most this many durable parts.
        max_bbox_voxels: Skip segmentation reads above this bounding-box size and write
            fallback values from the base table.
        include_exclusion_flag: Add ``regionprops_excluded`` to the file-backed output.
        provenance: Optional canonical-JSON metadata included in the output dataset identity.
        num_workers: Local threads or distributed worker concurrency.
        job_type: Execution backend.
        job_config: Runner configuration.
        item_ids: DataFrame-path row indices to process. Do not use with ``output_table``.
        resume_from: Preserved distributed run folder.
        pre_cleanup: Callback that runs before distributed temporary-folder cleanup.
        progress: The progress display. ``None`` or ``True`` shows a bar, ``False`` shows nothing, and a
            `bioimage_py.progress.Progress` object receives the reports in place of a bar.

    Returns:
        A DataFrame, or a `TableDataset` when ``output_table`` is set.
    """
    job_type = job_type.lower()
    check_rerun_args(job_type, resume_from, item_ids, subset_name="item_ids")
    name = "regionprops"
    src = as_source(input)
    if not np.issubdtype(np.dtype(src.dtype), np.integer):
        raise ValueError(f"regionprops expects an integer label image, got dtype {src.dtype}.")
    ndim = src.ndim

    if resolution is None:
        resolution = tuple(1.0 for _ in range(ndim))
    else:
        resolution = tuple(float(r) for r in resolution)
        if len(resolution) != ndim:
            raise ValueError(f"resolution {resolution} does not match the input ndim {ndim}.")
    if output_table is not None:
        if output_path is not None:
            raise ValueError("output_path and output_table are mutually exclusive.")
        if item_ids is not None:
            raise ValueError("item_ids is not supported with output_table.")
        return _file_backed_regionprops(
            src,
            table,
            resolution=resolution,
            compute_surface=compute_surface,
            output_table=output_table,
            rows_per_batch=rows_per_batch,
            target_batch_cost=target_batch_cost,
            target_part_count=target_part_count,
            max_bbox_voxels=max_bbox_voxels,
            include_exclusion_flag=include_exclusion_flag,
            provenance=provenance,
            num_workers=num_workers,
            job_type=job_type,
            name=name,
            job_config=job_config,
            resume_from=resume_from,
            pre_cleanup=pre_cleanup,
            progress=progress,
        )
    if isinstance(table, TableDataset):
        raise ValueError("A TableDataset input requires output_table.")
    if target_batch_cost is not None:
        raise ValueError("target_batch_cost requires output_table.")
    if target_part_count is not None:
        raise ValueError("target_part_count requires output_table.")
    if max_bbox_voxels is not None:
        raise ValueError("max_bbox_voxels requires output_table.")
    if include_exclusion_flag:
        raise ValueError("include_exclusion_flag requires output_table.")
    if provenance is not None:
        raise ValueError("provenance requires output_table.")
    return _dataframe_regionprops(
        src,
        table,
        resolution=resolution,
        compute_surface=compute_surface,
        output_path=output_path,
        num_workers=num_workers,
        job_type=job_type,
        name=name,
        job_config=job_config,
        item_ids=item_ids,
        resume_from=resume_from,
        pre_cleanup=pre_cleanup,
        progress=progress,
    )
