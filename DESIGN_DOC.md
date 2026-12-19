# Design document

The goal of this repository is to make image analysis algorithms scalable --- and seamlessly switch between local and distributed execution on HPC or other backends.

This project is meant as an evolution of [elf](https://github.com/constantinpape/elf) and [cluster-tools](https://github.com/constantinpape/cluster_tools), providing similar functionality but in a significantly more scalable, convenient, and robust fashion.
To implement the underlying algorithms use standard scientific Python libraries (numpy, pandas, scipy, scikit-image, etc.) and [bioimage-cpp](https://github.com/computational-cell-analytics/bioimage-cpp). Prefer using the latter if it offers the required functionality.

The algorithms we implement are generally block-wise processing of (large) image data.
They should keep a fall-back for direct application of the respective algorithm so that the same function can be used for 'every day tasks'.
See details below.

## Sources / data specification

A `Source` is the unit of data the runner reads from and writes to. It is a thin, **serializable** description of how to obtain (or reopen) an array, plus array-like access:

- `__getitem__(index)` / `__setitem__(index, value)` — read/write a region of interest. The index is a numpy-style basic index (int / slice / ellipsis / tuple); the base class normalizes it to a full tuple of in-bounds slices and squeezes integer-indexed axes, then delegates to each source's `_getitem(roi)` / `_setitem(roi, value)`, which always receive a full tuple of slices.
- `shape`, `dtype`, and (where applicable) `chunks` and `shards` — metadata needed for blocking and write-alignment.
- `to_spec()` / `from_spec(spec)` — a serializable round-trip (path, internal path, storage options, …) so a worker on another node can reopen the same data. For distributed jobs this is what gets shipped, not the live handle.

**Users should rarely construct a `Source` themselves.** The public functions accept a `SourceLike`, and the runner converts it internally via a dispatch function:

```python
SourceLike = Union[Source, np.ndarray, "zarr.Array", "z5py.Dataset", ...]

def as_source(obj: SourceLike) -> Source:
    """Convert a supported object into a Source. Idempotent on Source inputs.

    Dispatches on type via a registry. Third parties can register converters for
    their own array types. A Source passed in is returned unchanged, which is the
    escape hatch for full control (custom storage options, S3 credentials, wrappers).
    """
```

This keeps the common case trivial — the user passes a zarr/n5 array and never sees `Source` — while still allowing power users to pass an explicit `Source` when they need to.

Conversion rules of note:
- A `numpy.ndarray` converts to an in-memory source. Its `to_spec()` raises a clear error, since an in-memory array cannot be reopened on another node. This is what enforces the "numpy arrays are local-execution only" rule, with an actionable message.
- Passing strings / file paths is currently not supported (it may be added later). A bare path is ambiguous: a zarr/n5 container typically holds multiple internal arrays (and groups / resolution levels), so "open the array at this path" is underspecified. Until we decide how to resolve that, callers open the array themselves and pass the handle.

Wrappers (on-the-fly transforms) are `Source`s that wrap another `Source`; see the wrapper section below.

## Runner

The core element is a flexible runner implementation that can dispatch to local execution (a thread pool), to local subprocesses (the `subprocess` backend), or to a distributed scheduler (slurm; more may be added). It is implemented with a `Runner` class hierarchy (an abstract base class + implementations for the different runners). The `subprocess` backend runs the *full* distributed protocol — cloudpickle payload, generated harness, per-task result/sentinel files — but launches tasks locally with no scheduler, so the local/distributed parity can be tested in CI and slurm becomes a thin layer on top (see "Implementing the slurm runner").

### Calling convention for the per-block function

The runner calls the per-block function defined for the specific algorithm with a fixed keyword signature, so there is no fragile dependency on argument count or order:

```python
def _compute(block, inputs, outputs, mask):
    # block:   a block descriptor from bioimage_cpp.utils -- a Block, or a BlockWithHalo
    #          when the operation requested a halo (see below).
    # inputs:  tuple of opened Sources (read).
    # outputs: tuple of opened Sources (write); empty when there is nothing to write.
    # mask:    an opened Source or None.
    ...
```

The block descriptor comes from `bioimage_cpp.utils` (the blocking utilities `Blocking`, `Block`, `BlockWithHalo`). The runner builds a `Blocking` over the array and, per block id, hands `_compute` one of two descriptors depending on whether the operation requested a halo:

- **No halo** (reductions like `max`, per-pixel ops): `block` is a `Block`, carrying the coordinate lists `block.begin`, `block.end`, `block.shape`, `block.ndim`. Read and write this one region.
- **With halo** (filters, distance transforms, watershed, connected components): `block` is a `BlockWithHalo` exposing three `Block`s — `block.outer_block` (the read region, extended by the halo and clipped to the array), `block.inner_block` (the write region, no overlap, in global coordinates), and `block.inner_block_local` (the inner block expressed relative to the outer block, used to crop the result before writing). The pattern is: read `inputs[i][to_roi(block.outer_block)]`, compute on the padded array, then `outputs[j][to_roi(block.inner_block)] = result[to_roi(block.inner_block_local)]`.

A `Block` has no `roi`/slice member — it carries `begin`/`end` coordinate lists. While a `Source` does accept numpy-style basic indices (normalized to slices internally), it does **not** accept a `Block`, so the compute function converts the block explicitly with a small helper `to_roi(block) -> Tuple[slice, ...]` (`tuple(slice(b, e) for b, e in zip(block.begin, block.end))`) and indexes with the result, e.g. `input_[to_roi(block)]`. Keeping the conversion in the compute function (rather than overloading `Source` to accept a `Block`) keeps it explicit which region (outer / inner / inner-local) is being indexed, which matters for halo ops where the same function touches all three.

There are two **orthogonal** output channels, and a given function may use either or both:
- **Output sources** (`outputs`): large array results written in place to storage. These never travel back to the master.
- **Return value** (`has_return_val=True`): a value per block. Without a reducer, the runner returns an ordered list and uses memory proportional to the block count. With a `Reducer`, each worker combines a durable batch into one small accumulator. The orchestrator merges these accumulators in batch order with bounded memory.

Reducer mode supports read-only jobs. It does not support output sources. The reducer creates a new
identity accumulator, adds one logical result, merges two accumulators, and converts the complete
accumulator to the public result. Merge must be associative. The runner preserves logical order, so
merge does not need to be commutative.

### Runner configuration

`job_config` is a typed dataclass rather than an opaque dict, so it can be validated and documented:

```python
@dataclass
class RunnerConfig:
    poll_interval: float = 10.0  # seconds between status polls (distributed runners).

@dataclass
class SlurmConfig(RunnerConfig):
    partition: Optional[str] = None
    time: Optional[str] = None
    mem: Optional[str] = None
    cpus_per_task: int = 1
    gpus: int = 0
    account: Optional[str] = None
    qos: Optional[str] = None
    constraint: Optional[str] = None
    # How to set up the environment in the generated job script (shebang / activation).
    # The package and all dependencies must be importable on the compute node.
    shebang: Optional[str] = None
```

### Serializing the computation

The per-block function and its (small) bound arguments are serialized with **`cloudpickle`**. cloudpickle captures the function *by value*, including its closure (free variables, module-level helpers, constants), so locally-defined functions just work as long as the libraries they reference are installed in the worker environment (they are — it is the same package/env).

For debuggability we write a human-readable artifact next to the payload: a best-effort `inspect.getsource(fn)` dump (and the call metadata) in the job temp folder. Correctness never depends on it; it is only there to make a failed job easy to inspect.

To guard against version skew, the payload is stamped with the Python (major, minor) version plus the `numpy` and `bioimage_cpp` `__version__`. It is validated before running — by each worker, and by a reattaching orchestrator before it unpickles and reduces the per-block results locally. A **major**-version mismatch fails loudly and early; a differing minor/patch under a matching major (or a version that cannot be parsed) only warns, so routine patch drift does not block a run. (Stamping a fuller environment/library hash is a possible later hardening.)

### Validation in `run()`

Before dispatching, `run()` validates the job and fails early with actionable errors:

- **Shape consistency.** The mask and all inputs must describe the same shape (so a single block indexes them consistently). A mask at a different resolution is brought onto the input grid with an up-/down-sampling wrapper that *reports the wrapped (effective) shape* — so the check is simply "do the reported shapes match"; it does not special-case resolution. Outputs are allowed to differ in shape from the inputs (e.g. a downsampled output), and are blocked on their own grid.
- **Write safety (implemented as a conservative guard).** When there are `outputs`, `run()` must guarantee concurrency-safe writes. zarr/n5 are safe for concurrent writes to *different* chunks / shards but corrupt on concurrent writes to the *same* chunk / shard. The rule: the output write-blocks (`block.inner_block` under a halo, otherwise the block itself) must align to the output's chunk grid so that each chunk is written by exactly one block. `run()` currently validates that, for any chunked output, the block shape is a multiple of the output chunk shape, and raises otherwise. An axis that a single block covers (block length >= axis length) is exempt: every block spans all chunks along it, so it cannot be the axis along which two blocks split a chunk. Auto-deriving a safe block shape (instead of raising) remains a future improvement. *Latent gap (deferred):* the guard validates only the block *shape* against the chunk grid, not a `roi` *offset*'s alignment to it — a `roi` whose origin is not chunk-aligned would shift every write-block off the chunk grid and let two blocks share an edge chunk. This is harmless today because no op passes `roi=`, but the offset alignment must be added to `_validate_write_safety` before any op does.

### Optimization: skipping empty blocks (later)

For a sparse mask, many blocks are fully outside the mask and produce nothing. Pre-computing a block↔mask coverage map and only scheduling the non-empty blocks can be a large speedup. This is a *possible later optimization*, not part of the initial design, and it is not quite trivial: computing the coverage is itself a block-wise pass over the (potentially large) mask, so on slurm it may require submitting an extra preparatory job before the main array job (or folding coverage into a prior stage's output). Worth noting now so the block-scheduling logic leaves room for a pre-filter on `block_ids`.

### Example: computing the max

Below is a simple example for how the implementation for computing the max could look based on this design.

```python
import numpy as np


# This defines the per-block computation. `block` is a bioimage_cpp.utils.Block (no halo needed);
# to_roi turns it into a tuple of slices that indexes the sources.
def _compute(block, inputs, outputs, mask):
    input_ = inputs[0]
    roi = to_roi(block)
    if mask is None:
        return np.max(input_[roi])
    block_mask = mask[roi].astype(bool)
    mask_sum = block_mask.sum()
    if mask_sum == 0:  # Nothing is in the mask -> return early, without ever reading the input.
        return None
    if mask_sum == block_mask.size:  # Everything is in the mask, we don't need to apply it.
        return np.max(input_[roi])
    return np.max(input_[roi][block_mask])


class _MaximumReducer:
    def initial(self):
        return None

    def update(self, accumulator, value):
        return self.merge(accumulator, value)

    def merge(self, left, right):
        if left is None:
            return right
        if right is None:
            return left
        return np.maximum(left, right)

    def finalize(self, accumulator):
        return accumulator


def max(
    input: SourceLike,  # Any source-like object; numpy arrays restrict execution to local.
    num_workers: int = 1,  # Number of parallel workers.
    block_shape: Optional[Tuple[int, ...]] = None,  # Block shape; if None and single worker, compute directly.
    job_type: str = "local",  # 'local', 'subprocess', or 'slurm'.
    job_config: Optional[RunnerConfig] = None,  # Runner configuration, especially for slurm.
    mask: Optional[SourceLike] = None,  # Optional binary mask; only values within the mask are considered.
    block_ids: Optional[Sequence[int]] = None,  # Restrict to these blocks; relevant for re-running failed jobs.
) -> np.float64:
    """Compute the maximum value of an array, optionally restricted to a mask.

    Args:
        input: The input data.
        num_workers: The number of parallel workers.
        block_shape: The block shape for block-wise processing.
        job_type: The execution backend, 'local' or 'slurm'.
        job_config: Backend configuration.
        mask: Optional binary mask.
        block_ids: Optional subset of blocks to process.

    Returns:
        The maximum value.
    """
    # Direct computation (no blocking) is only valid for the trivial local single-worker case
    # and does not support masks or block subsetting.
    if job_type == "local" and num_workers == 1 and block_shape is None:
        if mask is not None or block_ids is not None:
            raise ValueError("Direct computation does not support 'mask' or 'block_ids'.")
        return np.max(as_source(input)[:])

    # get_runner returns the local or slurm runner depending on job_type. The number of inputs and
    # outputs is derived from the arguments to run(), so there is no separate counts step.
    runner = get_runner(job_type, config=job_config)

    # run() reduces block results in durable batches and returns the final maximum.
    result = runner.run(
        function=_compute,
        inputs=[input],
        outputs=[],
        num_workers=num_workers,
        block_shape=block_shape,
        mask=mask,
        block_ids=block_ids,
        has_return_val=True,
        name="Compute max",
        reducer=_MaximumReducer(),
    )

    if result is None:  # Everything was masked out.
        raise ValueError("No values within the mask; cannot compute a maximum.")
    return result
```

The local runner uses `ThreadPoolExecutor`. It keeps at most twice the worker count in
pending futures. A no-return run does not allocate a result container.

All runners report progress through `bioimage_py.progress.progress_bar`. The `progress` argument selects
a bar (`napari.utils.progress` on the main thread if napari is loaded, otherwise `tqdm`), no display, or a
`Progress` object with `start(total, name)` and `update(increment)`. Each runner reports on the calling
thread. The `progress` value stays in the orchestrating process and is not part of the payload.

The distributed runner adds persistent work and completion state:

- The runner converts each input/output/mask to a `Source` and obtains its `to_spec()`. If a source is not reopenable (e.g. a numpy array), it fails early with a clear message.
- It creates a temporary folder on a **shared filesystem** and submits one array job. The harness loads the cloudpickled payload and compact task assignment. It reopens source arrays and processes the assignment in order. Each task writes cumulative completion records to one binary journal. A record contains the completed unit count and logical item count. Ordered return operations write a length-framed result before the matching completion record. Reducer operations write one atomic accumulator before the matching completion record. The manifest stores the work plan, task assignments, and submission history. Resume starts at each task's completed prefix. Reattach uses the same stored assignments.
- The runner polls Slurm at the configured interval. The progress display sums logical item counts from the binary journals. A `.success` sentinel shows that a task reached its end. The journal shows the completed assignment prefix. The runner uses `sacct` because `squeue` drops finished jobs.
- `_finalize` converts each incomplete assignment suffix into compact failed work. It preserves the temp folder on failure. On success, it collects ordered results or streams reducer accumulators. It then removes the folder.


## Multi-stage workflows

Some algorithms are not a single map + local reduce. Connected components (label per block → merge labels across block boundaries → relabel) and seeded watershed need information exchanged *between* blocks and are genuinely map → reduce → map.

Statistics like mean and std are **not** in this category. They use one block pass and a bounded
reducer. Workers write one accumulator per durable batch. The orchestrator streams the final fold.
Mean and standard deviation use mergeable population moments.

These are expressed simply as **multiple sequential `run()` calls**, with intermediate results persisted to a `Source` or another suitable format that lives in the job's temp folder (e.g. a temporary zarr/n5 array, or a small table for per-block summaries). Stage *N+1* reads what stage *N* wrote. This needs no task-graph machinery (in contrast to the Luigi-based cluster-tools), and does not clash with the current single-`run()` design — the high-level function just orchestrates the stages and owns the temp source's lifecycle (created before the first stage, cleaned up on overall success, preserved on failure for debugging). The same `block_ids` re-run mechanism applies per stage.

## Wrapper / On-the-fly transformation

We want to also enable on-the-fly transformations of the input data, e.g. thresholding the data. With the `Source` abstraction this no longer needs a separate mechanism or any source parsing: **a wrapper is a `Source` that wraps another `Source`** and applies the transform in its `__getitem__`. You can refer to `elf.wrapper` for  similar design and example implementations.

```python
class ThresholdSource(Source):
    def __init__(self, source: SourceLike, threshold: float):
        self._source = as_source(source)
        self._threshold = threshold

    def __getitem__(self, roi):
        return self._source[roi] > self._threshold
    # shape/dtype/chunks delegate to the wrapped source; to_spec() records the wrapped
    # spec plus the transform parameters so the worker can rebuild the wrapper.
```

Because wrappers are `Source`s, they are serialized and reopened on workers exactly like any other source — no parsing or code rebuilding. For local execution the live wrapper object is used directly; for distributed execution it is cloudpickled (or reconstructed from `to_spec()`). Building out a small set of composable, serializable wrappers (threshold, cast, rescale, channel selection, resolution/scale adaptation) is the remaining work here.

The **resolution/scale-adapting wrapper** is what makes a differently-sampled mask usable: it wraps a low- (or high-) resolution source and resamples on read so that `__getitem__(roi)` returns data on the target (input) grid, while *reporting the effective, resampled `shape`*. This is what lets `run()`'s shape-consistency check stay simple — it only compares reported shapes, so a wrapped mask that matches the input shape passes, and an unwrapped mismatched mask is rejected with a clear error rather than silently mis-indexed.

## Implementation status and insights

The first slice is implemented and tested: `stats.max/min/mean/std`, `filters.apply_filter` (+ the gaussian-family convenience functions), and `segmentation.label`, on the `local`, `subprocess` and `slurm` backends. Key decisions and insights from building it:

- **One per-block code path for all backends.** `runner.run_block(...)` builds the `Block` / `BlockWithHalo` and calls the user function; both `LocalRunner` and the worker harness call it. This is what makes the `direct == local == subprocess` parity tests meaningful — there is no separate distributed code path to drift from.
- **Associative reducers use durable batches.** A reducer run stores one atomic accumulator per batch. Resume validates these files and repairs completion journals before it launches incomplete tasks. Finalization reads one accumulator at a time in batch order.
- **The `subprocess` backend is the slurm dress rehearsal.** It implements the complete distributed protocol. This includes compact work plans, task assignments, binary completion journals, result records, task sentinels, failure diagnostics, and resume. `_DistributedRunner` owns this protocol. `SubprocessRunner` only launches local worker processes. The worker entry point is `python -m bioimage_py.runner._harness <tmp> <task_id> <attempt>`.
- **`output` is optional for local, required for distributed.** Array-output ops (`filters.*`, `segmentation.label`) allocate and return a fresh numpy array when `output` is omitted *and* the backend is local; distributed runs require a file-backed `output`. The runner enforces this up front via `_DistributedRunner._require_reopenable`, which calls `to_spec()` on every input/output/mask and raises a role-tagged, "file-backed (zarr/n5)" error for in-memory arrays. Always allocating a *fresh* array on omission (rather than filtering in place) also removes the halo-in-place hazard.
- **Connected components: relabel only over labels that exist.** Stage 1 uses the cluster_tools offset scheme (`offset = block_id * prod(block_shape)`), which is *sparse*. Relabeling the whole union-find element space (size `max_label + 1`) yields a correct partition but non-compact ids (max ≫ component count). The fix: stage 1 returns each block's actual labels, and stage 3 relabels the union-find roots of only those labels → compact, consecutive output ids. This is validated with a partition-equality (not id-equality) check against whole-array `bioimage_cpp.segmentation.label`.
- **Filters dispatch by name, not by function object.** The per-block closure looks up `bioimage_cpp.filters` functions by string in a module-level dict, so the cloudpickled closure captures only picklable values (a string, the sigma, small tuples). Halo per axis is `sigma_to_halo(sigma, order)` (mirrors elf / VIGRA: `2·ceil(3σ + 0.5·order + 0.5)`).
- **Multi-stage = sequential `run()` calls** sharing the same `block_shape` so block ids line up across stages; the labeled volume itself is the inter-stage state (no task graph needed). A compute function recovers its own block id with `blocking.coordinates_to_block_id(block.begin)`, keeping the `function(block, inputs, outputs, mask)` convention unchanged.
- **Slurm extends the shared protocol.** `SlurmRunner` adds sbatch-array submission, `sacct` polling, final accounting, and reattach. It inherits the payload, harness, finalization, and block re-run logic. The one real-world subtlety, learned on the cluster: per-task `.success` sentinels written on compute nodes take **up to the NFS attribute-cache timeout (~60 s on a default v3 mount) to become visible to the orchestrating (login) node** — measured ~36 s, and neither `os.path.exists` nor a fresh `os.listdir` busts it sooner. Because `_finalize` re-checks the sentinels, the poll cannot return until they are actually visible. The fix keeps the sentinel as the success ground truth but uses the lag-free `sacct` `State` to classify: a `COMPLETED` task (harness exited 0 ⇒ sentinel written) is given a generous `latency_wait` for that sentinel to appear. Any other terminal state means the harness did not succeed and the task is declared dead after a short grace.
- **Still deferred:** the resolution-adapting mask wrapper (only equal-shape masks are accepted now), empty-block skipping, write-safety auto-derivation (only a chunk-multiple guard is implemented), and the multichannel / structure-tensor filter paths beyond the scalar gaussian family covered by parity tests.

## Evaluation metrics

The `evaluation` package ports `elf.evaluation` so the metrics are parallel/distributed rather than single-process. Everything rests on one primitive — the **contingency table**, the sparse overlap counts between two segmentations. It is additive across blocks with no halo (blocks partition the volume disjointly), so it is a single-pass reduction exactly like `stats`: each block returns its `(label_a, label_b, count)` rows through the return-value channel and the main process group-sums them into one `ContingencyTable` (counting per block is delegated to `bioimage_cpp.utils.segmentation_overlap`). All metrics except foreground `dice_score` are then cheap, single-process reductions of that table; the expensive per-voxel pass is the table build, which runs across `local`/`subprocess`/`slurm` for free. Each metric has a low-level `*_scores(table, …)` form (operating on a pre-built table — for reuse across metrics, or for tables built distributedly / with resume) and a high-level `(segmentation, groundtruth, …)` wrapper.

Two ignore mechanisms are kept, as in elf: VI/rand/cremi/object-VI take `ignore_seg`/`ignore_gt` and drop those voxels via `ContingencyTable.drop_ignore` (a post-merge pair filter, equivalent to excluding the voxels before counting); matching/mSA/SBD take a single `ignore_label` (default 0) and remove that object's row/column at the score-matrix / per-object stage. Note `drop_ignore` deliberately uses an **OR** combine for the two-sided case (drop where the label is ignored in *either* segmentation), which diverges from elf's AND there — single-sided ignore matches elf.

### Flagged limitations / future work

- **Matching is the scaling wall, not the table.** `matching` / `mean_segmentation_accuracy` densify the table into an `(n_seg, n_gt)` overlap matrix and run Hungarian assignment (`scipy.optimize.linear_sum_assignment`): `O(n_obj²)` memory and `O(n_obj³)` time — in the number of *objects*, not voxels. Fine for typical counts, but it can blow up for volumes with very many objects. A sparse `scipy.sparse.csgraph.min_weight_full_bipartite_matching` over only the non-zero overlaps would lift this; the table build itself stays voxel-scale and parallel.
- **Rand precision on enormous volumes.** `rand_scores` accumulates `Σ count²` in float64; once a single object exceeds ~2^53 voxels the square leaves the exact-integer range and the result loses precision. A guard or a higher-precision / pairwise-exact accumulation would be needed for extreme volumes.
- **Orientation reuse.** The `*_scores` functions expect the table in `(segmentation, groundtruth)` orientation (matching needs the same), so a power user computing many metrics builds one table. A `ContingencyTable.transpose()` (swap A/B + marginals) would let a single table also serve any future gt-first consumer without a rebuild.
- **Ignore-label ergonomics.** `matching`/`SBD` accept a single scalar `ignore_label`; an ignore *set* (like `drop_ignore`'s sequences) would be more general. The two ignore mechanisms (pixel-drop vs object-removal) are intentionally distinct but could be unified behind a clearer shared vocabulary.
- **Metrics need a complete table.** The table-based wrappers omit `block_ids`/`resume_from`, since a metric over a partial table is meaningless. The distributed-rerun path is explicit: build the table with `contingency_table(…, resume_from=…)`, then call the `*_scores` function. `dice_score` uses a bounded three-scalar reducer and supports `resume_from` directly.

## Segmentation stitching

`segmentation.stitching` reconciles a tile-wise segmentation — each tile segmented independently with a halo, so the same object gets a different id in every tile it spans — into one consistent labeling. It is the generic identity-stitching layer for block-wise segmenters such as micro-sam's block-wise APG (see `BLOCK_WISE_TILED_3D_APG.md`), so it has to be *scalable* (never pull the volume into the orchestrator) and *deterministic* (identical output for any worker count and completion order).

- **An instance-correspondence graph, not a RAG.** elf built a region adjacency graph over the assembled tile cores and applied the halo evidence only to pairs that also touch in the cores, so a correspondence whose cores are eroded or shifted at the seam was silently dropped (a P1 reproduced by micro-sam). Here the graph is compact: one node per tile-local object that contributes to a core (the ids the core-assembly stage returns), one edge per object pair with non-zero overlap in a shared halo face (`Blocking.get_local_overlaps`, the intersection of the two clipped haloed tiles), regardless of core contact. Halo-only objects are not nodes, so their evidence is dropped (a known limitation, e.g. a halo-only "bridge" between two core objects). Every voxel-scale phase — tile segmentation into the block store, core assembly, overlap counting, the final `relabel` — is a `runner.run`; only the graph (O(#objects) nodes, O(#overlapping pairs) edges) is built and solved in-process, from per-face `(K, 8)` uint64 rows `[label_a, label_b, count, size_a, size_b, axis, block_a, block_b]` (sizes measured within the face so both directed fractions are available; ids stay uint64, the statistics go float64 before any product; canonicalised and reduced with `lexsort` + `reduceat`, so the result is independent of block order).
- **Support-aware merge probabilities; the overlap coefficient is the default.** `overlap_metric` turns `(count, |A|, |B|)` into a merge probability `p` (geometric mean `count / sqrt(|A||B|)`, IoU, Dice, min, max = overlap coefficient `count / min(|A|, |B|)`). The default is `max` for both kinds of evidence, because containment is the common case at a tile seam. For interface contact (`stitch_tiled_segmentation`, `evidence="interface"`) an object that tapers towards the interface has a small cross-section on one side, and only the normalization by the smaller object keeps it: on ground-truth-annotated tile faces of a large mitochondria watershed segmentation (two crops, ~300 continuations each) the geometric mean rejected 4–9% of the true continuations, the overlap coefficient at `beta = 0.5` 0–3%, with the same number of false merges. For halo overlap a tile sees only the part of an object inside its halo, which can be several fragments (connected only outside the halo) of what the neighbouring tile sees as one object; the symmetric metrics leave the small fragments separate. On a synthetic 3D volume segmented by connected components (236 objects), halo evidence with `max` reproduced the unblocked labeling exactly, while the geometric mean left 9 extra objects. The price is that `max` also merges a small object that is contained in a neighbouring tile's larger one; `min_overlap` and the symmetric metrics are the controls for that. `compute_edge_costs(1 - p, beta)` keeps `beta` as the merge threshold (`cost > 0 ⇔ p > beta`). `min_overlap` drops correspondences without absolute support. The rows carry `count` and `axis`, so size weighting (`edge_sizes`) and per-axis calibration (`edge_populations`) can be added later without a format change.
- **Competing correspondences (off by default).** With `competition_disaffinity` set (e.g. 0.8), two objects of one tile that both attract the same neighbour object get a soft repulsive edge. It is `None` by default: on the validation faces above a one-to-many correspondence was mostly one object that a tile over-split (or slivers of it), not two objects that a tile merged, and the scores of the two cases overlap, so 0.8 rejected many more true continuations than it prevented false merges. With a value (it acts mainly together with a symmetric metric — under `max` a fully contained competitor has `p = 1` and always merges): merging both beats keeping the stronger one iff the *weaker* match's `p` exceeds the disaffinity (several agreeing neighbours add up). Under the geometric mean a cleanly halved object has `p ≈ 0.71` per half, so one contradicting neighbour cannot override a tile-local split (keep-one) while two agreeing neighbours can; the old RAG default 0.9 would need three and is effectively a hard constraint under this metric. Plain negative edges suffice — for repulsive costs the multicut and lifted-multicut objectives coincide.
- **Solve.** `connected_components(edge_mask = cost > 0)`; components without a non-attractive edge between their own nodes are merged outright (their multicut optimum — cutting any edge only adds cost), the remaining ones are independent sub-problems that `multicut_decomposition` solves in parallel (`num_workers` threads; a monotone node compaction keeps the edge list valid for `from_unique_edges`). `_solve_correspondence_graph(n_nodes, uv, costs) -> node_labels` is the explicit seam where the block-wise multicut can be substituted.
- **Two-phase API and the block store.** `stitch_segmentation` (with `evidence="halo"`) = fill a per-tile *block store* + `stitch_block_segmentations(store, ...)`. The store has shape `block_store_shape(shape, tile_shape, tile_overlap)` = `(n_tiles, *haloed_tile_shape)`; slot `block_id` holds the haloed tile's labels at its leading corner (tile-local non-negative ids, any integer dtype, one chunk per slot so concurrent writes never share a chunk). Externally produced tile segmentations — persistent GPU workers that cannot be cloudpickled as a callback — use the second half directly. The store is in-memory only for local execution into an in-memory output and a temp zarr under `tmp_root` otherwise; it is removed on success and preserved on any failure (the exception — a `RunnerError`, an interrupt, an error of the in-process solve — carries its path as a note, so the segmented tiles can be stitched with `stitch_block_segmentations`).
- **Compact id offsets, dense labelings.** Tile-local ids become global by adding the cumulative *id ranges* (largest id) of the preceding tiles (`_compact_offsets`), not a per-tile constant: `stitch_segmentation` relabels every tile consecutively and returns its object count from the segmentation stage; `stitch_block_segmentations` determines the ranges of an external store in a `stitch-count` pre-pass. The global ids are then `1 .. n_total` and dense, so the final node labeling is a 1D array that `relabel` applies with `numpy.take` (persisted once to a temp zarr for distributed runs) instead of an O(#objects) dict that is cloudpickled into the task payload. An external store with sparse tile-local ids still works: the labeling falls back to the dict when the id range exceeds `8 * #nodes + 2**20`. The overlap stages measure tile-local ids (the rows carry the two tile ids), and the orchestrator adds the offsets, so the measured rows are independent of the offsets. Dense node ids are also what `blockwise_multicut` expects (node `i` == segment `i`), which is the remaining step to substitute it for the in-process solve.
- **Two kinds of evidence.** `evidence="halo"` compares the two predictions of the shared halo region (needs the block store: `prod(tile + 2 * halo) / prod(tile)` times the volume in temporary voxels, plus an assemble pass and an in-place relabel pass over the output). `evidence="interface"` is the store-free mode, after the vortex large-volume pipeline: the haloed tile is segmented, only its core is written (consecutive tile-local ids; the stage returns the object sizes, so every core object is a node and no `unique` pass is needed), the objects are compared by their contact across the tile interfaces (one voxel plane on each side, the kernel of `stitch_tiled_segmentation`), and a single in-place `stitch-write` pass maps `labeling[local + offset[tile]]`. That write is a private kernel in `stitching.py` — a plain `relabel` cannot apply a per-tile offset — and it is not idempotent: a failure there leaves the output partially relabeled with no store to recover from (the error says so). The halo still matters in this mode: it makes both tiles place an object boundary near the interface from the same context, which removed the false merges no face rule could separate on the validation data.
- **Completion from the halo (`complete_from_halo`, off by default).** Each tile writes only its core. An object that the neighbouring tile does not segment (it sees only a small part of it) therefore ends in a straight line at the tile border, although the first tile predicted the rest in its halo. The optional `stitch-complete` stage runs after the relabeling, one task per tile: it reads the regions of the other tiles' store slots that cover its core, maps their tile-local ids to stitched ids (`labeling[local + offset[tile]]`), and fills a voxel only if the voxel is background and the stitched id does not occur in the core before the fill. A tile that segments an object, also a smaller version of it, therefore keeps its own result. The tiles nearest in the tile grid fill first (face neighbours before diagonal ones, then the lower tile id). Each tile reads only the store and its own core and writes only its own core, so the stage is deterministic for every worker count and idempotent. Limits: the fill reaches at most one halo width into a core, halo-only objects have no stitched id and are not filled, `min_size` uses the object sizes before the completion, and the stage needs the block store (`evidence="halo"`).
- **Size filter in the mapping.** `min_size` drops stitched objects below a voxel count in the same final write: the node sizes come for free (core counts of the assemble / segment stage; `unique(return_counts=True)` in the tiled variant), are summed per stitched object, and the kept objects are numbered consecutively. It requires a background label (removed objects become 0).
- **The overlap table.** The correspondence rows can be written to a Parquet `TableDataset` (`overlap_table`, schema `OVERLAP_SCHEMA`) through `runner.map_batches(result_sink=...)`, one part per batch of tiles, instead of being returned in memory; distributed runs always do so (a temporary table under `tmp_root` when no path is given), local runs only with a path. The table stores the statistics (count and the two sizes), not the decision, so a complete table for the same file-backed labels and tiling is reused and `beta` / `overlap_metric` / `min_overlap` / `competition_disaffinity` / `min_size` can be changed without counting again — for `stitch_block_segmentations` and for `stitch_tiled_segmentation` with a separate output. `stitch_segmentation` recomputes its labels and in-place tiled stitching overwrites them, so these require a new path. The overlap stages are per-tile row functions (`tile id -> rows`) run with `runner.map` (in memory) or `runner.map_batches` (table).
- **No direct path, no `block_ids` / `resume_from`.** `tile_shape` is semantic, so there is no whole-array fast path (a single-tile configuration yields the consecutively relabeled segmentation-function result); the stitchers are multi-stage ops, and the two-phase API is their resumability mechanism.

### Flagged limitations / future work

- **The in-process solve is the scaling wall.** Graph construction and the multicut are O(#objects) in the orchestrator (the overlap table bounds the transport of the rows, not the graph); for volumes with very many objects the block-wise / distributed multicut replaces `_solve_correspondence_graph`. With competition off the graph has no conflict components unless a correspondence inside an attractive component is itself repulsive, so the solve is essentially the connected-components pass — the union-find of the vortex pipeline — and a streamed union-find over the table parts would remove the wall for that case.
- **Halo evidence writes the output twice.** The cores are assembled with global ids and then relabeled in place. Mapping the store cores straight to stitched ids (as the interface evidence does from the output) would save a read and a write pass and make the final write idempotent, at the price of a second non-`relabel` write kernel.
- **Seam composition.** Cores are copied as they are: identities are resolved, but a poor prediction near a tile boundary stays visible as a seam. `complete_from_halo` handles only the case of a tile that missed an object (see above); it does not change a core where the tile has its own prediction of the object. A separate compositor (distance-/confidence-weighted voting over the halo) after identity resolution, plus a per-instance confidence channel for the edge costs, is the natural follow-up.
- **Face neighbours only.** Evidence is measured across the `2 * ndim` face neighbours; `get_local_overlaps` also handles edge/corner pairs and `get_block_ids_overlapping_bounding_box` enumerates them, so diagonal evidence is a small addition if it turns out to matter.

## The slurm runner

The protocol is shared; slurm is a thin layer. `SlurmRunner` subclasses `_DistributedRunner` and implements task launch, polling, accounting, and reattach. The base class owns work persistence, result collection, finalization, and resume. The subprocess backend exercises the same protocol in CI.

- **One array job.** It renders an sbatch script from `SlurmConfig` (partition, time, mem, cpus_per_task, gpus, account, qos, constraint, shebang) with `--array=<indices>%<throttle>` — `0-(n_tasks-1)` for a normal run, or a compressed sparse list (e.g. `0,3,7-9`) of just the incomplete tasks on a `resume_from`. Array index = task id; the per-task command is exactly the harness invocation the subprocess backend uses, run with the absolute `python_executable` (default `sys.executable`). `num_workers` is the array throttle, decoupled from task count — the base partitions into `n_tasks = num_workers * config.tasks_per_worker` independently (`_resolve_n_tasks`). `tasks_per_worker > 1` over-partitions the work into more, smaller tasks than there are workers so a worker that finishes early pulls the next queued array index — scheduler-driven load-balancing ("work-stealing"); the default `1` is one task per worker. `n_tasks` is clamped to the number of schedulable units and to the cluster's `MaxArraySize` (`_max_tasks`, queried via `scontrol` once and memoized, overridable with `SlurmConfig.max_array_size`), and the residual guard still fails an oversized run up front rather than at submit.
- **Shared filesystem.** The temp folder (`RunnerConfig.tmp_root`) must live on a filesystem visible to all compute nodes (not node-local `/tmp`); `SlurmRunner` requires `tmp_root` to be set and errors clearly otherwise. The harness reopens sources from their specs there and writes results/sentinels there.
- **Worker environment.** The generated script runs the absolute `python_executable`, so the submitting env (which must have `bioimage_py` / `bioimage_cpp` importable) is reused on the node with no activation when it lives on a shared filesystem; `SlurmConfig.shebang` supplies any extra preamble (module loads / `LD_LIBRARY_PATH`). The payload's Python `(major, minor)` stamp catches mismatches at run time.
- **Poll terminal states with `sacct`, not `squeue`.** `squeue` drops finished jobs; `sacct -X -n -P --format=JobID,State -j <jobid>` reports allocation state without step utilization. Pending tasks collapse into a `<jobid>_[a-b%thr]` range row. The parser expands these ranges and normalizes states such as `CANCELLED by <uid>`. A non-zero `sacct` exit skips that poll. An empty result means that the job is not registered yet. An absent task remains pending. The `.success` sentinel stays the source of truth for success. A separate final query includes `.batch` rows for exit status, elapsed time, memory, and node diagnostics.
- **Manifest + reattach.** Both distributed backends write a schema-versioned manifest. The manifest stores a tagged work plan and deterministic assignments. Default ranges use `start`, `stop`, and `step`. Small explicit ID lists use JSON. Large lists use memory-mapped int64 arrays. Each attempt keeps its task IDs, status, timestamps, concurrency, logs, outcomes, and Slurm job ID when applicable. Resume appends an attempt. `reattach(tmp_folder)` uses the stored plan and latest Slurm attempt.
- **Failure diagnostics.** `RunnerError` stores compact failed-ID views and exposes `failed_block_count` and `iter_failed_block_ids()`. The `failed_block_ids` property keeps the list API but materializes the IDs only when accessed. Batch failures use `failed_batches`. The error also exposes one immutable `TaskFailure` per failed distributed task. Subprocess and Slurm persist backend-specific diagnostics.
- **Re-run on failure.** `block_ids` starts a new run for an explicit block subset. `resume_from=tmp_folder` reuses the preserved run. Resume reads each task's last complete 16-byte journal record and starts at the next unit. It does not construct a set of completed IDs. Result records use global work positions, so explicit duplicate IDs keep their order. `resume` resubmits incomplete tasks. `reattach` polls an existing Slurm attempt.
- **Testing.** `subprocess` is the CI proxy for the protocol; `tests/test_slurm_runner.py` adds slurm-only tests (gated on `sbatch` + `BIOIMAGE_PY_SHARED_TMP`) asserting parity against `local`/`subprocess` plus failure+re-run, reattach, and resume end to end. Because pytest's `tmp_path` is node-local, both the test arrays and `tmp_root` are placed on the shared filesystem via the `shared_tmp_path` / `shared_zarr_factory` fixtures.
