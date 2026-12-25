# Caching and Memory Optimization

The dataset layer uses block-based feature storage and can share copy-on-write
snapshots. Public `nirs4all.run()` does not accept a `CacheConfig` on either
`dag-ml` or `native`. Even a configuration with step caching disabled is
refused. Omit the `cache` argument for public runs.

The historical Python executor's cross-variant step cache is retained in the
test suite for numerical comparison. It is separate from the dataset layer's
array cache.

## Block-Based Feature Storage

**Location**: `nirs4all/data/_features/array_storage.py`

### Problem

A single 3D numpy array of shape `(samples, processings, features)` is costly to extend. Every call to `add_processing()` would allocate a new 3D array and copy all existing data. Peak memory during the copy would be ~2x steady-state.

### Solution

`ArrayStorage` keeps a list of 2D float64 blocks, one per processing:

```
Before (monolithic):
  _array: np.ndarray  # shape (N, P, F) — one 3D array

After (block-based):
  _blocks: List[np.ndarray]          # P blocks, each (N, F)
  _cached_3d: Optional[np.ndarray]   # lazily computed
  _shared: Optional[SharedBlocks]    # CoW state (Phase 3)
```

### Key operations

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| `add_processing(data)` | O(1) | Appends a 2D block, no copy of existing data |
| `add_processings_batch(blocks)` | O(k) | Appends k blocks, invalidates cache once |
| `remove_processing(idx)` | O(1) | Drops a block from the list |
| `.array` (property) | O(N*P*F) lazy | Builds 3D via `np.stack`, cached until next mutation; a view for one processing |
| `.nbytes` (property) | O(P) | Sum of block `.nbytes` values |
| `get_data(indices)` | O(N*P*F) | Indexes into the 3D view |

### Lazy 3D cache

The `.array` property builds the 3D array only when accessed and caches it in `_cached_3d`. Any mutation (`add_processing`, `remove_processing`, `update_processing`, `resize_features`) invalidates the cache by calling `_prepare_for_mutation()`.

Code paths that only need 2D access (e.g., per-processing iteration) can avoid the 3D build entirely by iterating `_blocks` directly.

### Processing eviction

`FeatureSource.evict_oldest_processings(max_processings)` removes the oldest non-raw processings (by insertion order, preserving the raw processing at index 0). This prevents unbounded growth during feature augmentation.

```python
import numpy as np
from nirs4all.data._features.feature_source import FeatureSource

source = FeatureSource()
source.add_samples(np.ones((10, 5)))
evicted = source.evict_oldest_processings(max_processings=50)  # Number of removed processings
```

The eviction works with `ProcessingManager.remove_processing()` to drop the processing ID and reindex, and `ArrayStorage.remove_processing()` to drop the corresponding 2D block.

---

## Copy-on-Write Branch Snapshots

**Location**: `nirs4all/data/_features/array_storage.py` (SharedBlocks), `nirs4all/controllers/data/branch.py`

### Problem

Branch execution deep-copies the entire feature set for each branch. For N duplication branches with a 64 MB feature set, total copies are ~N*128 MB (snapshot + restore copies per branch). Most post-branch steps (model training) only read features without modifying them — the deep-copy is wasted.

### Solution: SharedBlocks

`SharedBlocks` is a reference-counted wrapper around a numpy array:

```python
class SharedBlocks:
    __slots__ = ("_array", "_refcount")

    def acquire(self) -> "SharedBlocks": ...  # refcount += 1, return self
    def release(self) -> None: ...            # refcount -= 1
    def is_shared(self) -> bool: ...          # refcount > 1
    def detach(self) -> "SharedBlocks": ...   # copy only if shared
```

The key insight is `detach()`: if the array is shared by multiple branches (`refcount > 1`), it creates an independent copy and decrements the original's refcount. If only one holder exists, it returns self — no copy.

### ArrayStorage CoW integration

`ArrayStorage` provides three methods for CoW lifecycle:

```python
from nirs4all.data._features.array_storage import ArrayStorage

storage = ArrayStorage()
storage.add_samples(np.ones((10, 5)))

# 1. Before branching: wrap current data in SharedBlocks
shared = storage.ensure_shared()

# 2. Branch restore: enter shared mode (zero-copy)
storage.restore_from_shared(shared.acquire())

# 3. On mutation: CoW trigger (copy only if shared)
storage._prepare_for_mutation()  # calls _materialize_blocks() if needed
```

### Snapshot lifecycle in the historical branch controller

```
BranchController.execute()
  |
  | 1. _snapshot_features(dataset, use_cow=True)
  |    -> For each source: source._storage.ensure_shared().acquire()
  |    -> Returns lightweight snapshot (SharedBlocks refs + metadata)
  |
  | 2. Per branch:
  |    _restore_features(dataset, snapshot, use_cow=True)
  |      -> source._storage.restore_from_shared(shared.acquire())
  |    Execute branch steps...
  |      -> If step mutates features (transformer):
  |         _prepare_for_mutation() -> _materialize_blocks()
  |           -> detach() copies array only if refcount > 1
  |
  | 3. _release_snapshot(snapshot, use_cow=True)
  |    -> Releases shared references for prompt GC
```

### Snapshot memory example

For six branches with a 64 MB feature set:

| Approach | Additional memory |
|----------|------------------|
| Deep-copy (old) | ~768 MB (12 full copies) |
| CoW (new) | ~0 MB if read-only, ~64 MB per branch that mutates |

## Historical Step-Level Caching

The historical comparison executor caches feature snapshots by
`(chain_path_hash, data_hash, selector_fingerprint)`. The cache keeps
copy-on-write references so a cache hit can restore features while isolating
subsequent mutations. The test implementation lives in
`tests/_legacy_step_cache.py`; `tests/_legacy_orchestrator.py` creates the
cache for the historical runner. `CacheConfig` controls its step cache,
copy-on-write snapshot mode and logging inside those tests.

The test in `tests/integration/test_step_cache_correctness.py` compares
prediction scores for the same generator pipelines with caching enabled and
disabled in the historical runner.

## Memory Estimation Utilities

**Location**: `nirs4all/utils/memory.py`

| Function | Description |
|----------|-------------|
| `estimate_dataset_bytes(dataset)` | Sum of numpy `nbytes` across all feature sources and targets |
| `estimate_cache_entry_bytes(entry)` | numpy `nbytes` if available, `sys.getsizeof` fallback (no pickle) |
| `get_process_rss_mb()` | Process RSS via `/proc/self/statm` (Linux) or `psutil` (macOS) |
| `format_bytes(n)` | Human-readable: `"152.6 MB"`, `"1.2 GB"` |

All estimation functions are O(1) per array (read shape and dtype only). No serialization or pickle calls.

---

## Example

See `examples/developer/06_internals/D03_cache_performance.py` for the current cache refusal and a comparison of two ordinary runs. The example records elapsed time, memory changes and scores. These timings cannot establish a step-cache speedup.

```bash
cd examples
./run.sh -n "D03*"
```

---

## Source Files

| File | Contents |
|------|----------|
| `nirs4all/config/cache_config.py` | Historical `CacheConfig` dataclass |
| `nirs4all/data/_features/array_storage.py` | `ArrayStorage` (block-based), `SharedBlocks` (CoW) |
| `nirs4all/data/_features/feature_source.py` | `FeatureSource.evict_oldest_processings()` |
| `nirs4all/data/_features/processing_manager.py` | `ProcessingManager.remove_processing()` |
| `nirs4all/data/performance/cache.py` | `DataCache` (LRU/LFU backend), `CacheEntry` |
