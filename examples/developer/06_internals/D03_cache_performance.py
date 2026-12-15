"""D03 - Measure repeat runs and check the cache contract.

DAG-ML does not implement the historical StepCache settings. Verify the
refusal, then compare timings, process RSS changes and scores across two
independent executions. The second timing can reflect warm libraries and
OS file caches. It cannot establish a step-cache speedup.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from n4m import roles

import nirs4all
from nirs4all.config.cache_config import CacheConfig
from nirs4all.operators.transforms import ExtendedMultiplicativeScatterCorrection
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.utils.memory import get_process_rss_mb

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _measure_run(pipeline, dataset_path, label, verbose=0):
    """Run a pipeline and measure wall-clock time and change in RSS.

    Returns:
        Tuple of (elapsed_seconds, rss_delta_mb, result).
    """
    rss_before = get_process_rss_mb()
    t0 = time.perf_counter()

    result = nirs4all.run(
        engine="dag-ml",
        pipeline=pipeline,
        dataset=dataset_path,
        verbose=verbose,
        random_state=42,
    )

    elapsed = time.perf_counter() - t0
    rss_after = get_process_rss_mb()
    rss_delta = rss_after - rss_before

    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    print(f"  Wall-clock time : {elapsed:.2f}s")
    print(f"  RSS before/after: {rss_before:.1f} / {rss_after:.1f} MB  (delta: {rss_delta:+.1f} MB)")
    print(f"  Best score      : {result.best_score:.4f}")
    print(f"  Predictions     : {result.num_predictions}")
    print(f"{'=' * 60}\n")
    return elapsed, rss_delta, result

def _extract_sorted_scores(result):
    """Extract all prediction validation scores sorted for deterministic comparison."""
    return sorted(p["val_score"] for p in result.predictions.to_dicts() if p.get("val_score") is not None)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(dataset_path: str, verbose: int = 0):
    # Import sklearn components
    from n4m.roles import Gaussian
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import ShuffleSplit

    from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate

    # For multiple instruments, filter each source before joining the blocks.
    gaussian = Gaussian(order=1, sigma=2)
    filtering = {"concat_transform": [gaussian]} if Path(dataset_path).name == "multi" else gaussian
    # Cross the two preprocessing choices with the PLS component grid.
    pipeline = [
        {"_cartesian_": [
            # Stage 1: Scatter correction
            {"_or_": [None, StandardNormalVariate(), ExtendedMultiplicativeScatterCorrection(), roles.Detrend()]},
            # Stage 2: Smoothing/filtering
            {"_or_": [None, ExtendedMultiplicativeScatterCorrection(), SavitzkyGolay(window_length=15), filtering]},
        ]},
        ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
        {"_range_": [5, 20, 5], "param": "n_components", "model": PLSRegression},
    ]

    try:
        nirs4all.run(pipeline=pipeline, dataset=dataset_path, cache=CacheConfig(step_cache_enabled=True))
    except RtError as exc:
        if "StepCache" not in str(exc):
            raise
        print(f"Expected refusal: {exc}")
    else:
        raise AssertionError("The engine accepted an unsupported cache configuration")

    _, _, initial = _measure_run(pipeline, dataset_path, "Initial execution", verbose)
    _, _, repeat = _measure_run(pipeline, dataset_path, "Repeat execution", verbose)
    scores = _extract_sorted_scores(initial)
    assert scores, "No validation scores"
    np.testing.assert_allclose(scores, _extract_sorted_scores(repeat), rtol=0, atol=1e-10)
    print(f"All {len(scores)} validation scores agree")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cache performance comparison")
    parser.add_argument(
        "--dataset-root",
        default=str(Path(__file__).resolve().parents[2] / "sample_data"),
        help="Path to dataset root directory (default: sample_data)",
    )
    parser.add_argument("-v", "--verbose", type=int, default=0)
    parser.add_argument("--plots", action="store_true", help="Generate plots (not used in this example)")
    parser.add_argument("--show", action="store_true", help="Display plots (not used in this example)")
    args = parser.parse_args()
    dataset_root = Path(args.dataset_root)

    all_ok = True
    for dataset_name in ("regression", "multi"):
        dataset_path = str(dataset_root / dataset_name)
        print(f"\n\n=== DATASET: {dataset_name} ===")
        ok = main(dataset_path, args.verbose)
        if not ok:
            all_ok = False

    if not all_ok:
        print("\nWARNING: Some reproducibility checks failed!")
        sys.exit(1)
    else:
        print("\nAll datasets passed reproducibility checks.")
