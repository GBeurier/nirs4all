#!/usr/bin/env python3
"""Compare public DAG-ML execution with the historical Python test oracle.

The legacy child requires the detached SDK 1.10.0 reference checkout and its
installed interpreter. The DAG child uses the active SDK. Each child measures
the same seeded case in a fresh process and isolated temporary workspace.
Wall time includes loading the training entry point, training and prediction.
Total time also includes interpreter startup and imports. Peak RSS is measured
per process.

Twenty percent of samples are held out. Compare their final predictions and
the sample-level OOF RMSE after averaging repeated validation predictions.
The two implementations report different numbers of prediction rows.

For a native-only check::

    python scripts/bench_engine_perf.py --engines dag-ml --cases pls_small --repeats 1

To measure both environments::

    python scripts/bench_engine_perf.py --cases pls_small \
        --reference-checkout /path/to/sdk-1.10.0-checkout \
        --reference-python /path/to/sdk-1.10.0-venv/bin/python \
        --max-wall-ratio 1.25 --max-rss-ratio 1.50

The reference options also accept N4A_BENCH_REFERENCE_CHECKOUT and
N4A_BENCH_REFERENCE_PYTHON. The isolated reference must expose the installed
SDK from that interpreter and the historical tests from that checkout.
The native child retains the active environment's owner binding overlays.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Cases: name -> child-process source that defines `pipeline` and `dataset`.
# Every case is fully seeded; sizes are chosen so a full sweep stays in minutes.
# ---------------------------------------------------------------------------

_CASE_COMMON = """
import numpy as np
rng = np.random.default_rng(2026)
def synth(n, p):
    X = rng.normal(0.5, 0.1, size=(n, p)).astype(np.float64)
    y = X[:, :5].sum(axis=1) + rng.normal(0, 0.05, size=n)
    return X, y
"""

CASES: dict[str, str] = {
    # The vertical-slice shape: tiny PLS + 2-fold CV. Measures fixed per-run engine overhead.
    "pls_small": _CASE_COMMON
    + """
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler
dataset = synth(80, 50)
pipeline = [MinMaxScaler(), ShuffleSplit(n_splits=2, test_size=0.25, random_state=0), {"model": PLSRegression(n_components=3)}]
""",
    # Spectra-sized matrix, more folds: measures per-fold amortization on one variant.
    "pls_medium": _CASE_COMMON
    + """
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler
dataset = synth(500, 500)
pipeline = [MinMaxScaler(), ShuffleSplit(n_splits=5, test_size=0.25, random_state=0), {"model": PLSRegression(n_components=10)}]
""",
    # NIRS preprocessing chain (host operators) + PLS: measures operator-callback overhead.
    "preproc_chain": _CASE_COMMON
    + """
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
dataset = synth(300, 300)
pipeline = [StandardNormalVariate(), SavitzkyGolay(window_length=11, polyorder=2), ShuffleSplit(n_splits=3, test_size=0.25, random_state=0), {"model": PLSRegression(n_components=8)}]
""",
    # Generator sweep (4 variants x 3 folds): measures variant scheduling/amortization.
    "sweep_or": _CASE_COMMON
    + """
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler
dataset = synth(200, 200)
pipeline = [MinMaxScaler(), ShuffleSplit(n_splits=3, test_size=0.25, random_state=0), {"model": {"_or_": [PLSRegression(n_components=k) for k in (2, 4, 8, 12)]}}]
""",
}

def _peak_rss_mb() -> float:
    """Read process peak resident memory with the native OS accounting API."""
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(peak) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            *[(field, ctypes.c_size_t) for field in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )],
        ]

    current_process = ctypes.windll.kernel32.GetCurrentProcess
    current_process.restype = wintypes.HANDLE
    get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    get_memory_info.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not get_memory_info(current_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)


def _canonical_oof_rmse(rows: list[dict]) -> float:
    """Score unique validation samples after averaging their fold predictions.

    ShuffleSplit can validate a sample repeatedly. Legacy's public aggregate
    concatenates fold observations while DAG-ML averages predictions per sample;
    comparing those scalar scores would compare different estimands. This gate
    rebuilds the same sample-level estimand from each engine's actual fold rows.
    """
    import numpy as np

    samples: dict[int, tuple[float, list[float]]] = {}
    for row in rows:
        if row.get("partition") != "val" or str(row.get("fold_id")) in {"avg", "w_avg", "final"}:
            continue
        indices = row["sample_indices"]
        targets = np.asarray(row["y_true"], dtype=float).ravel()
        predictions = np.asarray(row["y_pred"], dtype=float).ravel()
        if not len(indices) or len(indices) != len(targets) or len(indices) != len(predictions):
            raise ValueError("OOF fold arrays are missing or misaligned")
        for index, target, prediction in zip(indices, targets, predictions, strict=True):
            index, target, prediction = int(index), float(target), float(prediction)
            if not math.isfinite(target) or not math.isfinite(prediction):
                raise ValueError("OOF sample values must be finite")
            if index in samples:
                if samples[index][0] != target:
                    raise ValueError("OOF sample has inconsistent targets across folds")
                samples[index][1].append(prediction)
            else:
                samples[index] = (target, [prediction])
    if not samples:
        raise ValueError("run did not produce OOF sample evidence")
    return math.sqrt(sum((target - sum(values) / len(values)) ** 2 for target, values in samples.values()) / len(samples))


_CHILD_TEMPLATE = """
import json, math, os, sys, tempfile, time
from pathlib import Path
reference_checkout = {reference_checkout!r}
t0 = time.perf_counter()
{case_source}
dataset = (*dataset, {{"train": int(len(dataset[0]) * 0.8)}})
import nirs4all
requested_engine = {engine!r}
if reference_checkout is not None:
    from importlib.metadata import distribution
    installed = distribution("nirs4all")
    if (installed.version != "1.10.0" or nirs4all.__version__ != installed.version
            or Path(nirs4all.__file__).resolve() != Path(installed.locate_file("nirs4all/__init__.py")).resolve()):
        raise RuntimeError("Historical benchmark requires the installed SDK 1.10.0 from its reference interpreter")
    # Load the installed package before exposing tests and helpers from
    # the reference checkout. A full checkout also contains SDK sources.
    sys.path.insert(0, reference_checkout)
from scripts.bench_engine_perf import _canonical_oof_rmse, _peak_rss_mb
t_import = time.perf_counter() - t0
t1 = time.perf_counter()
result = None
workspace = tempfile.TemporaryDirectory(prefix="nirs4all-perf-")
try:
    if requested_engine == "legacy":
        from tests._legacy_oracle import run
        oracle = Path(sys.modules[run.__module__].__file__).resolve()
        if oracle != Path(reference_checkout, "tests", "_legacy_oracle.py").resolve():
            raise RuntimeError("Historical benchmark loaded an oracle outside its reference checkout")
    else:
        run = nirs4all.run
    result = run(
        pipeline=pipeline,
        dataset=dataset,
        workspace_path=workspace.name,
        verbose=0,
        random_state=0,
        engine=requested_engine,
        allow_fallback=False,
        save_artifacts=False,
        save_charts=False,
        plots_visible=False,
    )
    wall = time.perf_counter() - t1
    reported_cv_score = float(result.cv_best_score)
    if not math.isfinite(reported_cv_score):
        raise RuntimeError("run did not produce a finite CV score")
    selected_cv = result.cv_best
    cv_rows = result.predictions.filter_predictions(config_name=selected_cv["config_name"], partition="val", load_arrays=True)
    best = _canonical_oof_rmse(cv_rows)
    if requested_engine == "dag-ml" and abs(best - reported_cv_score) > 1e-5:
        raise RuntimeError("native CV score disagrees with sample-level OOF predictions")
    final_rows = result.predictions.filter_predictions(
        partition="test", fold_id="final", config_name=result.best["config_name"],
        model_name=result.best["model_name"], load_arrays=True,
    )
    if len(final_rows) != 1:
        raise RuntimeError("run did not produce one selected refit prediction on held-out data")
    test_predictions = np.asarray(final_rows[0]["y_pred"], dtype=float).ravel()
    if test_predictions.size != len(dataset[0]) - dataset[2]["train"] or not np.isfinite(test_predictions).all():
        raise RuntimeError("held-out refit predictions are missing or non-finite")
    per_dataset = getattr(result, "per_dataset", {{}})
    engine_tags = sorted(
        {{str(info.get("engine")) for info in per_dataset.values() if isinstance(info, dict) and info.get("engine") is not None}}
    )
    is_dagml_result = bool(getattr(result, "_is_dagml_engine", lambda: False)())
    fallback_diagnostics = [str(item) for item in getattr(result, "_rt_diagnostics", [])]
    if requested_engine == "dag-ml" and (not is_dagml_result or fallback_diagnostics):
        raise RuntimeError(
            "requested dag-ml but result was not verified as native dag-ml "
            f"(engine_tags={{engine_tags!r}}, is_dagml_result={{is_dagml_result!r}}, fallback_diagnostics={{fallback_diagnostics!r}})"
        )
    if requested_engine == "legacy" and (is_dagml_result or fallback_diagnostics or run.__module__ != "tests._legacy_oracle"):
        raise RuntimeError("reference did not run the historical test oracle")
    engine_observed = "dag-ml" if is_dagml_result else "legacy"
    payload = {{
        "engine_requested": requested_engine,
        "engine_observed": engine_observed,
        "engine_verified": requested_engine != "dag-ml" or is_dagml_result,
        "engine_evidence": {{
            "per_dataset_engine_tags": engine_tags,
            "entry_point": run.__module__,
            "is_dagml_result": is_dagml_result,
            "fallback_diagnostics": fallback_diagnostics,
        }},
        "runtime": {{"sdk_version": nirs4all.__version__, "sdk_path": str(Path(nirs4all.__file__).resolve()),
                    "checkout": str(Path.cwd()), "python": sys.executable}},
        "wall_s": wall,
        "import_s": t_import,
        "peak_rss_mb": _peak_rss_mb(),
        "num_predictions": result.num_predictions,
        "best_score": best,
        "reported_cv_score": reported_cv_score,
        "cv_score_semantics": "rmse_after_mean_prediction_per_unique_sample",
        "test_predictions": test_predictions.tolist(),
    }}
finally:
    close = getattr(result, "close", None)
    if callable(close):
        close()
    workspace.cleanup()
print("@@RESULT@@" + json.dumps(payload))
"""


def _run_child(
    case: str, engine: str, python: str, *, timeout: float = 90.0,
    reference_checkout: str | Path | None = None, reference_python: str | Path | None = None,
) -> dict[str, object]:
    """Start one native or explicitly configured historical measurement child."""
    checkout = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env.pop("N4A_ENGINE", None)
    reference = None
    interpreter_args = [python]
    if engine == "legacy":
        if reference_checkout is None or reference_python is None:
            return {"error": "Historical benchmark requires both --reference-checkout and --reference-python"}
        reference = Path(reference_checkout).resolve()
        interpreter = Path(reference_python).absolute()
        if reference == checkout or not (reference / "tests" / "_legacy_oracle.py").is_file() or not (reference / "scripts" / "bench_engine_perf.py").is_file():
            return {"error": "Historical benchmark requires a separate checkout with its original oracle and benchmark helper"}
        if not interpreter.is_file():
            return {"error": "Historical benchmark reference interpreter does not exist"}
        checkout = reference
        env = {key: value for key, value in env.items()
               if not key.startswith(("N4A_", "NIRS4ALL_", "N4M_", "DAGML_", "DAG_ML_", "PYTHONPATH", "PYTHONHOME"))}
        # Preserve the venv launcher path and ignore active Python import overlays.
        interpreter_args = [str(interpreter), "-I", "-B"]
    source = _CHILD_TEMPLATE.format(case_source=CASES[case], engine=engine, reference_checkout=str(reference) if reference is not None else None)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [*interpreter_args, "-c", source], capture_output=True, text=True, env=env,
            cwd=checkout, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"error": f"child exceeded {timeout:g} seconds", "total_s": time.perf_counter() - t0}
    except OSError as exc:
        return {"error": f"could not start benchmark child: {exc}", "total_s": time.perf_counter() - t0}
    total = time.perf_counter() - t0
    if proc.returncode != 0:
        return {"error": (proc.stderr.strip().splitlines() or ["child failed with no stderr"])[-1], "total_s": total}
    for line in proc.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            raw_payload: object = json.loads(line[len("@@RESULT@@"):])
            if not isinstance(raw_payload, dict):
                return {"error": "child @@RESULT@@ payload was not a JSON object", "total_s": total}
            payload = {str(key): value for key, value in raw_payload.items()}
            payload["total_s"] = total
            return payload
    return {"error": "child produced no @@RESULT@@ line", "total_s": total}


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
        return None
    return numerator / denominator


def _float_field(row: dict[str, object], key: str) -> float:
    value = row[key]
    if isinstance(value, int | float | str):
        return float(value)
    raise TypeError(f"child payload field {key!r} must be numeric, got {type(value).__name__}")


def _engine_evidence_from_run(run: dict) -> dict[str, object]:
    evidence: object = run.get("engine_evidence")
    if not isinstance(evidence, dict):
        return {}
    return {str(key): value for key, value in evidence.items()}


def _dagml_run_is_verified(run: dict) -> bool:
    """Return whether a child row proves that requested dag-ml did not measure legacy fallback.

    The strongest available signal is the RunResult/per_dataset engine tag populated by the dag-ml
    result projection and exposed in the child as ``engine_evidence.is_dagml_result``. A fallback run
    carries ``_rt_diagnostics`` instead; any such diagnostic makes the row unverified.
    """
    if run.get("engine_requested") != "dag-ml":
        return True
    evidence = _engine_evidence_from_run(run)
    return bool(run.get("engine_verified")) and bool(evidence.get("is_dagml_result")) and not evidence.get("fallback_diagnostics")


def _case_ratios(engines: dict[str, dict]) -> dict[str, float | None]:
    legacy = engines.get("legacy")
    dagml = engines.get("dag-ml")
    if not legacy or not dagml or "error" in legacy or "error" in dagml:
        return {"wall": None, "rss": None, "score_delta_abs": None, "predictions_delta_abs": None}
    legacy_score = legacy.get("best_score")
    dagml_score = dagml.get("best_score")
    score_delta_abs = None
    if legacy_score is not None and dagml_score is not None:
        score_delta_abs = abs(float(dagml_score) - float(legacy_score))
        if not math.isfinite(score_delta_abs):
            score_delta_abs = None
    legacy_predictions = legacy.get("num_predictions")
    dagml_predictions = dagml.get("num_predictions")
    predictions_delta_abs = None
    if legacy_predictions is not None and dagml_predictions is not None:
        predictions_delta_abs = abs(int(dagml_predictions) - int(legacy_predictions))
    return {
        "wall": _safe_ratio(float(dagml["wall_s_median"]), float(legacy["wall_s_median"])),
        "rss": _safe_ratio(float(dagml["peak_rss_mb_median"]), float(legacy["peak_rss_mb_median"])),
        "score_delta_abs": score_delta_abs,
        "predictions_delta_abs": predictions_delta_abs,
    }


def _ratio_summary(results: dict[str, dict[str, dict]]) -> dict[str, dict[str, float | None]]:
    return {case: _case_ratios(engines) for case, engines in results.items()}


def _check_ratio_gates(
    ratios: dict[str, dict[str, float | None]],
    *,
    max_wall_ratio: float | None,
    max_rss_ratio: float | None,
    max_score_delta: float | None,
) -> list[str]:
    failures: list[str] = []
    for case, case_ratios in ratios.items():
        checks = (
            ("wall", max_wall_ratio, "dag-ml/legacy wall ratio"),
            ("rss", max_rss_ratio, "dag-ml/legacy RSS ratio"),
            ("score_delta_abs", max_score_delta, "absolute canonical OOF RMSE delta"),
        )
        for key, limit, label in checks:
            if limit is None:
                continue
            actual = case_ratios.get(key)
            if actual is None:
                failures.append(f"{case}: {label} unavailable")
            elif actual > limit:
                failures.append(f"{case}: {label} {actual:.6g} > {limit:.6g}")
    return failures


def _check_engine_verification(results: dict[str, dict[str, dict]]) -> list[str]:
    failures: list[str] = []
    for case, engines in results.items():
        dagml = engines.get("dag-ml")
        if not dagml or "error" in dagml:
            continue
        runs = dagml.get("runs")
        if not isinstance(runs, list) or not runs:
            failures.append(f"{case}: dag-ml engine verification unavailable")
            continue
        unverified = [index for index, run in enumerate(runs, start=1) if not isinstance(run, dict) or not _dagml_run_is_verified(run)]
        if unverified:
            failures.append(f"{case}: dag-ml engine verification failed for repeats {unverified}")
    return failures


def _check_heldout_predictions(results: dict[str, dict[str, dict]], tolerance: float) -> list[str]:
    """Compare every native repeat to real legacy held-out predictions."""
    failures = []
    for case, engines in results.items():
        legacy = engines.get("legacy", {})
        native = engines.get("dag-ml", {})
        if not legacy or not native or "error" in legacy or "error" in native:
            continue
        expected = legacy["runs"][0].get("test_predictions")
        for engine, summary in engines.items():
            for index, row in enumerate(summary.get("runs", []), 1):
                actual = row.get("test_predictions")
                if not expected or not isinstance(actual, list) or len(actual) != len(expected):
                    failures.append(f"{case}/{engine} repeat {index}: held-out prediction evidence missing")
                elif any(not math.isfinite(value) or abs(value - target) > tolerance for value, target in zip(actual, expected, strict=True)):
                    failures.append(f"{case}/{engine} repeat {index}: held-out prediction difference exceeds {tolerance:g}")
    return failures


def _json_payload(
    *,
    cases: dict[str, dict[str, dict]],
    ratios: dict[str, dict[str, float | None]],
    args: argparse.Namespace,
) -> dict:
    return {
        "metadata": {
            "cases": args.cases,
            "engines": args.engines,
            "repeats": args.repeats,
            "python": args.python,
            "reference_checkout": getattr(args, "reference_checkout", None),
            "reference_python": getattr(args, "reference_python", None),
            "max_wall_ratio": args.max_wall_ratio,
            "max_rss_ratio": args.max_rss_ratio,
            "max_score_delta": args.max_score_delta,
        },
        "cases": cases,
        "ratios": ratios,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES), help="cases to run")
    parser.add_argument("--engines", nargs="+", choices=["legacy", "dag-ml"], default=["legacy", "dag-ml"], help="test oracle and public SDK profiles")
    parser.add_argument("--repeats", type=int, default=3, help="repeats per (case, engine); median is reported")
    parser.add_argument("--json", type=Path, default=None, help="write full results as JSON to this path")
    parser.add_argument("--python", default=sys.executable, help="interpreter for native measurement children")
    parser.add_argument("--reference-checkout", default=os.environ.get("N4A_BENCH_REFERENCE_CHECKOUT"), help="detached checkout of the SDK 1.10.0 reference")
    parser.add_argument("--reference-python", default=os.environ.get("N4A_BENCH_REFERENCE_PYTHON"), help="interpreter from the installed SDK 1.10.0 reference environment")
    parser.add_argument("--max-wall-ratio", type=float, default=None, help="fail if any dag-ml/legacy wall-time ratio exceeds this limit")
    parser.add_argument("--max-rss-ratio", type=float, default=None, help="fail if any dag-ml/legacy peak-RSS ratio exceeds this limit")
    parser.add_argument("--max-score-delta", type=float, default=None, help="maximum absolute CV score difference (paired default: 1e-5)")
    parser.add_argument("--max-prediction-delta", type=float, default=1e-5, help="maximum absolute held-out prediction difference")
    parser.add_argument("--timeout", type=float, default=90.0, help="maximum seconds per fresh child")
    args = parser.parse_args()
    if args.max_score_delta is None and {"legacy", "dag-ml"} <= set(args.engines):
        args.max_score_delta = 1e-5
    if args.repeats < 1 or args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("repeats and timeout must be positive")

    results: dict[str, dict[str, dict]] = {}
    for case in args.cases:
        results[case] = {}
        for engine in args.engines:
            runs = [
                _run_child(case, engine, args.python, timeout=args.timeout,
                           reference_checkout=args.reference_checkout, reference_python=args.reference_python)
                for _ in range(args.repeats)
            ]
            errors = [r["error"] for r in runs if "error" in r]
            if errors:
                results[case][engine] = {"error": errors[0], "runs": runs}
                print(f"[{case} / {engine}] FAILED: {errors[0]}", file=sys.stderr)
                continue
            summary = {
                "wall_s_median": statistics.median(_float_field(r, "wall_s") for r in runs),
                "total_s_median": statistics.median(_float_field(r, "total_s") for r in runs),
                "peak_rss_mb_median": statistics.median(_float_field(r, "peak_rss_mb") for r in runs),
                "num_predictions": runs[0]["num_predictions"],
                "best_score": runs[0]["best_score"],
                "engine_observed": runs[0].get("engine_observed"),
                "engine_verified": all(_dagml_run_is_verified(r) for r in runs),
                "runs": runs,
            }
            results[case][engine] = summary
            verified = " verified" if engine == "dag-ml" and summary["engine_verified"] else ""
            print(f"[{case} / {engine}] wall={summary['wall_s_median']:.3f}s rss={summary['peak_rss_mb_median']:.0f}MB preds={summary['num_predictions']}{verified}", file=sys.stderr)

    # Markdown summary with the dag-ml/legacy ratio (the cutover-decision number).
    print("\n| case | engine | engine proof | run wall (median s) | peak RSS (MB) | preds | CV score |")
    print("|---|---|---|---|---|---|---|")
    for case, engines in results.items():
        for engine, summary in engines.items():
            if "error" in summary:
                print(f"| {case} | {engine} | ERROR: {summary['error']} | | | | |")
                continue
            best_score = summary["best_score"]
            best_score_text = "" if best_score is None else f"{best_score:.6f}"
            engine_proof = "verified dag-ml" if engine == "dag-ml" and summary.get("engine_verified") else "n/a"
            print(
                f"| {case} | {engine} | {engine_proof} | {summary['wall_s_median']:.3f} | {summary['peak_rss_mb_median']:.0f} "
                f"| {summary['num_predictions']} | {best_score_text} |"
            )
    ratios = _ratio_summary(results)
    print("\n| case | dag-ml/legacy wall ratio | dag-ml/legacy RSS ratio | abs CV score delta | prediction count delta |")
    print("|---|---|---|---|---|")
    for case, case_ratios in ratios.items():
        wall_ratio = case_ratios["wall"]
        rss_ratio = case_ratios["rss"]
        score_delta_abs = case_ratios["score_delta_abs"]
        predictions_delta_abs = case_ratios["predictions_delta_abs"]
        wall_text = "n/a" if wall_ratio is None else f"{wall_ratio:.2f}x"
        rss_text = "n/a" if rss_ratio is None else f"{rss_ratio:.2f}x"
        score_text = "n/a" if score_delta_abs is None else f"{score_delta_abs:.6f}"
        predictions_text = "n/a" if predictions_delta_abs is None else str(int(predictions_delta_abs))
        print(f"| {case} | {wall_text} | {rss_text} | {score_text} | {predictions_text} |")

    if args.json is not None:
        args.json.write_text(json.dumps(_json_payload(cases=results, ratios=ratios, args=args), allow_nan=False, indent=2) + "\n")
        print(f"\nwrote {args.json}", file=sys.stderr)

    failed = any("error" in summary for engines in results.values() for summary in engines.values())
    ratio_failures = _check_ratio_gates(
        ratios,
        max_wall_ratio=args.max_wall_ratio,
        max_rss_ratio=args.max_rss_ratio,
        max_score_delta=args.max_score_delta,
    )
    for failure in ratio_failures:
        print(f"[gate] FAILED: {failure}", file=sys.stderr)
    engine_failures = _check_engine_verification(results)
    for failure in engine_failures:
        print(f"[gate] FAILED: {failure}", file=sys.stderr)
    prediction_failures = _check_heldout_predictions(results, args.max_prediction_delta)
    for failure in prediction_failures:
        print(f"[gate] FAILED: {failure}", file=sys.stderr)
    failed = failed or bool(ratio_failures) or bool(engine_failures) or bool(prediction_failures)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
