"""Layer 1–2 parity test: capture / enforce the legacy gold baseline.

**Capture** (writes ``baselines/<case>.json`` for every runnable case):

    pytest tests/integration/parity/test_parity_baseline.py --parity-capture -m slow

**Enforce** (default; re-runs the legacy backend and diffs against the captured
baseline within each case's ``metric_tolerances``):

    pytest tests/integration/parity/test_parity_baseline.py -m slow

Cases without a captured baseline are *skipped*, so capture is a deliberate,
reviewable step (the baselines are committed artifacts). This is the exact
comparison the dag-ml backend will face once the bridge is wired
(``dag-ml/docs/migration-nirs4all/PARITY_AND_PERF_HARNESS.md``, Layer 3); only
the backend that produces the observation changes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nirs4all.data import DatasetConfigs
from tests import _legacy_oracle

from . import _oracle
from ._datasets import dataset_path, historical_fusion_calibration
from ._registry import PipelineCase, all_cases

pytestmark = [pytest.mark.parity]


def _historical_dataset(case: PipelineCase, tmp_path: Path) -> DatasetConfigs:
    """Keep the original gold tied to the exact input used to capture it."""
    if case.name == "aggregation_classification_vote":
        # These visualization groups crossed the chronological holdout.
        options = {**case.dataset_kwargs, "repetition": "Sample_ID", "aggregate": "Sample_ID"}
        return DatasetConfigs(dataset_path("classification"), **options)
    if case.name in {"rep_to_sources_basic", "rep_to_pp_basic"}:
        return DatasetConfigs(historical_fusion_calibration(tmp_path), **case.dataset_kwargs)
    path = Path(dataset_path(case.dataset_key))
    if case.dataset_key in {"aggregate_mean", "aggregate_outliers"}:
        path = Path(__file__).parent / "fixtures" / "overlapping_repetitions" / path.name
    return DatasetConfigs(str(path), **case.dataset_kwargs)


def test_every_runnable_case_has_committed_baseline() -> None:
    """Gate integrity (fast): no runnable case may silently lack a gold baseline.

    Without this, adding a parity case without capturing its baseline would make
    that case skip on a clean checkout — a silent hole in the non-regression gate.
    Marked ``parity`` only (not ``slow``): it runs no pipeline, just checks files.
    """
    missing = [c.name for c in all_cases() if not c.skip_reason and _oracle.load_baseline(c.name) is None]
    assert not missing, (
        "runnable parity cases without a committed gold baseline "
        f"(capture with --parity-capture and commit): {missing}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("case", all_cases(), ids=lambda c: c.name)
def test_legacy_gold_baseline(case: PipelineCase, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """Capture or enforce the legacy gold baseline for one parity case."""
    if case.skip_reason:
        pytest.skip(f"[{case.skip_kind or 'unknown'}] {case.skip_reason}")

    pipeline = case.pipeline
    fingerprint = _oracle.pipeline_fingerprint(pipeline)

    if request.config.getoption("--parity-capture"):
        dataset = _historical_dataset(case, tmp_path)
        # ENGINE PINNED TO LEGACY: the gold is the LEGACY oracle (ADR-01). The pin is
        # kept explicit (independent of the DEFAULT engine) so that if the default is
        # ever flipped to dag-ml, an unqualified ``nirs4all.run`` cannot capture a
        # DAG-ML observation mislabeled "legacy" — which would make the enforce path
        # (also pinned below) compare dag-ml↔dag-ml and silently hide any legacy↔dag-ml
        # divergence. The dual-engine conformance suite owns the legacy↔dag-ml
        # comparison; this layer is the legacy non-regression alarm.
        result = _legacy_oracle.run(pipeline=pipeline, dataset=dataset, verbose=0, engine="legacy")
        path = _oracle.save_baseline(case.name, fingerprint, _oracle.observe(result, case.task))
        pytest.skip(f"captured legacy baseline -> {path.name}")

    gold = _oracle.load_baseline(case.name)
    if gold is None:
        pytest.skip(f"no gold baseline for {case.name!r}; run with --parity-capture")
    if gold.get("pipeline_fingerprint") != fingerprint:
        pytest.fail(
            f"{case.name}: gold baseline is stale "
            f"(pipeline_fingerprint {gold.get('pipeline_fingerprint')} != {fingerprint}); "
            f"recapture with --parity-capture"
        )

    dataset = _historical_dataset(case, tmp_path)
    # ENGINE PINNED TO LEGACY (matches the legacy-pinned capture above): the gold
    # is the LEGACY oracle. The pin is kept explicit (independent of the DEFAULT
    # engine) so that if the default is ever flipped to dag-ml, an unqualified run
    # cannot compare dag-ml↔dag-ml and vacuously pass for every shape where the two
    # engines diverge. The legacy↔dag-ml comparison is owned by
    # test_conformance_dual_engine; this is the legacy-only alarm.
    result = _legacy_oracle.run(pipeline=pipeline, dataset=dataset, verbose=0, engine="legacy")
    observed = _oracle.observe(result, case.task)
    if case.name in {"branch_dup_named_with_metamodel", "branch_dup_three_way_merge_predictions"}:
        from ._legacy_final_profile import assert_final_replay, observe_cv

        # The gold remains the original CV observation, with all of its active
        # numerical tolerances. Genuine new FINALs have separate fitted IDs and
        # are replayed from their raw-input bundles rather than relabeled CV.
        cv_observed = observe_cv(result, case.task)
        violations = _oracle.compare(gold, cv_observed, case.metric_tolerances)
        assert not violations, f"{case.name}: CV parity violations:\n  " + "\n  ".join(violations)
        final_count = 10 if case.name == "branch_dup_named_with_metamodel" else 7
        finals = assert_final_replay(result, dataset, tmp_path / "final-replay", final_count)
        assert result.num_predictions == cv_observed["num_predictions"] + len(finals)
        assert {row["dataset_name"] for row in result.predictions.iter_entries() if str(row["fold_id"]) != "final"} == set(gold["datasets"])
        if case.name == "branch_dup_three_way_merge_predictions":
            assert {row["dataset_name"] for row in finals} == {"regression", "regression_meta"}
        return
    if case.name in {"multi_source_by_source_branch_shared_preproc", "multi_source_by_source_branch_distinct_preproc"}:
        from ._legacy_final_profile import assert_final_replay

        # The historical 51 contains three executions of the same global model.
        # The corrected merged dataset executes it once: three physical folds,
        # two aggregate views, and two real FINAL measurements. Keep the old
        # JSON and enforce every declared numerical tolerance on the actual run.
        assert gold["num_predictions"] == 3 * 17
        gold_without_count = {key: value for key, value in gold.items() if key != "num_predictions"}
        actual_without_count = {key: value for key, value in observed.items() if key != "num_predictions"}
        violations = _oracle.compare(gold_without_count, actual_without_count, case.metric_tolerances)
        assert not violations, f"{case.name}: parity violations:\n  " + "\n  ".join(violations)
        rows = result.predictions.filter_predictions(load_arrays=True)
        cv = [row for row in rows if str(row["fold_id"]) != "final"]
        assert len(cv) == (3 + 2) * 3 == 15
        for fold in ("0", "1", "2", "avg", "w_avg"):
            matches = [row for row in cv if str(row["fold_id"]) == fold]
            assert len(matches) == 3
            assert {row["partition"] for row in matches} == {"train", "val", "test"}
            assert {row["model_name"] for row in matches} == {"PLSRegression"}
            assert {row["branch_id"] for row in matches} == {None}
        assert result.num_predictions == 17
        assert_final_replay(result, dataset, tmp_path / "final-replay", 2)
        return
    if case.name == "multi_source_per_source_models_stacking":
        from ._source_local_profile import assert_source_local_stacking_profile

        # Preserve the original file and every numeric literal as provenance
        # of the former spectral-concatenation/omitted-refit algorithm. The
        # corrected source_local_v160 profile has its own independent oracle.
        assert gold["num_predictions"] == 90
        assert observed["models"] == gold["models"]
        assert observed["datasets"] == gold["datasets"]
        assert_source_local_stacking_profile(result, _historical_dataset(case, tmp_path))
        return
    if "nondeterministic" in case.tags:
        # Unseeded generator cases have no stable numeric observation by
        # construction. Their seeded twin owns strict numeric parity; this
        # baseline still pins the pipeline shape and deterministic result
        # structure so the run-only lane cannot silently lose coverage.
        structural_keys = ("datasets", "models", "num_predictions")
        violations = [
            f"{key}: expected {gold.get(key)!r}, got {observed.get(key)!r}"
            for key in structural_keys
            if gold.get(key) != observed.get(key)
        ]
        assert not violations, f"{case.name}: structural baseline violations:\n  " + "\n  ".join(violations)
        return
    violations = _oracle.compare(gold, observed, case.metric_tolerances)
    assert not violations, f"{case.name}: parity violations:\n  " + "\n  ".join(violations)
