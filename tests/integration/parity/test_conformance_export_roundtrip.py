"""Conformance for native model export, verified replay and explicit refusals.

The frozen SDK 1.10.0 branch case separately confirms the historical artifact
was loadable. The active branch always exercises the real DAG-ML export path.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

import nirs4all
from nirs4all.api.result import RunResult
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.pipeline.dagml.target_capture import CapturedTargetTransform
from tests._runner_guard import forbid_pipeline_runner

from . import _conformance_helpers as H
from ._archive_reference import holdout_test_x
from ._registry import PipelineCase, get

pytestmark = [pytest.mark.parity, pytest.mark.slow]


# Representative export cases: a regression single, a classification, a sweep,
# a branch/merge, and one with y_processing. ``exact`` flags the shapes whose
# native single-model export must reproduce final-(test) y_pred within 1e-6;
# the branch/merge shape exercises native-or-refuse without a legacy refit.
_REGRESSION_SINGLE = "baseline_vertical_slice"
_CLASSIFICATION = "baseline_classification_rf_stratified"
_SWEEP = "generator_range_n_components"
_BRANCH_MERGE = "branch_dup_two_way_merge_features"
_Y_PROCESSING = "round_trip_with_y_processing_inverse"

_EXACT_CASES = (_REGRESSION_SINGLE, _CLASSIFICATION, _SWEEP, _Y_PROCESSING)


def _final_test_by_sample(result) -> dict[int, np.ndarray]:
    """Map sample-id → final-(test) y_pred vector for ``result`` (delegates to the helper)."""
    return H._final_test_pred_by_sample(result)  # noqa: SLF001


def _minimal_dagml_result(*, export_spec: dict[str, object] | None = None) -> RunResult:
    """Construct a lightweight dag-ml result for export-surface contract tests."""
    return RunResult(
        predictions=Predictions(),
        per_dataset={"toy": {"engine": "dag-ml"}},
        _dagml_export_spec=export_spec,
    )


@pytest.mark.parametrize(
    ("kwargs", "expected_fragment"),
    [
        ({"source": {"prediction_id": "p0"}}, "source= for independent outputs"),
        ({"chain_id": "chain-0"}, "chain_id= for a retained workspace REFIT"),
    ],
)
def test_dagml_n4a_export_rejects_workspace_selectors_before_legacy_refit(
    kwargs: dict[str, object],
    expected_fragment: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unbound selectors cannot select a retained state or materialize a refit."""
    result = _minimal_dagml_result(export_spec={"pipeline": [], "dataset": object()})

    forbid_pipeline_runner(monkeypatch)

    destination = tmp_path / "model.n4a"
    with pytest.raises(NotImplementedError, match=expected_fragment):
        result.export(destination, **kwargs)
    assert not destination.exists()
    assert not hasattr(result, "_dagml_legacy_result")


def test_dagml_exports_refuse_legacy_refit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _minimal_dagml_result(export_spec={"pipeline": [], "dataset": object()})
    forbid_pipeline_runner(monkeypatch)
    for export, filename in ((result.export, "model.n4a"), (result.export_model, "model.joblib")):
        path = tmp_path / filename
        with pytest.raises(ValueError, match="Exports cannot retrain a pipeline"):
            export(path, compatibility="legacy-refit")
        assert not path.exists()
    assert not hasattr(result, "_dagml_legacy_result")


def test_dagml_n4a_export_without_workspace_or_spec_is_structured_refusal() -> None:
    """A dag-ml result with no workspace/native artifacts raises the structured V1 refusal."""
    result = _minimal_dagml_result()

    error = result._no_workspace_export_error()  # noqa: SLF001
    assert isinstance(error, RtError)
    payload = error.to_dict()
    assert payload["cause"] == "unsupported_capability"
    assert payload["unsupported_capability"] == "dagml_native_export"
    assert "nirs4all-tools" in payload["mitigation"]
    assert "compatibility='legacy-refit'" in payload["mitigation"]


@pytest.mark.parametrize("case_name", _EXACT_CASES)
def test_native_dagml_export_reproduces_final_test_pred(case_name: str, tmp_path: Path) -> None:
    """NATIVE dag-ml export reload-predicts the run's final-(test) y_pred within 1e-6.

    Skips (not fails) if the case does not run native dag-ml on this build — the
    exactness contract only applies to the native single-model export path.
    """
    case: PipelineCase = get(case_name)
    dataset = H.make_dataset(case)

    # results_path enables native results → the dag-ml run captures the fitted
    # REFIT model so export_model takes the direct native single-artifact path.
    # engine="dag-ml" is EXPLICIT (not None): resolve_engine honors $N4A_ENGINE, so
    # an engine=None leg under N4A_ENGINE=legacy would silently run legacy and SKIP
    # this whole test (the native path never triggers) — forcing dag-ml prevents that.
    result = nirs4all.run(
        pipeline=case.pipeline, dataset=dataset, verbose=0, engine="dag-ml", results_path=str(tmp_path / "res")
    )
    if not result._is_dagml_engine():  # noqa: SLF001
        pytest.skip(f"{case_name}: dag-ml ran legacy fallback on this build; native export N/A")
    if len(result._dagml_refit_artifacts) != 1:  # noqa: SLF001
        pytest.skip(f"{case_name}: not a single-artifact native run; covered by the refusal test")

    ids, x_test = holdout_test_x(case.dataset_key)
    reloaded = H.round_trip_export_reload_predict(result, x_test, tmp_path / "model.joblib")

    by_sample = _final_test_by_sample(result)
    rows = [(i, ids[i]) for i in range(len(ids)) if ids[i] in by_sample]
    assert rows, f"{case_name}: no common final-(test) samples to compare"
    expected = np.array([by_sample[sid].ravel() for _, sid in rows]).ravel()
    target_transform = result._dagml_refit_artifacts[0].get("y_transform")  # noqa: SLF001
    if isinstance(target_transform, CapturedTargetTransform):
        # Native score rows intentionally remain in the runtime's encoded target space. Public exported
        # classifiers restore the labels originally supplied by the caller, so compare in that space.
        expected = np.asarray(target_transform.decode(expected.reshape(-1, 1))).ravel()
    actual = np.array([reloaded.reshape(len(ids), -1)[i] for i, _ in rows]).ravel()
    assert expected.shape == actual.shape
    if np.issubdtype(expected.dtype, np.number) and np.issubdtype(actual.dtype, np.number):
        max_delta = float(np.max(np.abs(expected - actual)))
        assert max_delta <= 1e-6, (
            f"{case_name}: reloaded native export predict != public final-(test) labels; max Δ = {max_delta:.3e}"
        )
    else:
        np.testing.assert_array_equal(actual, expected)


def test_branch_merge_export_model_uses_native_or_refuses_without_legacy_refit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A branch/merge must export the captured model or refuse without refitting."""
    case: PipelineCase = get(_BRANCH_MERGE)
    forbid_pipeline_runner(monkeypatch)

    dagml = nirs4all.run(
        pipeline=case.pipeline,
        dataset=H.make_dataset(case),
        verbose=0,
        engine="dag-ml",
        results_path=str(tmp_path / "res_dagml"),
    )
    assert dagml._is_dagml_engine()  # noqa: SLF001

    def forbid_refit(*args: object, **kwargs: object) -> None:
        pytest.fail("Export or replay refitted the branch estimator")

    monkeypatch.setattr(PLSRegression, "fit", forbid_refit)
    dagml_out = tmp_path / "model_dagml.joblib"
    if len(dagml._dagml_refit_artifacts) == 1:  # noqa: SLF001
        ids, x_test = holdout_test_x(case.dataset_key)
        dagml_path = dagml.export_model(dagml_out)
        assert Path(dagml_path).exists(), f"{_BRANCH_MERGE} (engine='dag-ml'): native export_model wrote no file"
        model = joblib.load(dagml_path)
        assert hasattr(model, "predict")
        by_sample = _final_test_by_sample(dagml)
        assert set(ids) == set(by_sample)
        actual = np.asarray(model.predict(x_test)).reshape(len(ids), -1)
        np.testing.assert_allclose(actual, np.stack([by_sample[sample_id] for sample_id in ids]), rtol=0, atol=1e-6)
    else:
        with pytest.raises(RtError) as excinfo:
            dagml.export_model(dagml_out)
        payload = excinfo.value.to_dict()
        assert payload["cause"] == "unsupported_capability"
        assert payload["unsupported_capability"] == "dagml_native_export"
        assert "compatibility='legacy-refit'" in payload["mitigation"]
        assert not dagml_out.exists()
    assert not hasattr(dagml, "_dagml_legacy_result")
