"""Public and backend refusals retain stable RT-003 cause mappings.

These cases exercise a genuine fit error, a malformed data request and
an unsupported operator with the native runtime available. The frozen
comparison separately records the retired runner's rejection of the
same invalid input and estimator declaration.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.pipeline.dagml.errors import DagMlUnavailable, DagMlUnsupported, _reject_multi_model
from nirs4all.pipeline.dagml.rt import RT_ERROR_CAUSES, RtError

from ._datasets import dataset_path

pytestmark = [pytest.mark.parity, pytest.mark.slow]


def _invalid_hyperparam_pipeline() -> list:
    """A pipeline whose model carries structurally impossible hyperparameters.

    ``n_components`` far above the feature count is invalid for ``PLSRegression``
    on either engine; both reject it at fit (legacy: sklearn ``ValueError`` wrapped
    as a step failure; dag-ml: a native runtime-validation error). A fresh
    splitter+model instance per call avoids cross-test mutable-state sharing.
    """
    return [ShuffleSplit(n_splits=2, random_state=0), {"model": PLSRegression(n_components=99999)}]


def _valid_pipeline() -> list:
    """A minimal valid pipeline whose dataset load should be the first failure for bad dataset specs."""
    return [ShuffleSplit(n_splits=2, random_state=0), {"model": PLSRegression(n_components=2)}]


def test_invalid_pipeline_preserves_native_runtime_failure(monkeypatch, tmp_path) -> None:
    """A real impossible fit propagates as a DAG runtime error."""
    from dag_ml import DagMlRuntimeError
    from nirs4all_core import native_workspace

    from nirs4all.workspace.store import WorkspaceStore

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "invalid-fit"
    native_workspace(project, "create", project_id="bad-hyperparameters")
    with pytest.raises(DagMlRuntimeError, match=r"n_components.*99999") as error:
        nirs4all.run(
            pipeline=_invalid_hyperparam_pipeline(),
            dataset=DatasetConfigs(dataset_path("regression")),
            workspace_path=project, save_artifacts=False, save_charts=False,
            allow_fallback=False, verbose=0, engine="dag-ml",
        )

    mapped = RtError.runtime_error(error.value, verb="run")
    assert mapped.cause in RT_ERROR_CAUSES
    assert mapped.cause == "runtime_error"
    assert mapped.verb == "run"
    assert "n_components" in mapped.message
    assert native_workspace(project, "list", read_only=True)["result"]["runs"] == []
    with WorkspaceStore.open_readonly(project) as store:
        (failed,) = store.list_runs().to_dicts()
    assert failed["status"] == "failed" and "99999" in failed["error"]


def test_dagml_refusals_map_to_stable_rt_error_causes() -> None:
    """Each dag-ml refusal TYPE maps to its documented RT-003 / CAP-004 cause.

    Pins the migration table (``RT_spec.md`` RT-003) so the cause vocabulary is a
    fixed contract: ``DagMlUnsupported → unsupported_shape`` (exercised through the
    REAL ``_reject_multi_model`` refusal path, not just a constructed instance) and
    ``DagMlUnavailable → unavailable_backend``.
    """
    # Real refusal path: the multi-model guard raises DagMlUnsupported.
    with pytest.raises(DagMlUnsupported) as multi_model_exc:
        _reject_multi_model([{"model": PLSRegression(n_components=5)}, {"model": PLSRegression(n_components=7)}])
    assert RtError.from_dagml_error(multi_model_exc.value, verb="run").cause == "unsupported_shape"

    # DagMlUnsupported subclasses NotImplementedError — the contract that lets the
    # cutover fallback catch it; if that ever changes, the cause mapping is wrong.
    assert issubclass(DagMlUnsupported, NotImplementedError)
    assert RtError.from_dagml_error(DagMlUnsupported("an unsupported pipeline shape"), verb="run").cause == "unsupported_shape"

    # The narrow "backend not installed" refusal maps to unavailable_backend.
    assert RtError.from_dagml_error(DagMlUnavailable("neither dag-ml mechanism installed"), verb="run").cause == "unavailable_backend"

    # Every mapped cause is in the owned vocabulary.
    errors = [
        RtError.from_dagml_error(DagMlUnsupported("x"), verb="run"),
        RtError.from_dagml_error(DagMlUnavailable("y"), verb="run"),
        RtError.runtime_error(RuntimeError("z"), verb="run"),
        RtError.invalid_request(ValueError("bad dataset spec"), verb="run"),
    ]
    for error in errors:
        assert error.cause in RT_ERROR_CAUSES


def test_unsupported_operator_refusal_maps_to_unsupported_shape(tmp_path) -> None:
    """A dag-ml-only unsupported operator raises the catchable backend error and maps through ``RtError``."""
    from nirs4all.pipeline.dagml.steps import _assert_supported_operators

    with pytest.raises(DagMlUnsupported, match="custom controller") as excinfo:
        _assert_supported_operators([object()])

    error = RtError.from_dagml_error(excinfo.value, verb="run")
    assert error.cause == "unsupported_shape"
    assert error.verb == "run"
    assert error.cause in RT_ERROR_CAUSES


    with pytest.raises(RtError, match="custom controller") as public:
        nirs4all.run(
            [object()], (np.zeros((5, 2)), np.arange(5, dtype=float)),
            engine="dag-ml", allow_fallback=False, workspace_path=tmp_path / "unsupported",
            save_artifacts=False, save_charts=False, verbose=0,
        )
    assert public.value.cause == error.cause
    assert public.value.verb == error.verb


def test_invalid_dataset_spec_maps_to_invalid_request_before_fit(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The public data parser refuses the malformed partition before model fitting."""
    from nirs4all_core import native_workspace

    def forbidden_fit(*args, **kwargs):
        pytest.fail("malformed partition reached the estimator")

    monkeypatch.setattr(PLSRegression, "fit", forbidden_fit)
    workspace = tmp_path / "bad-dataset"
    native_workspace(workspace, "create", project_id="bad-dataset")
    before = native_workspace(workspace, "list", read_only=True)
    malformed_dataset = (np.zeros((5, 2)), np.arange(5, dtype=float), {"train": "bad"})
    with pytest.raises(ValueError, match="Invalid partition spec for 'train': bad") as excinfo:
        nirs4all.run(
            pipeline=_valid_pipeline(), dataset=malformed_dataset,
            engine="dag-ml", allow_fallback=False, workspace_path=workspace,
            save_artifacts=False, save_charts=False, verbose=0,
        )
    assert not isinstance(excinfo.value, (DagMlUnsupported, DagMlUnavailable))
    error = RtError.invalid_request(excinfo.value, verb="run")
    assert error.cause == "invalid_request"
    assert error.verb == "run"
    assert native_workspace(workspace, "list", read_only=True) == before
