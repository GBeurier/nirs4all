"""Check fitted transforms through real Core publication and cold Python replay."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.manifold import MDS
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, Normalizer, PowerTransformer, StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.workspace.store import WorkspaceStore

pytestmark = pytest.mark.sklearn


def test_target_paths_follow_each_model_and_training_scope(tmp_path: Path) -> None:
    rng = np.random.default_rng(744)
    x = rng.normal(size=(36, 5)).astype("float32")
    y = np.exp(0.65 * x[:, 0].astype(float)) + 0.1 * rng.normal(size=36)
    splitter = KFold(3, shuffle=True, random_state=5)
    recipe = [
        splitter,
        {"y_processing": StandardScaler()},
        {"model": Ridge(), "name": "linear"},
        {"y_processing": PowerTransformer(standardize=False)},
        {"model": Ridge(), "name": "nonlinear"},
    ]
    with nirs4all.run(
        recipe, (x, y), workspace_path=tmp_path / "workspace", save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        rows = result.predictions.to_dicts()
    for fold, (train, validation) in enumerate(splitter.split(x)):
        observed = [row for row in rows if row["partition"] == "val" and row["fold_id"] == str(fold)]
        assert sorted(row["model_name"] for row in observed) == ["linear", "nonlinear"]
        outputs = {}
        for row in observed:
            ids = np.asarray(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(ids), validation)
            path = [StandardScaler()]
            if row["model_name"] == "nonlinear":
                path.append(PowerTransformer(standardize=False))
            oracle = TransformedTargetRegressor(regressor=Ridge(), transformer=make_pipeline(*path)).fit(x[train], y[train])
            # The host promotes the fitted float32 model output to the
            # original target precision before applying the inverse path.
            raw = oracle.regressor_.predict(x[ids]).astype(np.float64).reshape(-1, 1)
            expected = oracle.transformer_.inverse_transform(raw).ravel()
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(np.ravel(row["y_true"]), y[ids])
            assert row["val_score"] == pytest.approx(np.sqrt(np.mean((y[ids] - expected) ** 2)), abs=1e-12)
            outputs[row["model_name"]] = expected[np.argsort(ids)]
        assert np.max(np.abs(outputs["linear"] - outputs["nonlinear"])) > 1e-2


@pytest.mark.parametrize("target", [False, True], ids=["features", "target"])
def test_workspace_refuses_non_replayable_transform_before_publication(tmp_path: Path, target: bool) -> None:
    X = np.arange(16.0).reshape(8, 2)
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="transform-admission")
    before = native_workspace(project, "list", read_only=True, verify_objects=True)
    # Equal input and output widths make silent omission indistinguishable by shape.
    transformer = {"y_processing": Normalizer()} if target else MDS(n_components=2, n_init=1, random_state=1)
    with (
        patch.object(MDS, "fit_transform", side_effect=AssertionError("Unsupported feature transform was fitted")),
        patch.object(Normalizer, "fit", side_effect=AssertionError("Noninvertible target transform was fitted")),
        patch.object(Ridge, "fit", side_effect=AssertionError("Unsupported transform was skipped")),
        patch.object(Ridge, "predict", side_effect=AssertionError("Unsupported transform was skipped")),
        pytest.raises(RtError, match="Normalizer has none" if target else "MDS.*needs fit/transform"),
    ):
        nirs4all.run(
            [transformer, KFold(2), Ridge()], (X, X[:, 0]), engine="dag-ml",
            workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
        )
    assert native_workspace(project, "list", read_only=True, verify_objects=True) == before
    assert not list((project / "objects").iterdir())


@pytest.fixture(scope="module")
def published_target_chain(tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest):
    from nirs4all.data import SpectroDataset

    X = np.arange(16.0).reshape(8, 2)
    y = (30 + X[:, 0] ** 2).reshape(-1, 1)
    data = SpectroDataset("target transform")
    data.set_task_type("regression")
    data.add_samples(X, indexes={"partition": "train"})
    data.add_targets(y.ravel())
    # SpectroDataset admits float32 features; use precisely that training input.
    X_train = X.astype(np.float32)
    np.testing.assert_array_equal(data.x({"partition": "train"}), X_train)
    second_class = PowerTransformer if getattr(request, "param", False) else MinMaxScaler
    second_params = {"standardize": False} if second_class is PowerTransformer else {}
    first = StandardScaler().fit(y)
    second = second_class(**second_params).fit(first.transform(y))
    model = Ridge().fit(X_train, second.transform(first.transform(y)).ravel())
    fresh = X[::-1] + 0.125
    sample_ids = [f"fresh.{i}" for i in [3, 10, 4, 1, 9, 2, 5, 6]]
    scaled = model.predict(fresh.astype(np.float32)).astype(np.float64).reshape(-1, 1)
    expected = first.inverse_transform(second.inverse_transform(scaled)).ravel()
    omitted = Ridge().fit(X_train, first.transform(y).ravel())
    without_second = first.inverse_transform(omitted.predict(fresh.astype(np.float32)).astype(np.float64)[:, None]).ravel()
    if second_class is PowerTransformer:
        assert np.max(np.abs(without_second - expected)) > 1
    else:
        wrong_order = second.inverse_transform(first.inverse_transform(scaled)).ravel()
        assert np.max(np.abs(wrong_order - expected)) > 1

    directory = tmp_path_factory.mktemp("target-transform")
    project = directory / "workspace"
    native_workspace(project, "create", project_id="target-transform-replay")
    with nirs4all.run(
        [{"y_processing": StandardScaler()}, {"y_processing": second_class(**second_params)}, KFold(2), Ridge()],
        data, engine="dag-ml", workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        selected = result.best.copy()
    archive = directory / "model.n4a"
    with WorkspaceStore.open_readonly(project) as workspace:
        workspace.export_chain(selected["chain_id"], archive)
    return project, selected, archive, fresh, sample_ids, expected, second_class


@pytest.mark.parametrize("route", ["store", "n4a"])
@pytest.mark.parametrize("published_target_chain", [False, True], ids=["affine", "nonaffine"], indirect=True)
def test_prediction_inverts_all_target_stages_in_reverse_order(published_target_chain, route: str) -> None:
    project, selected, archive, fresh, sample_ids, expected, second_class = published_target_chain
    before = native_workspace(project, "list", read_only=True, verify_objects=True)
    source = selected if route == "store" else archive
    second_inverse = second_class.inverse_transform
    standard_inverse = StandardScaler.inverse_transform
    calls = []

    def inverse_second(self, values):
        calls.append(second_class.__name__)
        return second_inverse(self, values)

    def standard(self, values, *args, **kwargs):
        calls.append("StandardScaler")
        return standard_inverse(self, values, *args, **kwargs)

    with (
        patch.object(Ridge, "fit", side_effect=AssertionError("Replay refitted Ridge")),
        patch.object(StandardScaler, "fit", side_effect=AssertionError("Replay refitted StandardScaler")),
        patch.object(second_class, "fit", side_effect=AssertionError("Replay refitted the second target transform")),
        patch.object(second_class, "inverse_transform", inverse_second),
        patch.object(StandardScaler, "inverse_transform", standard),
    ):
        restored = nirs4all.predict(
            model=source, data={"X": fresh, "sample_ids": sample_ids}, trust_host_state=route == "store",
        )
    assert restored.sample_ids == sample_ids
    np.testing.assert_allclose(restored.y_pred.ravel(), expected, rtol=0, atol=1e-12)
    assert calls == [second_class.__name__, "StandardScaler"]
    assert native_workspace(project, "list", read_only=True, verify_objects=True) == before


def test_workspace_refuses_script_export_for_retained_transform(published_target_chain, tmp_path: Path) -> None:
    project, selected, *_ = published_target_chain
    script = tmp_path / "model.n4a.py"
    before = native_workspace(project, "list", read_only=True, verify_objects=True)
    with (
        WorkspaceStore.open_readonly(project) as workspace,
        patch("joblib.load", side_effect=AssertionError("Unavailable export loaded fitted state")),
        pytest.raises(NotImplementedError, match="export as n4a archives"),
    ):
        workspace.export_chain(selected["chain_id"], script, format="n4a.py")
    assert not script.exists()
    assert native_workspace(project, "list", read_only=True, verify_objects=True) == before
