"""Measure the concrete owner model behind normalized training descriptors."""

from unittest.mock import patch

import pytest
from sklearn.ensemble import AdaBoostRegressor
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.model_selection import KFold

from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline


def test_host_workspace_admits_training_controls_on_measured_sgd():
    descriptor = {
        "model": SGDRegressor(random_state=7, shuffle=False, max_iter=2, tol=None),
        "model_params": {"alpha": 0.02},
        "train_params": {"eta0": 0.01},
        "refit_params": {"warm_start": True, "warm_start_fold": "fold1", "max_iter": 3},
        "fit_inputs": {},
        "name": "warm-start",
    }
    assert check_host_pipeline([KFold(3), descriptor]) == set()
    assert descriptor["model"].max_iter == 2


@pytest.mark.parametrize("model", ["third_party.models.Ridge", {"class": "third_party.models.Ridge"}])
def test_host_workspace_refuses_unresolved_model_without_deserializing(model):
    with (
        patch("nirs4all.pipeline.steps.parser.deserialize_component", side_effect=AssertionError("unexpected import")),
        pytest.raises(ValueError, match="requires a measured scikit-learn or Methods estimator"),
    ):
        check_host_pipeline([{"model": model, "name": "unmeasured"}])


@pytest.mark.parametrize("field", ["model_params", "train_params", "refit_params"])
def test_host_workspace_refuses_nested_estimator_substitution(field):
    class UnmeasuredRidge(Ridge):
        pass

    descriptor = {"model": AdaBoostRegressor(), field: {"estimator": UnmeasuredRidge()}}
    with pytest.raises(ValueError, match="fixed components without nested estimators"):
        check_host_pipeline([descriptor])


@pytest.mark.parametrize("component", ["multimodal", "pipeline"])
def test_host_workspace_refuses_unmeasured_estimator_in_measured_composite(component):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from nirs4all.operators.models.multimodal import MultimodalRegressor

    class UnmeasuredRidge(Ridge):
        pass

    model = UnmeasuredRidge()
    model = MultimodalRegressor({"nir": StandardScaler()}, model) if component == "multimodal" else make_pipeline(StandardScaler(), model)
    with pytest.raises(ValueError, match="requires a measured scikit-learn or Methods estimator"):
        check_host_pipeline([KFold(3), {"model": model}])


@pytest.mark.parametrize("field", ["model_params", "refit_params"])
def test_host_workspace_refuses_nested_override_in_measured_composite(field):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from nirs4all.operators.models.multimodal import MultimodalRegressor

    model = MultimodalRegressor({"nir": StandardScaler()}, make_pipeline(StandardScaler(), Ridge()))
    with pytest.raises(ValueError, match="fixed components without nested estimators"):
        check_host_pipeline([KFold(3), {"model": model, field: {"model__ridge": Ridge(alpha=2)}}])


def test_host_workspace_checks_members_of_by_source_branch():
    from sklearn.preprocessing import StandardScaler

    class UnmeasuredScaler(StandardScaler):
        pass

    def pipeline(transform):
        return [KFold(3), {"branch": {"by_source": True, "steps": [transform]}}, {"merge": "auto"}, Ridge()]

    assert check_host_pipeline(pipeline(StandardScaler())) == {"sdk-multimodal"}
    with pytest.raises(ValueError, match="requires transforms"):
        check_host_pipeline(pipeline(UnmeasuredScaler()))


def test_measured_multimodal_workspace_replays_sklearn_pipeline_after_close(tmp_path):
    import numpy as np
    from nirs4all_io import MultimodalDataset, TensorSource
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    import nirs4all
    from nirs4all.operators.models.multimodal import MultimodalRegressor
    from nirs4all.workspace.store import WorkspaceStore

    rng = np.random.default_rng(16)
    nir, vis = rng.normal(size=(2, 24, 3))
    y = 2 * nir[:, 1] + vis[:, 2] - 3 * vis[:, 0]
    ids = [f"specimen-{31 - 2 * i}" for i in range(len(y))]
    data = MultimodalDataset(
        {
            "nir": TensorSource(nir, ids, representation_id="signal_1d"),
            "vis": TensorSource(vis, ids, representation_id="signal_1d"),
        },
        sample_ids=ids, y=y, partitions=["train"] * 18 + ["test"] * 6, name="measured-multimodal",
    )
    model = MultimodalRegressor({"nir": StandardScaler(), "vis": StandardScaler()}, make_pipeline(StandardScaler(), Ridge(alpha=0.4)))
    workspace = tmp_path / "workspace"
    with nirs4all.run(
        [KFold(3), {"model": model}], data, workspace_path=workspace,
        engine="dag-ml", refit=True, save_artifacts=True, save_charts=False, verbose=0,
    ) as training:
        (dataset,) = training.per_dataset.values()
        chain_id = dataset["run_id"]

    order = [22, 18, 23]
    observed_ids = [ids[i] for i in order]
    inference = MultimodalDataset(
        {name: TensorSource(values[order], observed_ids, representation_id="signal_1d")
         for name, values in (("nir", nir), ("vis", vis))},
        sample_ids=observed_ids, partitions=["predict"] * len(order),
    )
    args = {"chain_id": chain_id, "data": inference, "workspace_path": workspace, "engine": "dag-ml"}
    with patch("joblib.load", side_effect=AssertionError("inspection loaded fitted state")):
        with WorkspaceStore.open_readonly(workspace) as reopened:
            assert reopened.get_chain(chain_id) is not None
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(**args)
    with patch.object(Ridge, "fit", side_effect=AssertionError("cold replay refitted the model")):
        result = nirs4all.predict(**args, trust_host_state=True)
    nir_scale, vis_scale = StandardScaler().fit(nir[:18]), StandardScaler().fit(vis[:18])
    expected_train = np.column_stack((nir_scale.transform(nir[:18]), vis_scale.transform(vis[:18])))
    expected_inference = np.column_stack((nir_scale.transform(nir[order]), vis_scale.transform(vis[order])))
    oracle = make_pipeline(StandardScaler(), Ridge(alpha=0.4)).fit(expected_train, y[:18])
    assert list(result.sample_ids) == observed_ids
    np.testing.assert_allclose(np.ravel(result.y_pred), oracle.predict(expected_inference), rtol=1e-6, atol=1e-7)
