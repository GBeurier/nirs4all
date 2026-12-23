"""Public array admission and generated feature-channel contracts."""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

import nirs4all
from nirs4all.operators.transforms import StandardNormalVariate
from nirs4all.pipeline.config.component_serialization import deserialize_component
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs


def test_run_rejects_mismatched_tuple_row_counts(tmp_path):
    x = np.arange(60, dtype=np.float64).reshape(15, 4)
    y = np.arange(12, dtype=np.float64)
    project = tmp_path / "project"
    with pytest.raises(ValueError, match="X and y must have the same number of rows"):
        nirs4all.run([KFold(3), PLSRegression(n_components=2)], (x, y, {"train": 10}), workspace_path=project)
    assert not project.exists()


@pytest.mark.parametrize("submitted", [False, True], ids=["recipe", "draw"])
def test_generated_methods_feature_channels_keep_each_candidate_predictions(tmp_path, submitted):
    rng = np.random.default_rng(42)
    x = rng.uniform(0.1, 2, (24, 8))
    y = x[:, 0] + x[:, 2] ** 2 + x[:, 4] * x[:, 5]
    recipe = [
        MinMaxScaler(),
        {"feature_augmentation": {
            "_or_": [roles.Detrend, roles.FirstDerivative, roles.Gaussian, StandardNormalVariate],
            "pick": 1,
            "count": 3,
        }},
        KFold(3, shuffle=True),
        {"model": PLSRegression(n_components=2)},
    ]
    name = "augmentation"
    campaign = PipelineConfigs(recipe, name if submitted else f"{name}_p0", random_state=42)
    with nirs4all.run(
        campaign if submitted else recipe, (x, y), name=name, workspace_path=tmp_path / "campaign", random_state=42,
        save_artifacts=not submitted, save_charts=False, refit=True, verbose=0,
    ) as result:
        validation = result.predictions.get_oof_predictions()
        final = result.predictions.filter_predictions(partition="train", fold_id="final")

    assert {row["config_name"] for row in validation} == set(campaign.names)
    assert len(validation) == 3 * len(campaign.names) == 9
    pooled_errors = {}
    fitted = {}
    for name, steps in zip(campaign.names, campaign.steps, strict=True):
        operations = deserialize_component(steps)[1]["feature_augmentation"]
        if not isinstance(operations, list):
            operations = [operations]
        channels = [("original", FunctionTransformer())]
        channels.extend((f"aug{index}", op() if isinstance(op, type) else op) for index, op in enumerate(operations))
        oracle = make_pipeline(MinMaxScaler(), FeatureUnion(channels), PLSRegression(n_components=2))
        rows = {str(row["fold_id"]): row for row in validation if row["config_name"] == name}
        assert set(rows) == {"0", "1", "2"}
        # Core's mixed Methods path widens the SDK's float32 feature buffer
        # before scaling. The all-Python StandardNormalVariate variant keeps float32.
        x_input = x.astype(np.float32)
        if any(isinstance(op, (roles.Detrend, roles.FirstDerivative, roles.Gaussian)) for op in operations):
            x_input = x_input.astype(np.float64)
        expected = np.empty_like(y)
        for fold, (train, val) in enumerate(KFold(3, shuffle=True, random_state=42).split(x)):
            row = rows[str(fold)]
            ids = np.asarray(row["sample_indices"])
            assert set(ids) == set(val)
            oracle.fit(x_input[train], y[train])
            np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), y[ids])
            expected[ids] = oracle.predict(x_input[ids])
            np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), expected[ids], rtol=0, atol=1e-10)
            assert row["val_score"] == pytest.approx(np.sqrt(np.mean((y[ids] - expected[ids]) ** 2)), abs=1e-12)
        pooled_errors[name] = np.mean((y - expected) ** 2)
        fitted[name] = oracle.fit(x_input, y).predict(x_input)

    winner = min(pooled_errors, key=pooled_errors.__getitem__)
    (refit,) = final
    assert refit["config_name"] == f"{winner}_refit"
    ids = np.asarray(refit["sample_indices"])
    assert set(ids) == set(range(len(y)))
    np.testing.assert_allclose(np.asarray(refit["y_pred"]).ravel(), fitted[winner][ids], rtol=0, atol=1e-10)


def test_an_unknown_feature_augmentation_action_is_refused_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(PLSRegression, "fit", lambda *args, **kwargs: pytest.fail("unexpected model fit"))
    x = np.random.default_rng(42).uniform(0.1, 2, (24, 8))
    recipe = [{"feature_augmentation": [MinMaxScaler()], "action": "append"}, KFold(3), {"model": PLSRegression(n_components=2)}]
    with pytest.raises(ValueError, match=r"invalid feature_augmentation action 'append'; must be one of \['add', 'extend', 'replace'\]"):
        nirs4all.run(recipe, (x, x[:, 0]), workspace_path=tmp_path, save_charts=False, verbose=0)
