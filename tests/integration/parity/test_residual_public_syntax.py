"""Legacy ResidualModel syntax reaches the native graph and replays its result."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models.residual import ResidualModel


@pytest.mark.parity
@pytest.mark.parametrize("syntax", ["direct", "residual_instance", "nested_direct", "nested_model", "nested_residual_dict"])
def test_residual_public_instance_forms_refit_and_replay(tmp_path, syntax: str) -> None:
    """Legacy instance and one-level subpipeline forms retain native replay."""

    rng = np.random.default_rng(917)
    features = rng.normal(size=(28, 7))
    targets = 2 * features[:, 0] - features[:, 1] + 0.1 * rng.normal(size=28)

    def dataset() -> SpectroDataset:
        result = SpectroDataset("residual_public_instance")
        result.add_samples(features[:24], {"partition": "train"}, feature_names=[str(index) for index in range(7)])
        result.add_samples(features[24:], {"partition": "test"})
        result.add_targets(targets.reshape(-1, 1))
        return result

    def pipeline() -> list:
        operator = ResidualModel(base=Ridge(alpha=1.0), learner=Ridge(alpha=1.0), gate=False)
        if syntax == "direct":
            step = operator
        elif syntax == "residual_instance":
            step = {"residual": operator}
        elif syntax == "nested_direct":
            step = [operator]
        elif syntax == "nested_model":
            step = [{"model": operator}]
        else:
            step = [{"residual": {"base": Ridge(alpha=1.0), "learner": Ridge(alpha=1.0), "gate": False}}]
        return [KFold(2, shuffle=True, random_state=1), step]

    native = nirs4all.run(pipeline(), dataset(), refit=True,
                          workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0)
    try:
        assert np.isfinite(native.best.score())
        assert np.isfinite(native.best.score("test.rmse"))
        archive = native.export(tmp_path / "residual_instance.n4a")
        predicted = np.asarray(nirs4all.predict(archive, features[24:]).predicted).ravel()
        assert np.sqrt(np.mean((targets[24:] - predicted) ** 2)) == pytest.approx(native.best.score("test.rmse"), abs=1e-5)
    finally:
        native.close()


