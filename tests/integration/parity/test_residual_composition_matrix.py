"""ResidualModel variant selection composes with target and feature prefixes."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models.residual import ResidualModel
from tests._core_reads import lines


@pytest.mark.parity
@pytest.mark.parametrize("prefix", ["target_processing", "feature_merge"])
def test_residual_choices_after_prefix_refit_and_replay(tmp_path, prefix: str) -> None:
    """A 2×2 base/learner choice keeps its native winner through archive replay."""

    rng = np.random.default_rng(920)
    features = rng.normal(size=(34, 8))
    targets = 2 * features[:, 0] - features[:, 1] + 0.1 * rng.normal(size=34)

    def dataset() -> SpectroDataset:
        result = SpectroDataset("residual_composition_matrix")
        result.add_samples(features[:30], {"partition": "train"}, feature_names=[str(index) for index in range(8)])
        result.add_samples(features[30:], {"partition": "test"})
        result.add_targets(targets.reshape(-1, 1))
        return result

    def pipeline() -> list:
        prefix_steps = (
            [{"y_processing": StandardScaler()}]
            if prefix == "target_processing"
            else [{"branch": [[StandardScaler()], [MinMaxScaler()]]}, {"merge": "features"}]
        )
        return [
            KFold(2, shuffle=True, random_state=1),
            *prefix_steps,
            {"residual": {
                "base": {"_or_": [PLSRegression(n_components=2), Ridge(alpha=1.0)]},
                "learner": {"_or_": [Ridge(alpha=0.5), ElasticNet(alpha=0.02, max_iter=1000)]},
                "gate": "auto",
            }},
        ]

    native = nirs4all.run(pipeline(), dataset(), refit=True,
                          workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0)
    try:
        names = {f"Residual_{base}+{learner}" for base in ("PLSRegression", "Ridge") for learner in ("Ridge", "ElasticNet")}
        scores = {row["name"]: row["score"] for row in lines(native, partition="cv", fold="folds") if row["name"] in names}
        assert scores.keys() == names and np.isfinite(list(scores.values())).all()
        assert native.best.name == min(scores, key=scores.__getitem__)
        assert np.isfinite(native.best.score("test.rmse"))
        archive = native.export(tmp_path / "residual_composition.n4a")
        predicted = np.asarray(nirs4all.predict(archive, features[30:]).predicted).ravel()
        assert np.sqrt(np.mean((targets[30:] - predicted) ** 2)) == pytest.approx(native.best.score("test.rmse"), abs=1e-5)
    finally:
        native.close()


@pytest.mark.parity
def test_residual_after_target_and_prediction_feature_join_keeps_pls_fit_scope(tmp_path) -> None:
    """Native OOF features compose with target preprocessing and residual replay."""

    rng = np.random.default_rng(922)
    features = rng.normal(size=(34, 8))
    targets = 2 * features[:, 0] - features[:, 1] + 0.1 * rng.normal(size=34)

    def dataset() -> SpectroDataset:
        result = SpectroDataset("residual_prediction_join_small")
        result.add_samples(features[:30], {"partition": "train"}, feature_names=[str(index) for index in range(8)])
        result.add_samples(features[30:], {"partition": "test"})
        result.add_targets(targets.reshape(-1, 1))
        return result

    def pipeline() -> list:
        return [
            KFold(2, shuffle=True, random_state=1),
            {"y_processing": StandardScaler()},
            {"branch": [[{"model": Ridge(alpha=1.0)}], [{"model": Ridge(alpha=2.0)}]]},
            {"merge": "predictions"},
            {"model": ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(), gate="auto")},
        ]

    native = nirs4all.run(pipeline(), dataset(), refit=True,
                          workspace_path=tmp_path / "native_join", save_artifacts=False, save_charts=False, verbose=0)
    try:
        assert np.isfinite(native.best.score())
        archive = native.export(tmp_path / "residual_prediction_join_small.n4a")
        predicted = np.asarray(nirs4all.predict(archive, features[30:]).predicted).ravel()
        assert np.sqrt(np.mean((targets[30:] - predicted) ** 2)) == pytest.approx(native.best.score("test.rmse"), abs=1e-5)
    finally:
        native.close()


