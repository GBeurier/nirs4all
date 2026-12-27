"""Host and public execution regressions for DGA-01 through DGA-05 and DGC-03.

Exercise real dataset mutation, expansion, dispatch and fold construction;
stop at the native execution boundary in host tests and run the public DAG lane.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

import nirs4all.api  # noqa: F401 - initialize public exports before importing backend modules
from nirs4all import RunResult
from nirs4all.data import SpectroDataset
from nirs4all.operators.models.meta import MetaModel


@pytest.fixture
def spectro() -> SpectroDataset:
    rng = np.random.default_rng(19)
    features = rng.normal(size=(24, 6))
    dataset = SpectroDataset("audit-run")
    dataset.add_samples(features, {"partition": "train"})
    dataset.add_targets(features[:, 0] - features[:, 1])
    dataset.add_metadata(np.repeat(np.arange(6), 4), headers=["group"])
    dataset.set_folds([(list(range(12)), list(range(12, 24)))])
    return dataset


def test_native_stacking_consumes_only_prediction_features(spectro: SpectroDataset) -> None:
    import nirs4all

    pipeline: list[Any] = [
        KFold(3),
        {"model": Ridge(1)},
        {"model": Ridge(2)},
        {"model": MetaModel(model=Ridge(0.1)), "name": "FirstMeta"},
        {"model": MetaModel(model=Ridge(0.2), source_models=["FirstMeta"]), "name": "SecondMeta"},
    ]
    result = nirs4all.run(pipeline, spectro, refit=True, save_artifacts=False, verbose=0, save_charts=False)
    assert np.isfinite(result.cv_best_score)


def test_public_dag_run_fails_closed(spectro: SpectroDataset, tmp_path: Path) -> None:
    from nirs4all import run

    result = run([StandardScaler(), KFold(2), Ridge()], spectro,
                 save_artifacts=False, save_charts=False, workspace_path=tmp_path / "valid")
    try:
        assert result.num_predictions > 0
        assert np.isfinite(result.cv_best_score)
    finally:
        result.close()

    with pytest.raises(ValueError, match="n_components=10"):
        run([PCA(n_components=10), KFold(2), Ridge()], spectro,
            save_artifacts=False, save_charts=False, workspace_path=tmp_path / "failed")


def test_public_augmentation_then_plain_cv_preserves_input(spectro: SpectroDataset) -> None:
    from nirs4all import run

    original = spectro.x()
    augmentation = {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1}}
    for prefix in ([augmentation], []):
        result = run([*prefix, KFold(3), {"model": Ridge()}], spectro, save_artifacts=False, save_charts=False, verbose=0)
        assert isinstance(result, RunResult)
        try:
            assert result.num_predictions > 0
            assert spectro.num_samples == 24
            np.testing.assert_array_equal(spectro.x(), original)
        finally:
            result.close()


@pytest.mark.parametrize(
    ("generator", "seeded_alphas", "override_alphas"),
    [
        ("sample", [0.639426798458, 0.0250107552227], [0.844421851525, 0.75795440294]),
        ("nested", [0.639426798458, 0.0250107552227], [0.844421851525, 0.75795440294]),
        ("weighted_or", [0.9, 0.1], [0.9, 0.5]),
    ],
    ids=["sample", "nested", "weighted_or"],
)
def test_public_random_operator_sweep_keeps_parameters_and_labels_aligned(
    spectro: SpectroDataset, generator: str, seeded_alphas: list[float], override_alphas: list[float],
) -> None:
    from nirs4all import run

    features = spectro.x({"partition": "train"}, layout="2d")
    targets = spectro.y({"partition": "train"}).reshape(-1)
    for seed, node_seed, expected_alphas in ((42, None, seeded_alphas), (17, 0, override_alphas)):
        modifiers = {"count": 2} if node_seed is None else {"count": 2, "_seed_": node_seed}
        model_step: dict[str, Any]
        if generator in ("sample", "nested"):
            sample = {"_sample_": {"distribution": "uniform", "from": 0, "to": 1, "num": 4}, **modifiers}
            if generator == "nested":
                model_step = {"model": {"class": "sklearn.linear_model.Ridge", "params": {"alpha": sample}}}
            else:
                model_step = {**sample, "param": "alpha", "model": Ridge}
        else:
            model_step = {
                "model": {"_or_": [Ridge(alpha=0.1), Ridge(alpha=0.5), Ridge(alpha=0.9)], "_weights_": [1, 2, 3], **modifiers},
            }
        pipeline = [KFold(3), model_step]
        with run(
            pipeline, spectro, name="seed_probe", random_state=seed, refit=False,
            save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            rows = result.predictions.filter_predictions(partition="val")
            cv_rows = [row for row in rows if str(row["fold_id"]) in {"fold0", "fold1", "fold2"}]
            assert len(cv_rows) == 6
            fold_rows = {(row["params"]["alpha"], str(row["fold_id"])): row["val_score"] for row in cv_rows}
            alphas = list(dict.fromkeys(row["params"]["alpha"] for row in cv_rows))
            np.testing.assert_allclose(alphas, expected_alphas, rtol=1e-11)
            assert len({row["config_name"] for row in cv_rows}) == 2
            for alpha in alphas:
                for index, (train, validation) in enumerate(KFold(3).split(features)):
                    predicted = Ridge(alpha=alpha).fit(features[train], targets[train]).predict(features[validation])
                    # Keep the dataset dtype for fit and score observations in f64 as DAG-ML does.
                    residuals = predicted.astype(np.float64) - targets[validation].astype(np.float64)
                    rmse = np.sqrt(np.mean(residuals**2))
                    np.testing.assert_allclose(fold_rows[alpha, f"fold{index}"], rmse, rtol=1e-12)


def test_random_state_repeats_the_choice_of_transform_combinations(spectro: SpectroDataset) -> None:
    from nirs4all import run

    features = spectro.x({"partition": "train"}, layout="2d")
    targets = spectro.y({"partition": "train"}).reshape(-1)
    choice = {"_or_": [StandardScaler(), MinMaxScaler(), Normalizer(), PCA(2)], "pick": 2, "count": 2}

    def scores() -> list[list[float]]:
        with run(
            [KFold(3), {"feature_augmentation": choice}, Ridge(0.5)], spectro,
            random_state=1, refit=False, save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            rows = [row for row in result.predictions.filter_predictions(partition="val") if str(row["fold_id"]) in {"fold0", "fold1", "fold2"}]
        names = list(dict.fromkeys(row["config_name"] for row in rows))
        return [[row["val_score"] for row in sorted(rows, key=lambda row: str(row["fold_id"])) if row["config_name"] == name] for name in names]

    expected = []
    for pair in ((StandardScaler(), Normalizer()), (MinMaxScaler(), PCA(2))):
        expected.append([])
        for train, validation in KFold(3).split(features):
            blocks = [(features[train], features[validation])]
            blocks += [(step.fit(features[train]).transform(features[train]), step.transform(features[validation])) for step in pair]
            fitted = Ridge(0.5).fit(np.hstack([block[0] for block in blocks]), targets[train])
            errors = fitted.predict(np.hstack([block[1] for block in blocks])) - targets[validation]
            expected[-1].append(np.sqrt(np.mean(errors**2)))
    for observed in (scores(), scores()):
        np.testing.assert_allclose(sorted(observed), sorted(expected), rtol=1e-5)


@pytest.mark.parametrize("inside_merge", [False, True])
def test_public_dict_split_checkpoint_branches(spectro: SpectroDataset, inside_merge: bool) -> None:
    from nirs4all import run

    first, last = {"model": PLSRegression(2)}, {"model": Ridge()}
    branch = {"branch": [[StandardScaler()], [MinMaxScaler()]]}
    body = [branch, first, {"merge": "features"}, last] if inside_merge else [first, branch, last]
    result = run([{"split": KFold(3)}, *body], spectro, refit=False, save_artifacts=False, save_charts=False, verbose=0)
    assert isinstance(result, RunResult)
    try:
        rows = result.predictions.filter_predictions()
        assert rows and all(row["fold_id"] != "final" for row in rows)
        # Inside the merge: one first model per branch, then a single last model on the merged features.
        # Before the branch: a single first model, then one last model per branch.
        assert len({(row["model_name"], row["branch_name"]) for row in rows}) == 3
    finally:
        result.close()
