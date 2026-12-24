"""The scores of a run are those of the model that the user takes away.

For each shape of recipe, with a separate test set, these predictions are equal:
the final test rows of the run, the exported archive, and the model of the stored
workspace. ``best_score`` is the metric of these predictions, and ``export()``
without argument gives the model of ``result.best``. Every row of the run, folds
and their averages included, has its predictions, and its score is their metric.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, ShuffleSplit, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, Normalizer, PowerTransformer, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.operators.models.selection import TopKByMetricSelector

N_TRAIN, N_ROWS, WIDTH = 54, 72, 14
CV = KFold(3, shuffle=True, random_state=42)
SKF = StratifiedKFold(3, shuffle=True, random_state=1)
STACK, MEAN, JOIN = {"merge": "predictions"}, {"merge": "mean"}, {"merge": "concat"}

# Base models that differ clearly from each other: a missing one changes the predictions.
LINEAR = {"model": Ridge(alpha=0.01)}
FLAT = {"model": Ridge(alpha=1000.0)}
NEAR = {"model": KNeighborsRegressor(3)}
TREE = {"model": DecisionTreeRegressor(max_depth=4, random_state=3)}
SCALED_Y = {"y_processing": StandardScaler()}
RIDGE_GRID = {"_grid_": {"alpha": [1e4, 0.01]}, "model": Ridge}
TUNED = {"model": Ridge(), "finetune_params": {"n_trials": 3, "sampler": "grid", "model_params": {"alpha": [1e4, 1.0, 0.01]}}}
LOGISTIC, NEAREST = {"model": LogisticRegression(max_iter=2000)}, {"model": KNeighborsClassifier(1)}


def _pca(components: int = 3) -> PCA:
    return PCA(components, random_state=0)


def _noise(seed: int = 42) -> dict[str, Any]:
    return {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.05)], "count": 1, "selection": "all", "random_state": seed}}


def _named(step: dict[str, Any], name: str) -> dict[str, Any]:
    return {**step, "name": name}


def _network() -> dict[str, Any]:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    return {"model": torch.nn.Sequential(torch.nn.Linear(23, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)), "train_params": {"epochs": 5, "batch_size": 16}}


@dataclass
class Shape:
    """A recipe, its data, and the number of models that the run must report on the test set."""

    steps: Callable[[], list[Any]]
    models: int = 1
    options: dict[str, Any] = field(default_factory=dict)


SHAPES = {
    # several models in sequence
    "transform_after_the_last_model": Shape(lambda: [CV, FLAT, _pca(), LINEAR, _pca(2)], 2),
    "target_scaled_between_models": Shape(lambda: [CV, FLAT, SCALED_Y, LINEAR, NEAR], 3),
    "refit_params_of_one_model": Shape(lambda: [CV, FLAT, {**LINEAR, "refit_params": {"alpha": 50.0}}, NEAR], 3),
    # branches without a merge
    "branches_with_unequal_models": Shape(lambda: [CV, {"branch": [[FLAT, _pca(), LINEAR], [NEAR]]}], 3),
    "one_model_for_named_branches": Shape(lambda: [CV, {"branch": {"z": [_pca(5)], "a": [_pca(1)]}}, LINEAR], 2),
    # merges
    "mean_with_target_per_branch": Shape(lambda: [CV, {"branch": [[SCALED_Y, FLAT, _pca(), LINEAR], [{"y_processing": MinMaxScaler()}, NEAR]]}, MEAN]),
    "features_with_an_empty_branch": Shape(lambda: [CV, StandardScaler(), {"branch": [[], [_pca(2)], [Normalizer()]]}, {"merge": "features"}, _pca(4), SCALED_Y, NEAR]),
    "features_then_a_final_model": Shape(lambda: [CV, {"branch": [[_pca(4)], [Normalizer()]]}, {"merge": "features"}, NEAR, LINEAR, {"model": MetaModel(Ridge(alpha=0.5))}]),
    "mixed_merge_out_of_order": Shape(lambda: [CV, {"branch": [[FLAT], [_pca(2)], [LINEAR], [StandardScaler()]]}, {"merge": {"features": [3, 1], "predictions": [2, 0]}}, TREE]),
    "stack_with_a_tuned_base": Shape(lambda: [CV, {"branch": [[TUNED], [_pca(), NEAR]]}, STACK, TREE]),
    # models that read models
    "final_models_on_two_levels": Shape(
        lambda: [
            CV,
            _named(LINEAR, "a"),
            _named(NEAR, "c"),
            {"name": "m1", "model": MetaModel(Ridge(), source_models=["c"])},
            {"name": "m2", "model": MetaModel(Ridge(), source_models=["m1", "a"])},
        ]
    ),
    "final_model_on_the_best_two": Shape(lambda: [CV, _named(FLAT, "f"), _named(LINEAR, "a"), _named(NEAR, "c"), {"model": MetaModel(Ridge(alpha=0.5), selector=TopKByMetricSelector(k=2, metric="rmse"))}]),
    "residual_of_two_branches": Shape(lambda: [CV, {"branch": [[LINEAR], [_pca(), NEAR]]}, STACK, {"model": ResidualModel(base=PLSRegression(1), learner=KNeighborsRegressor(3))}]),
    # choices
    "cartesian_choice": Shape(lambda: [CV, {"_cartesian_": [{"_or_": [StandardScaler(), Normalizer()]}, {"_or_": [_pca(1), _pca(4), None]}]}, LINEAR]),
    "choice_before_two_models": Shape(lambda: [CV, {"_or_": [_pca(1), StandardScaler()]}, FLAT, LINEAR], 2),
    "grid_of_the_second_model": Shape(lambda: [CV, NEAR, RIDGE_GRID], 2),
    "choice_of_target_scaling": Shape(lambda: [CV, {"y_processing": {"_or_": [MinMaxScaler(), PowerTransformer()]}}, {"model": SVR()}]),
    # groups, sources and repetitions
    "sites_with_their_own_steps": Shape(
        lambda: [
            CV,
            {"branch": {"by_metadata": "site", "steps": {"A": [StandardScaler(), _pca(4)], "B": [_pca(4)], "C": [Normalizer(), _pca(4)]}}},
            JOIN,
            NEAR,
        ],
        options={"site": True},
    ),
    "text_classes_per_site": Shape(lambda: [SKF, {"branch": {"by_metadata": "site", "steps": [LOGISTIC]}}, JOIN], options={"site": True, "kind": "text"}),
    "tuned_model_per_site": Shape(lambda: [CV, {"branch": {"by_metadata": "site", "steps": [SCALED_Y, TUNED]}}, JOIN], options={"site": True}),
    "tagged_rows": Shape(
        lambda: [
            CV,
            {"tag": {"high": roles.SpectralQualityFilter(max_value=2.75)}},
            {"branch": {"by_tag": "high", "steps": {False: [StandardScaler()], True: [MinMaxScaler()]}}},
            JOIN,
            NEAR,
        ]
    ),
    "sources_out_of_order": Shape(lambda: [CV, {"branch": {"by_source": True, "steps": {"source_1": [_pca(2)], "source_0": [Normalizer(), _pca(4)]}}}, {"merge": {"sources": "concat"}}, NEAR], options={"sources": True}),
    "mean_of_sources": Shape(lambda: [CV, {"branch": {"by_source": True, "steps": [_pca(), LINEAR]}}, MEAN], options={"sources": True}),
    "multiblock_model": Shape(lambda: [CV, StandardScaler(), {"model": roles.MBPLS(n_components=2, standardize=True)}, NEAR], 2, {"sources": True}),
    "median_of_repetitions": Shape(lambda: [CV, {"_or_": [_pca(1), StandardScaler()]}, NEAR], options={"aggregate": "median"}),
    # training rows that change
    "excluded_then_augmented_rows": Shape(lambda: [CV, {"exclude": roles.YOutlierFilter(method="zscore", threshold=1.5)}, _noise(), NEAR]),
    "two_models_after_an_augmentation": Shape(lambda: [CV, _noise(), FLAT, _pca(), NEAR], 2),
    "augmented_twice": Shape(lambda: [CV, _noise(), _pca(5), _noise(7), NEAR]),
    "augmented_mean": Shape(lambda: [_noise(), CV, {"branch": [[LINEAR], [_pca(), NEAR]]}, MEAN]),
    "augmented_and_scaled_mean": Shape(lambda: [_noise(), StandardScaler(), CV, {"branch": [[LINEAR], [_pca(), NEAR]]}, MEAN]),
    # added and joined features
    "added_features_before_two_models": Shape(lambda: [CV, {"feature_augmentation": [StandardScaler, Normalizer], "action": "extend"}, FLAT, NEAR], 2),
    "joined_transforms_in_a_branch": Shape(lambda: [CV, {"branch": [[{"concat_transform": [_pca(), Normalizer()]}, LINEAR, NEAR], [FLAT]]}, MEAN]),
    # other targets and libraries
    "two_targets": Shape(lambda: [ShuffleSplit(2, test_size=0.25, random_state=42), SCALED_Y, FLAT, _pca(4), LINEAR], 2, {"kind": "two_targets"}),
    "text_classes_in_sequence": Shape(lambda: [SKF, NEAREST, _pca(), LOGISTIC], 2, {"kind": "text"}),
    "stack_of_probabilities": Shape(
        lambda: [
            SKF,
            {"branch": [[LOGISTIC, _pca(), {"model": GaussianNB()}], [NEAREST]]},
            {"merge": {"predictions": [{"branch": 0, "proba": True}, {"branch": 1, "proba": True}]}},
            LOGISTIC,
        ],
        options={"kind": "text"},
    ),
    "methods_choice": Shape(lambda: [CV, {"_or_": [roles.SNV(), roles.MSC(), roles.Detrend()]}, {"model": roles.PLSRegression(n_components=3)}]),
    "torch_in_a_mean": Shape(lambda: [CV, {"branch": [[StandardScaler(), SCALED_Y, _network()], [LINEAR, _pca(), FLAT]]}, MEAN]),
}


# The run gives the classes of a model per site, not their probabilities.
WITHOUT_PROBABILITIES = {"text_classes_per_site"}
# A run with new training rows scores each model and keeps the one with the best validation score.
ONLY_THE_BEST_MODEL = {"two_models_after_an_augmentation"}


def _spectra() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    axis, parts = np.linspace(0, 1, 23), rng.normal(size=(N_ROWS, 5))
    bands = np.array([np.exp(-(((axis - center) / 0.12) ** 2)) for center in (0.1, 0.3, 0.5, 0.7, 0.9)])
    X = 2 + 0.6 * axis + 0.25 * parts @ bands + 0.02 * rng.normal(size=(N_ROWS, 23))
    return X, 10 + 3 * parts[:, 0] - 2 * parts[:, 1] + 2 * parts[:, 2] * parts[:, 3] + parts[:, 4] + 0.2 * rng.normal(size=N_ROWS)


X, Y = _spectra()
SITE = np.array(["C", "A", "B"])[np.random.default_rng(3).permutation(N_ROWS) % 3]
SPECIMEN = np.repeat([f"p{(7 * i) % 24:02d}" for i in range(24)], 3)


def _targets(kind: str) -> np.ndarray:
    if kind == "two_targets":
        return np.column_stack([Y, 100 - 3 * Y + X[:, 5]])
    if kind == "text":
        return np.array(["wheat", "barley", "oat"])[np.digitize(Y, np.quantile(Y, [0.33, 0.66]))]
    return Y


def _cohort(y: np.ndarray, site: bool, sources: bool, aggregate: str | None) -> SpectroDataset:
    data = SpectroDataset("cohort")
    for partition, rows in (("train", slice(0, N_TRAIN)), ("test", slice(N_TRAIN, None))):
        spectra = X[rows]
        data.add_samples([spectra[:, :WIDTH], spectra[:, WIDTH:]] if sources else spectra, {"partition": partition})
        data.add_targets(y[rows])
        if site or aggregate:
            data.add_metadata((SITE if site else SPECIMEN)[rows].reshape(-1, 1).astype(object), headers=["site" if site else "specimen"])
    if aggregate:
        data.set_repetition("specimen")
        data.set_aggregate("specimen")
        data.set_aggregate_method(aggregate)
    return data


def _score(row: dict[str, Any]) -> float:
    truth, predicted = np.asarray(row["y_true"]), np.asarray(row["y_pred"])
    if row["metric"] == "balanced_accuracy":
        return balanced_accuracy_score(truth.ravel(), predicted.ravel())
    gaps = truth.reshape(len(truth), -1) - predicted.reshape(len(truth), -1)
    return float(np.sqrt(np.mean(gaps**2, axis=0)).mean())


@pytest.mark.parametrize("name", SHAPES)
def test_exported_and_stored_models_give_the_predictions_of_the_run(name: str, tmp_path: Path) -> None:
    shape = SHAPES[name]
    kind, site, sources, aggregate = (shape.options.get(key, default) for key, default in (("kind", "one"), ("site", False), ("sources", False), ("aggregate", None)))
    y = _targets(kind)
    truth, names = y[N_TRAIN:], np.unique(y)
    new_rows: Any = X[N_TRAIN:]
    if sources:
        new_rows = {"X": [new_rows[:, :WIDTH], new_rows[:, WIDTH:]]}
    elif site or aggregate:
        new_rows = {"X": new_rows, "metadata": {"site": SITE[N_TRAIN:].tolist()} if site else {"specimen": SPECIMEN[N_TRAIN:].tolist()}}

    def check(row: dict[str, Any], predicted: Any) -> np.ndarray:
        """Compare a stored row with new predictions, and return the predictions in the order of the new rows."""
        order = np.argsort(row["sample_indices"])
        stored = np.asarray(row["y_pred"]).reshape(len(order), -1)[order]
        given = np.asarray(predicted.y_pred).reshape(len(truth), -1)
        if kind == "text":
            stored = names[stored.astype(int)]
            np.testing.assert_array_equal(given, stored)
            if name in WITHOUT_PROBABILITIES:
                assert predicted.y_proba is None and len(row["y_proba"]) == 0
            else:
                np.testing.assert_allclose(predicted.y_proba, np.asarray(row["y_proba"])[order], atol=1e-5)
        else:
            assert np.all(np.abs(given - stored) <= 1e-5 * np.std(truth, axis=0))
        return stored

    result = nirs4all.run(shape.steps(), _cohort(y, site, sources, aggregate), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0, random_state=0)
    best, best_score = result.best, result.best_score
    finals = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    assert len(finals) == shape.models
    assert best["fold_id"] == "final"
    for row in result.predictions.filter_predictions(load_arrays=True):
        assert row[f"{row['partition']}_score"] == pytest.approx(_score(row), rel=1e-4, abs=1e-4), (row["model_name"], row["partition"], row["fold_id"])

    stored = check(best, nirs4all.predict(result.export(tmp_path / "best.n4a"), new_rows, verbose=0))
    if shape.models > 1:
        for number, row in enumerate(finals):
            if name in ONLY_THE_BEST_MODEL and row["chain_id"] != best["chain_id"]:
                with pytest.raises(ValueError, match="no retained Python host REFIT"):
                    result.export(tmp_path / f"{number}.n4a", chain_id=row["chain_id"])
                continue
            check(row, nirs4all.predict(result.export(tmp_path / f"{number}.n4a", chain_id=row["chain_id"]), new_rows, verbose=0))
    result.close()
    check(best, nirs4all.predict(chain_id=best["chain_id"], data=new_rows, workspace_path=tmp_path / "workspace", trust_host_state=True, verbose=0))

    if kind == "text":
        assert best_score == pytest.approx(balanced_accuracy_score(truth, stored.ravel()))
    else:
        errors = np.sqrt(np.mean((truth.reshape(stored.shape) - stored) ** 2, axis=0))
        assert best_score == pytest.approx(errors.mean(), rel=1e-5)
