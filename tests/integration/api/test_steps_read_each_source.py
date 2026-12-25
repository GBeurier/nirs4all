"""With several sources, a step reads each source alone until a merge or the model joins them.

Every expected value comes from NumPy and scikit-learn only, or from a dataset prepared with them.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, Normalizer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.filters import SampleFilter
from nirs4all.operators.models import ResidualModel

RNG = np.random.default_rng(11)
N, TEST = 36, 9
A = RNG.normal(size=(N + TEST, 6)) + np.linspace(1, 3, 6)
B = 50 + 9 * RNG.normal(size=(N + TEST, 4)) * np.arange(1, 5)
Y = A @ np.arange(6.0) + 0.1 * B @ np.array([1.0, -1.0, 2.0, 0.0]) + 0.05 * RNG.normal(size=N + TEST)
TRAIN, HELD = np.arange(N), np.arange(N, N + TEST)
FEATURES, JOIN = {"merge": "features"}, {"merge_sources": "concat"}


def _snv(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


class _BrightRow(SampleFilter):
    """Keep the rows whose mean over all columns is above the training mean."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> _BrightRow:
        self.cutoff_ = X.mean()
        return self

    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return np.asarray(X.mean(axis=1) > self.cutoff_)


def _pca(size: int = 2) -> PCA:
    return PCA(size, random_state=0)


def _dataset(blocks: list[np.ndarray], y: np.ndarray = Y) -> SpectroDataset:
    dataset = SpectroDataset("sources")
    dataset.add_samples([block[TRAIN] for block in blocks], {"partition": "train"})
    dataset.add_targets(y[TRAIN])
    dataset.add_samples([block[HELD] for block in blocks], {"partition": "test"})
    dataset.add_targets(y[HELD])
    return dataset


def _run(steps: list[Any], blocks: list[np.ndarray], path: Path, **options: Any) -> Any:
    return nirs4all.run(copy.deepcopy([KFold(4), *steps]), _dataset(blocks), verbose=0, save_charts=False, workspace_path=path, random_state=0, **options)


def _validation(result: Any) -> np.ndarray:
    """The validation prediction of each training row."""
    rows = np.full(N, np.nan)
    for entry in result.predictions.filter_predictions(partition="val", load_arrays=True):
        if str(entry["fold_id"]).removeprefix("fold").isdigit():
            rows[np.asarray(entry["sample_indices"], int)] = np.ravel(entry["y_pred"])
    return rows


def _final(result: Any) -> np.ndarray:
    """The predictions of the final model for the test rows."""
    (entry,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    return np.ravel(entry["y_pred"])


def _join(chains: list[list[Any]], blocks: list[np.ndarray], train: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Branch by branch, and inside a branch source by source, each chain fitted on the training rows."""
    return np.hstack([
        make_pipeline(*map(clone, chain)).fit(block[train], Y[train]).transform(block[rows]) for chain in chains for block in blocks
    ])


def _by_hand(chains: list[list[Any]], after: list[Any], blocks: list[np.ndarray], train: np.ndarray, rows: np.ndarray, model: Any = None) -> tuple[np.ndarray, Any]:
    fitted = make_pipeline(*map(clone, after), clone(model or Ridge())).fit(_join(chains, blocks, train, train), Y[train])
    return fitted.predict(_join(chains, blocks, train, rows)), fitted[-1]


SNV = FunctionTransformer(_snv)
BRANCH = {"branch": [[Normalizer()], [_pca()]]}
SHAPES: dict[str, tuple[list[Any], list[list[Any]], list[Any]]] = {
    "row step": ([Normalizer()], [[Normalizer()]], []),
    "learned step": ([_pca()], [[_pca()]], []),
    "step that reads y": ([SelectKBest(f_regression, k=2)], [[SelectKBest(f_regression, k=2)]], []),
    "n4m step": ([roles.SNV()], [[SNV]], []),
    "n4m step, learned step": ([roles.SNV(), _pca()], [[SNV, _pca()]], []),
    "sklearn step, n4m step": ([Normalizer(), roles.SNV()], [[Normalizer(), SNV]], []),
    "concat_transform": ([{"concat_transform": [MinMaxScaler(), _pca()]}, Normalizer()], [[make_union(MinMaxScaler(), _pca()), Normalizer()]], []),
    "concat_transform with n4m": ([{"concat_transform": [roles.SNV(), _pca()]}, Normalizer()], [[make_union(SNV, _pca()), Normalizer()]], []),
    "feature_augmentation": (
        [Normalizer(), {"feature_augmentation": [MinMaxScaler(), _pca()], "action": "extend"}],
        [[Normalizer(), make_union("passthrough", MinMaxScaler(), _pca())]], [],
    ),
    "merge of features": ([BRANCH, FEATURES], [[Normalizer()], [_pca()]], []),
    "merge of features with n4m": ([{"branch": [[roles.SNV()], [_pca()]]}, FEATURES], [[SNV], [_pca()]], []),
    "step, merge of features, step": ([MinMaxScaler(), BRANCH, FEATURES, _pca(3)], [[MinMaxScaler(), Normalizer()], [MinMaxScaler(), _pca()]], [_pca(3)]),
    "a table of one column": ([Normalizer(), MinMaxScaler()], [[Normalizer(), MinMaxScaler()]], []),
    "a table of one column, merge of features": ([{"branch": [[Normalizer()], [MinMaxScaler()]]}, FEATURES], [[Normalizer()], [MinMaxScaler()]], []),
    "step, merge of sources, step": ([Normalizer(), JOIN, _pca(3)], [[Normalizer()]], [_pca(3)]),
}


@pytest.mark.parametrize("shape", SHAPES)
def test_a_step_reads_each_source_alone(shape: str, tmp_path: Path) -> None:
    """In each fold, in the final model, in its archive, and in the order of the columns."""
    steps, chains, after = SHAPES[shape]
    blocks = [A, B[:, :1] if "one column" in shape else B]
    with _run([*steps, Ridge()], blocks, tmp_path / "workspace") as result:
        expected = np.empty(N)
        for train, rows in KFold(4).split(TRAIN):
            expected[rows], _ = _by_hand(chains, after, blocks, train, rows)
        np.testing.assert_allclose(_validation(result), expected, rtol=1e-7)
        final, model = _by_hand(chains, after, blocks, TRAIN, HELD)
        np.testing.assert_allclose(_final(result), final, rtol=1e-7)
        estimator = result._dagml_refit_artifacts[0]["estimator"]
        fitted = getattr(estimator, "_model", estimator)
        np.testing.assert_allclose(np.ravel(getattr(fitted, "steps", [(None, fitted)])[-1][1].coef_), model.coef_, rtol=1e-5, atol=1e-8)
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, np.hstack(blocks)[HELD], verbose=0).y_pred), final, rtol=1e-5)
    held = SpectroDataset("new")
    held.add_samples([block[HELD] for block in blocks], {"partition": "test"})
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, held, verbose=0).y_pred), final, rtol=1e-5)


def test_models_in_branches_read_their_own_steps_of_each_source(tmp_path: Path) -> None:
    expected = np.empty(N)
    for train, rows in KFold(4).split(TRAIN):
        expected[rows] = np.mean([_by_hand([chain], [], [A, B], train, rows)[0] for chain in ([Normalizer()], [_pca()])], axis=0)
    steps = [{"branch": [[Normalizer(), Ridge()], [_pca(), Ridge()]]}, {"merge": "mean"}]
    with _run(steps, [A, B], tmp_path) as result:
        fused = _validation(result)
    np.testing.assert_allclose(fused, expected, rtol=1e-7)


SEARCH = {"n_trials": 3, "sampler": "grid", "model_params": {"alpha": [0.01, 1.0, 10.0]}}
RECIPES: dict[str, list[Any]] = {
    "stack": [{"branch": [[Ridge()], [_pca(), Ridge()]]}, {"merge": "predictions"}, Ridge()],
    "mixed merge": [{"branch": [[Ridge()], [_pca()]]}, {"merge": {"predictions": [0], "features": [1]}}, Ridge()],
    "search": [{"model": Ridge(), "finetune_params": SEARCH}],
    "search after a merge of features": [{"branch": [[MinMaxScaler()], [_pca()]]}, FEATURES, {"model": Ridge(), "finetune_params": SEARCH}],
    "grid": [{"model": Ridge(), "_grid_": {"alpha": [0.01, 10.0]}}],
    "choice of steps": [{"_or_": [MinMaxScaler(), _pca()]}, Ridge()],
    "product of steps": [{"_cartesian_": [{"_or_": [MinMaxScaler(), StandardScaler()]}, {"_or_": [_pca(), _pca(3)]}]}, Ridge()],
    "augmentation": [{"sample_augmentation": {"transformers": [Normalizer("max")], "count": 1}}, MinMaxScaler(), Ridge()],
    "augmentation, merge of features": [{"sample_augmentation": {"transformers": [Normalizer("max")], "count": 1}}, {"branch": [[MinMaxScaler()], [_pca()]]}, FEATURES, Ridge()],
    "residual model": [ResidualModel(base=Ridge(), learner=Ridge(3.0), gate=1.0)],
    "two models": [Ridge(), {"model": Ridge(5.0), "name": "second"}],
}


@pytest.mark.parametrize("recipe", RECIPES)
def test_a_first_step_equals_a_dataset_prepared_source_by_source(recipe: str, tmp_path: Path) -> None:
    steps = RECIPES[recipe]
    prepared = [Normalizer().transform(A), Normalizer().transform(B)]
    with _run([Normalizer(), *steps], [A, B], tmp_path / "raw") as raw, _run(steps, prepared, tmp_path / "prepared") as reference:
        np.testing.assert_allclose(_validation(raw), _validation(reference), rtol=1e-6)
        assert raw.best_rmse == pytest.approx(reference.best_rmse, rel=1e-6)
        assert raw.best["model_name"] == reference.best["model_name"]


def test_the_features_of_branches_with_models_read_each_source(tmp_path: Path) -> None:
    prepared = [Normalizer().transform(A), Normalizer().transform(B)]

    def recipe(*first: Any) -> list[Any]:
        return [{"branch": [[*first, Ridge()], [*first, _pca(), Ridge()]]}, {"merge": "all"}, Ridge()]

    with _run(recipe(Normalizer()), [A, B], tmp_path / "raw") as raw, _run(recipe(), prepared, tmp_path / "prepared") as reference:
        np.testing.assert_allclose(_validation(raw), _validation(reference), rtol=1e-6)


@pytest.mark.parametrize("fused", [False, True], ids=["merge of features", "mean of models"])
def test_augmented_rows_teach_the_steps_of_each_source(fused: bool, tmp_path: Path) -> None:
    """An augmenter changes each source alone, and the steps after it learn from the rows of the fold with their children."""
    maximum = Normalizer("max")
    blocks = [np.vstack([block[TRAIN], maximum.transform(block[TRAIN])]) for block in (A, B)]
    y = np.tile(Y[TRAIN], 2)
    chains = [[MinMaxScaler()], [_pca()]]
    expected = np.empty(N)
    for train, rows in KFold(4).split(TRAIN):
        fit = np.concatenate([train, train + N])

        def part(chain: list[Any], fit: np.ndarray = fit) -> np.ndarray:
            return np.hstack([make_pipeline(*map(clone, chain)).fit(block[fit]).transform(block) for block in blocks])

        joined = [part(chain) for chain in chains] if fused else [np.hstack([part(chain) for chain in chains])]
        expected[rows] = np.mean([Ridge().fit(values[fit], y[fit]).predict(values[rows]) for values in joined], axis=0)
    augmentation = {"sample_augmentation": {"transformers": [maximum], "count": 1}}
    end = [{"branch": [[*chain, Ridge()] for chain in chains]}, {"merge": "mean"}] if fused else [{"branch": chains}, FEATURES, Ridge()]
    with _run([augmentation, *end], [A, B], tmp_path, refit=False) as result:
        np.testing.assert_allclose(_validation(result), expected, rtol=1e-6)


@pytest.mark.parametrize("recipe", [
    [Normalizer(), Ridge()],
    [roles.SNV(), Ridge()],
    [Normalizer(), BRANCH, FEATURES, _pca(3), Ridge()],
    [{"branch": [[Normalizer(), Ridge()], [_pca(), Ridge()]]}, {"merge": "mean"}],
    [{"branch": [[Normalizer(), Ridge()], [_pca(), Ridge()]]}, {"merge": "predictions"}, Ridge()],
    [{"_or_": [Normalizer(), _pca()]}, Ridge()],
    [{"feature_augmentation": [Normalizer(), _pca()], "action": "extend"}, Ridge()],
    [Normalizer(), {"model": Ridge(), "finetune_params": SEARCH}],
    [Normalizer(), {"y_processing": MinMaxScaler()}, Ridge()],
], ids=["row step", "n4m", "features", "mean", "stack", "choice", "feature_augmentation", "search", "y_processing"])
def test_a_merge_of_sources_first_gives_the_joined_row(recipe: list[Any], tmp_path: Path) -> None:
    with _run([JOIN, *recipe], [A, B], tmp_path / "two") as two, _run(recipe, [np.hstack([A, B])], tmp_path / "one") as one:
        np.testing.assert_allclose(_validation(two), _validation(one), rtol=1e-6)
        assert two.best_rmse == pytest.approx(one.best_rmse, rel=1e-6)


def test_a_merge_of_sources_before_an_augmentation_is_refused(tmp_path: Path) -> None:
    """The augmentation makes new rows of each source: the merge would be lost."""
    with pytest.raises(Exception, match="after sample_augmentation"):
        _run([JOIN, {"sample_augmentation": {"transformers": [Normalizer("max")], "count": 1}}, Normalizer(), Ridge()], [A, B], tmp_path)


def test_a_filter_reads_the_joined_row_and_its_steps_each_source(tmp_path: Path) -> None:
    predicate = _BrightRow()
    joined = np.hstack([A, B])
    expected = np.empty(N)
    for train, rows in KFold(4).split(TRAIN):
        keep = clone(predicate).fit(joined[train]).get_mask(joined)
        values = np.empty_like(joined)
        for chain, mask in ((Normalizer(), keep), (MinMaxScaler(), ~keep)):
            fit = train[mask[train]]
            values[mask] = np.hstack([clone(chain).fit(block[fit]).transform(block[mask]) for block in (A, B)])
        expected[rows] = Ridge().fit(values[train], Y[train]).predict(values[rows])
    branch = {"branch": {"by_filter": predicate, "steps": {"passing": [Normalizer()], "failing": [MinMaxScaler()]}}}
    with _run([branch, {"merge": "concat"}, Ridge()], [A, B], tmp_path, refit=False) as result:
        np.testing.assert_allclose(_validation(result), expected, rtol=1e-6)


def test_an_archive_is_retrained_and_explained_source_by_source(tmp_path: Path) -> None:
    blocks, more = [A, B], [A[:20] * 1.5 + 1, B[:20] - 7]
    with _run([MinMaxScaler(), _pca(), Ridge()], blocks, tmp_path / "workspace") as result:
        archive = result.export(tmp_path / "model.n4a")
    probe = np.hstack(blocks)[HELD]
    fresh = SpectroDataset("fresh")
    fresh.add_samples(more, {"partition": "train"})
    fresh.add_targets(Y[:20])

    def predicted(mode: str) -> np.ndarray:
        with nirs4all.retrain(archive, fresh, mode=mode, verbose=0, save_charts=False) as again:
            path = again.export(tmp_path / f"{mode}.n4a")
        return np.ravel(nirs4all.predict(path, probe, verbose=0).y_pred)

    chain = [MinMaxScaler(), _pca()]
    learned = [make_pipeline(*map(clone, chain)).fit(block) for block in more]
    full = Ridge().fit(np.hstack([step.transform(block) for step, block in zip(learned, more, strict=True)]), Y[:20])
    np.testing.assert_allclose(predicted("full"), full.predict(np.hstack([step.transform(block[HELD]) for step, block in zip(learned, blocks, strict=True)])), rtol=1e-5)
    frozen = [make_pipeline(*map(clone, chain)).fit(block[TRAIN]) for block in blocks]
    transfer = Ridge().fit(np.hstack([step.transform(block) for step, block in zip(frozen, more, strict=True)]), Y[:20])
    np.testing.assert_allclose(predicted("transfer"), transfer.predict(np.hstack([step.transform(block[HELD]) for step, block in zip(frozen, blocks, strict=True)])), rtol=1e-5)

    explained = nirs4all.explain(archive, probe, verbose=0, plots_visible=False, explainer_type="linear")
    values = np.asarray(explained.shap_values).reshape(TEST, 10)
    slope = np.concatenate([
        coefficients @ step[1].components_ * step[0].scale_
        for coefficients, step in zip(np.split(_by_hand([chain], [], blocks, TRAIN, HELD)[1].coef_, 2), frozen, strict=True)
    ])
    np.testing.assert_allclose(values, (probe - probe.mean(axis=0)) * slope, rtol=1e-5, atol=1e-7)


def test_a_step_after_rep_to_sources_reads_each_scan(tmp_path: Path) -> None:
    scans = [RNG.normal(size=(20, 5)) + k * np.arange(5.0) for k in (1, 2, 3)]
    y = scans[0] @ np.arange(5.0) + scans[2][:, 1]
    dataset = SpectroDataset("scans")
    dataset.add_samples(np.stack(scans, axis=1).reshape(60, 5), {"partition": "train"})
    dataset.add_targets(np.repeat(y, 3))
    dataset.add_metadata(np.repeat([f"m{index:02d}" for index in range(20)], 3).reshape(-1, 1), headers=["Sample_ID"])
    features, expected = np.hstack([_snv(scan) for scan in scans]), np.empty(20)
    for train, rows in KFold(4).split(features):
        expected[rows] = Ridge().fit(features[train], y[train]).predict(features[rows])
    steps = [{"rep_to_sources": {"column": "Sample_ID", "expected_reps": 3}}, KFold(4), roles.SNV(), Ridge()]
    with nirs4all.run(steps, dataset, verbose=0, save_charts=False, workspace_path=tmp_path) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((expected - y) ** 2)), rel=1e-6)


def test_the_workspace_and_the_diagram_show_the_steps_of_the_recipe(tmp_path: Path) -> None:
    from nirs4all.pipeline.dagml.diagram_trace import capture_dag_trace

    branch = {"branch": [[MinMaxScaler(), _pca(), Ridge()], [Ridge()]]}
    with capture_dag_trace() as trace, _run([branch, {"merge": "predictions"}, Ridge()], [A, B], tmp_path / "stack"):
        assert trace.shapes["branch:0.node:0", "fit"] == ((N, 10), (N, 10))
        assert trace.shapes["branch:0.node:1", "fit"] == ((N, 10), (N, 4))
    with _run([MinMaxScaler(), _pca(), Ridge()], [A, B], tmp_path / "plain") as result:
        assert "SourceSteps" not in str(result.best["preprocessings"])
