"""A search that chooses the sources and their order. The expected values come from scikit-learn on the matrices joined by hand."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from n4m import roles
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.models.multimodal import MultimodalRegressor, TensorPCA
from tests._core_reads import lines, searches

RNG = np.random.default_rng(17)
GROUPS = np.repeat(np.arange(12), 4)
LATENT = RNG.normal(size=(48, 3)) + GROUPS[:, None] * [0.12, -0.04, 0.07]
FIRST = (LATENT @ RNG.normal(size=(3, 6)) + RNG.normal(scale=0.04, size=(48, 6))) * [0.2, 1, 3, 15, 0.7, 8]
UNUSED = RNG.normal(loc=25, scale=7, size=(48, 3))
THIRD = (LATENT @ RNG.normal(size=(3, 6)) + RNG.normal(scale=0.03, size=(48, 6))) * [7, 0.5, 2, 12, 1, 3]
Y = LATENT @ [2.0, -1.5, 0.7] + RNG.normal(scale=0.06, size=48)
TRAIN, TEST = np.arange(36), np.arange(36, 48)
FOLDS = list(GroupKFold(3).split(TRAIN, groups=GROUPS[TRAIN]))
QUIET: dict[str, Any] = {"verbose": 0, "save_charts": False, "random_state": 17}
SMOOTH = roles.SavitzkyGolay(window_length=5, polyorder=2, mode="interp")


class NamedSources(SpectroDataset):
    """A dataset that names its sources with the function that 1.10 asked for."""

    names = ("nir", "auxiliary", "reference")

    def source_name(self, index: int) -> str:
        return self.names[index]


def _dataset(blocks: list[np.ndarray], y: np.ndarray | None = Y, kind: type[SpectroDataset] = SpectroDataset) -> SpectroDataset:
    """The training and the test rows, or test rows alone when they have no targets."""
    data = kind("sources")
    for partition, rows in (("train", TRAIN), ("test", TEST)) if y is not None else (("test", slice(None)),):
        data.add_samples([block[rows] for block in blocks], {"partition": partition})
    if y is not None:
        data.add_targets(y)
        data.add_metadata(GROUPS.astype(str)[:, None], headers=["batch"])
    return data


def _join(*sources: int) -> dict[str, Any]:
    return {"merge": {"sources": {"strategy": "concat", "sources": list(sources)}}}


def _search(blocks: list[np.ndarray], y: np.ndarray, folder: Path) -> Any:
    steps = [{"_or_": [_join(0), _join(0, 2), _join(2, 0)]}, SMOOTH, {"split": GroupKFold(3), "group_by": "batch"}, {"model": Ridge()}]
    tuning = {"metric": "rmse", "sampler": "grid", "space": {"model.alpha": [0.01, 10.0]}}
    return nirs4all.run(steps, _dataset(blocks, y), tuning=tuning, workspace_path=folder, **QUIET)


def _by_hand(order: tuple[int, ...], alpha: float) -> tuple[list[float], np.ndarray]:
    """The error of each fold and the test predictions of the model of all training rows, for the sources in this order."""
    x = np.hstack([[FIRST, UNUSED, THIRD][source] for source in order])
    model = make_pipeline(SMOOTH, Ridge(alpha))
    errors = [model.fit(x[fit], Y[fit]).predict(x[held]) - Y[held] for fit, held in FOLDS]
    return [float(np.sqrt(np.mean(error**2))) for error in errors], model.fit(x[TRAIN], Y[TRAIN]).predict(x[TEST])


def test_the_order_of_the_sources_comes_before_the_first_transform(tmp_path: Path) -> None:
    blocks = [FIRST, UNUSED, THIRD]
    result = _search(blocks, Y, tmp_path / "ws")
    expected = {(order, alpha): _by_hand(order, alpha) for order in ((0,), (0, 2), (2, 0)) for alpha in (0.01, 10.0)}
    assert abs(expected[(0, 2), 0.01][0][0] - expected[(2, 0), 0.01][0][0]) > 1e-4  # The smoothing crosses the border of the sources.
    trials = searches(result)[0]["trials"]
    scores = sorted(float(np.mean(errors)) for errors, _ in expected.values())
    assert sorted(trial["score"] for trial in trials) == pytest.approx(scores, rel=1e-9)
    best = min(expected.values(), key=lambda one: np.mean(one[0]))
    file = result.export(tmp_path / "winner.n4a")
    new = [block[TEST] for block in blocks]
    for rows in (_dataset(new, None), np.hstack(new)):  # Each source, or the columns side by side as in the training.
        np.testing.assert_allclose(np.ravel(nirs4all.predict(file, rows).predicted), best[1], rtol=1e-9)
    with pytest.raises(ValueError, match=r"14 columns where the sources of the training have 6 \+ 3 \+ 6"):
        nirs4all.predict(file, np.hstack(new)[:, 1:])


def test_a_source_that_no_choice_reads_and_the_test_targets_change_nothing(tmp_path: Path) -> None:
    truth = np.r_[Y[TRAIN], Y[TEST] + 1000]
    searched = [_search([FIRST, UNUSED, THIRD], Y, tmp_path / "a"), _search([FIRST, UNUSED * -12 + 300, THIRD], truth, tmp_path / "b")]
    first, second = ([(trial["params"], trial["score"]) for trial in searches(one)[0]["trials"]] for one in searched)
    assert first == second
    rows = [lines(one, partition="test", fold="refit")[0] for one in searched]
    np.testing.assert_array_equal(rows[0]["predicted"], rows[1]["predicted"])
    assert rows[0]["score"] < 1 < rows[1]["score"]


@pytest.mark.parametrize("kind", ["source_name", "source_ids"])
def test_the_names_of_the_sources_protect_against_an_exchange(tmp_path: Path, kind: str) -> None:
    """The first and the last source have as many columns, so only their names tell them apart."""
    blocks = [FIRST, UNUSED, THIRD]

    def dataset(blocks: list[np.ndarray], names: tuple[str, ...], y: np.ndarray | None) -> SpectroDataset:
        data = _dataset(blocks, y, NamedSources if kind == "source_name" else SpectroDataset)
        if kind == "source_name":
            data.names = names  # type: ignore[attr-defined]
        else:
            data.source_ids = list(names)
        return data

    names = NamedSources.names
    result = nirs4all.run([KFold(3), StandardScaler(), Ridge()], dataset(blocks, names, Y), workspace_path=tmp_path / "ws", **QUIET)
    file = result.export(tmp_path / "model.n4a")
    new = [block[TEST] for block in blocks]
    x = np.hstack(blocks)
    expected = make_pipeline(StandardScaler(), Ridge()).fit(x[TRAIN], Y[TRAIN]).predict(x[TEST])
    for order in ([0, 1, 2], [2, 1, 0]):
        given = dataset([new[source] for source in order], tuple(names[source] for source in order), None)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(file, given).predicted), expected, rtol=1e-9)
    with pytest.raises(ValueError, match='the source "nir"'):
        nirs4all.predict(file, dataset(new, ("mir", "auxiliary", "reference"), None))


class FirstBlock(RegressorMixin, BaseEstimator):
    """A model that reads its blocks by their place, with their dimensions."""

    def fit(self, X: list[np.ndarray], y: np.ndarray) -> "FirstBlock":
        self.shapes_ = [block.shape[1:] for block in X]
        self.model_ = Ridge().fit(X[0], y)
        return self

    def predict(self, X: list[np.ndarray]) -> np.ndarray:
        return self.model_.predict(X[0])


def test_a_model_of_blocks_gets_them_in_the_order_of_its_transforms(tmp_path: Path) -> None:
    ids = [f"s{row}" for row in range(48)]
    kinds = {"image": "series_mv", "aux": "tabular_numeric", "nir": "tabular_numeric"}
    values = {"image": IMAGE, "aux": UNUSED, "nir": FIRST}
    cohort = MultimodalDataset({name: TensorSource(values[name], ids, representation_id=kind) for name, kind in kinds.items()}, sample_ids=ids, y=Y)
    model = MultimodalRegressor({"nir": "passthrough", "image": "passthrough", "aux": "passthrough"}, FirstBlock(), fusion="intermediate")
    result = nirs4all.run([KFold(3), model], cohort, workspace_path=tmp_path / "ws", **QUIET)
    fitted = joblib.load(result.export_model(tmp_path / "model.joblib"))
    assert fitted.model_.shapes_ == [(6,), (4, 3), (3,)]
    errors = [Ridge().fit(FIRST[fit], Y[fit]).predict(FIRST[held]) - Y[held] for fit, held in KFold(3).split(FIRST)]
    assert result.best.score() == pytest.approx(np.sqrt(np.mean(np.concatenate(errors) ** 2)), rel=1e-9)


IMAGE = LATENT[:, None, :] * RNG.normal(size=(1, 4, 3)) + RNG.normal(scale=0.1, size=(48, 4, 3))


def _fusion(*names: str, **options: Any) -> MultimodalRegressor:
    return MultimodalRegressor({name: TensorPCA(2, random_state=0) if name == "image" else StandardScaler() for name in names}, Ridge(), **options)


@pytest.mark.parametrize("place", ["in the model", "around the step"])
def test_a_search_compares_fusions_of_other_sources(tmp_path: Path, place: str) -> None:
    """`model__alpha` is the penalty of the ridge inside each choice, and each choice learns from its own sources only."""
    ids = [f"s{row}" for row in range(48)]
    sources = {name: TensorSource(values, ids, representation_id="series_mv" if values.ndim == 3 else "tabular_numeric") for name, values in (("nir", FIRST), ("aux", UNUSED), ("image", IMAGE))}
    cohort = MultimodalDataset(sources, sample_ids=ids, y=Y, groups=GROUPS.astype(str), partitions=["train"] * 36 + ["test"] * 12)
    choices = [_fusion("nir"), _fusion("image", "nir", source_weights={"image": 0.5}), _fusion("aux")]
    model: dict[str, Any] = {"model": {"_or_": choices}} if place == "in the model" else {"_or_": [{"model": one} for one in choices]}
    tuning = {"metric": "rmse", "sampler": "grid", "space": {"model__alpha": [0.1, 50.0]}}
    result = nirs4all.run([GroupKFold(3), model], cohort, tuning=tuning, workspace_path=tmp_path / "ws", **QUIET)

    def by_hand(names: tuple[str, ...], weight: float, alpha: float, fit: np.ndarray, held: np.ndarray) -> np.ndarray:
        parts = []
        for name in names:
            block, step = (IMAGE.reshape(48, -1), PCA(2, random_state=0)) if name == "image" else (FIRST if name == "nir" else UNUSED, StandardScaler())
            parts.append(step.fit(block[fit]).transform(block) * (weight if name == "image" else 1))
        x = np.hstack(parts)
        return Ridge(alpha).fit(x[fit], Y[fit]).predict(x[held])

    scores = {}
    for names in (("nir",), ("image", "nir"), ("aux",)):
        for alpha in (0.1, 50.0):
            errors = [by_hand(names, 0.5, alpha, fit, held) - Y[held] for fit, held in FOLDS]
            scores[names, alpha] = float(np.mean([np.sqrt(np.mean(error**2)) for error in errors]))
    assert sorted(trial["score"] for trial in searches(result)[0]["trials"]) == pytest.approx(sorted(scores.values()), rel=1e-9)
    names, alpha = min(scores, key=scores.__getitem__)
    new = MultimodalDataset({name: TensorSource(source.values[TEST], ids[36:], representation_id=source.representation_id) for name, source in sources.items()}, sample_ids=ids[36:], partitions=["predict"] * 12)
    answer = nirs4all.predict(result.export(tmp_path / "winner.n4a"), new)
    np.testing.assert_allclose(np.ravel(answer.predicted), by_hand(names, 0.5, alpha, TRAIN, TEST), rtol=1e-9)
