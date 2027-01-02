"""One model on spectra, images, series and words: folds, model file, new samples and what is refused."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from nirs4all_io import MultimodalDataset, RaggedSeriesSource, TensorSource
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor, TensorPCA
from nirs4all.operators.transforms import RaggedSeriesEncoder
from tests._core_reads import numbers

TRAIN = 12
QUIET: dict[str, Any] = {"random_state": 19, "save_charts": False, "verbose": 0}


def _cohort(*, new: bool = False, **options: Any) -> MultimodalDataset:
    """Sixteen samples of eight plants, or five new ones. The first value of each image is the number of its row."""
    rows = 5 if new else TRAIN + 4
    rng = np.random.default_rng(181 if new else 79)
    ids = [f"{'new' if new else 'train'}-{row:02d}" for row in range(rows)]
    latent = rng.normal(size=rows)
    image = latent[:, None, None, None] + rng.normal(scale=0.1, size=(rows, 2, 2, 3))
    image[:, 0, 0, 0] = np.arange(rows)
    words = np.array([[row / rows, "b" if row % 2 else "a"] for row in range(rows)], dtype=object)
    order = rng.permutation(rows)
    sources = {
        "nir": TensorSource(latent[:, None] + rng.normal(scale=0.2, size=(rows, 6)), ids, representation_id="signal_1d", axis_units={"wavelength": "nm"}, axis_coordinates={"wavelength": np.linspace(900, 1700, 6)}),
        "image": TensorSource(image[order], [ids[row] for row in order], representation_id="rgb_image"),
        "series": TensorSource(latent[:, None, None] + rng.normal(scale=0.15, size=(rows, 5, 2)), ids, representation_id="series_mv", axis_units={"time": "s"}, axis_coordinates={"time": np.arange(5)}),
        "field": TensorSource(words, ids, representation_id="tabular_mixed", feature_names=["age", "batch"]),
    }
    if new:
        return MultimodalDataset(options.pop("sources", sources), sample_ids=ids, partitions=["predict"] * rows, **options)
    return MultimodalDataset(
        options.pop("sources", sources), sample_ids=ids, y=options.pop("y", 2.1 * latent + np.arange(rows) * 0.03),
        groups=[f"plant-{row // 2}" for row in range(rows)], partitions=["train"] * TRAIN + ["test"] * 4, **options,
    )


def _with(cohort: MultimodalDataset, **sources: Any) -> MultimodalDataset:
    """The same samples with other sources."""
    return MultimodalDataset({**cohort.sources, **sources}, sample_ids=cohort.sample_ids, y=cohort.y, groups=cohort.groups, partitions=cohort.partitions)


def _transforms(**others: Any) -> dict[str, Any]:
    words = ColumnTransformer([("age", StandardScaler(), [0]), ("batch", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [1])])
    return {"nir": StandardScaler(), "image": TensorPCA(2, random_state=19), "series": TensorPCA(2, random_state=19), "field": words, **others}


def _run(cohort: MultimodalDataset, folder: Path, model: Any = None, **options: Any) -> Any:
    return nirs4all.run([GroupKFold(3), {"model": model or MultimodalRegressor(_transforms(), Ridge(0.2))}], cohort, workspace_path=folder, **QUIET, **options)


def test_every_encoder_learns_from_the_training_rows_of_its_fold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cohort, fits = _cohort(), []
    fit = TensorPCA.fit

    def observe(self: TensorPCA, X: Any, y: Any = None) -> TensorPCA:
        if np.ndim(X) == 4:
            fits.append(sorted(np.asarray(X)[:, 0, 0, 0].astype(int).tolist()))
        return fit(self, X, y)

    monkeypatch.setattr(TensorPCA, "fit", observe)
    result = _run(cohort, tmp_path)
    folds = [sorted(train.tolist()) for train, _ in GroupKFold(3).split(np.zeros((TRAIN, 1)), groups=np.asarray(cohort.groups)[:TRAIN])]
    assert sorted(fits) == sorted([*folds, list(range(TRAIN))])
    assert np.isfinite(result.best.score()) and np.isfinite(result.best.score(partition="test"))


def test_another_process_predicts_new_samples_whatever_the_order_of_their_sources(tmp_path: Path) -> None:
    file = _run(_cohort(), tmp_path / "workspace").export(tmp_path / "model.n4a")
    new = _cohort(new=True)
    expected = numbers(nirs4all.predict(file, new).predicted)
    reordered = MultimodalDataset(dict(reversed(new.sources.items())), sample_ids=new.sample_ids[::-1], partitions=new.partitions)
    np.testing.assert_allclose(numbers(nirs4all.predict(file, reordered).predicted), expected[::-1], rtol=1e-12)

    script = "import sys, numpy, nirs4all\nfrom tests.integration.api.test_multimodal_sources import _cohort\nnumpy.save(sys.argv[2], nirs4all.predict(sys.argv[1], _cohort(new=True)).predicted)"
    subprocess.run([sys.executable, "-c", script, str(file), str(tmp_path / "values.npy")], check=True, timeout=90)
    np.testing.assert_allclose(np.load(tmp_path / "values.npy"), expected, rtol=1e-12)


@pytest.mark.parametrize("change", ["no image", "smaller image", "other unit", "other wavelengths", "other column names"])
def test_new_samples_with_other_sources_are_refused(change: str, tmp_path: Path) -> None:
    file = _run(_cohort(), tmp_path / "workspace").export(tmp_path / "model.n4a")
    new = _cohort(new=True)
    nir, image, field = (new.sources[name] for name in ("nir", "image", "field"))
    if change == "no image":
        sources = {name: source for name, source in new.sources.items() if name != "image"}
        new = MultimodalDataset(sources, sample_ids=new.sample_ids, partitions=new.partitions)
    elif change == "smaller image":
        new = _with(new, image=replace(image, values=image.values[:, :1]))
    elif change == "other unit":
        new = _with(new, nir=replace(nir, axis_units={"wavelength": "um"}))
    elif change == "other wavelengths":
        new = _with(new, nir=replace(nir, axis_coordinates={"wavelength": np.linspace(1000, 1700, 6)}))
    else:
        new = _with(new, field=replace(field, feature_names=["height", "batch"]))
    with pytest.raises(ValueError, match="(?i)source|shape|unit|wavelength|column"):
        nirs4all.predict(file, new)


@pytest.mark.parametrize("classes", [["healthy", "mild", "severe"], [2, 7, 42]], ids=["words", "numbers"])
def test_a_classifier_answers_with_the_classes_of_the_user(classes: list[Any], tmp_path: Path) -> None:
    cohort = _cohort(y=np.array(classes)[np.arange(TRAIN + 4) % 3], task_type="classification")
    model = MultimodalClassifier(_transforms(), LogisticRegression(C=0.3, max_iter=300))
    predicted = nirs4all.predict(_run(cohort, tmp_path / "workspace", model).export(tmp_path / "model.n4a"), _cohort(new=True))
    assert set(numbers(predicted.predicted)) <= set(classes)


def test_values_hidden_behind_an_absent_source_change_nothing(tmp_path: Path) -> None:
    """Some samples have no image: what the array holds at their rows is never read."""
    scores = []
    for hidden in (0.0, 1e6):
        cohort = _cohort()
        image = cohort.sources["image"]
        present = np.arange(len(cohort)) % 4 != 1
        values = np.array(image.values, copy=True)
        values[~present] = hidden
        model = MultimodalRegressor(_transforms(), Ridge(0.2), missing_source_policy="zero_with_indicator")
        result = _run(_with(cohort, image=replace(image, values=values, presence_mask=present)), tmp_path / str(hidden), model)
        scores.append((result.best.score(), result.best.score(partition="test")))
    assert scores[0] == scores[1]


def test_series_of_other_lengths_are_learned_and_predicted(tmp_path: Path) -> None:
    def ragged(cohort: MultimodalDataset, shortest: int) -> MultimodalDataset:
        lengths = np.arange(len(cohort)) % 5 + shortest
        level = np.repeat(np.asarray(cohort.sources["series"].values)[:, 1], lengths, axis=0)
        times = np.concatenate([np.arange(length) / 4 for length in lengths])
        return _with(cohort, series=RaggedSeriesSource(level, np.r_[0, lengths.cumsum()], cohort.sample_ids, time_coordinates=times, channel_names=["a", "b"], time_unit="s"))

    def summarized(cohort: MultimodalDataset) -> MultimodalDataset:
        series = cohort.sources["series"]
        table = RaggedSeriesEncoder(roles.RaggedSummary(include_duration=False, include_presence=False)).fit_transform(series.values)
        return _with(cohort, series=TensorSource(table, series.sample_ids, representation_id="tabular_numeric"))

    model = MultimodalRegressor(_transforms(series=StandardScaler()), Ridge(0.2))
    summary = RaggedSeriesEncoder(roles.RaggedSummary(include_duration=False, include_presence=False))
    lane = {"branch": {"by_source": True, "steps": {"series": [summary]}}}
    answers = []
    for name, steps, form in (("series", [lane], lambda cohort: cohort), ("table", [], summarized)):
        result = nirs4all.run([GroupKFold(3), *steps, {"model": model}], form(ragged(_cohort(), 2)), workspace_path=tmp_path / name, **QUIET)
        file = result.export(tmp_path / f"{name}.n4a")
        answers.append((result.best.score(), np.ravel(nirs4all.predict(file, form(ragged(_cohort(new=True), 9))).predicted)))
    assert answers[0][0] == pytest.approx(answers[1][0], rel=1e-9)
    np.testing.assert_allclose(answers[0][1], answers[1][1], rtol=1e-9)
    assert len(answers[0][1]) == 5


@pytest.mark.parametrize("steps", [[MultimodalRegressor({"z": None}, Ridge())], [{"merge": {"sources": ["z"]}}, Ridge()]], ids=["model", "merge"])
def test_a_source_that_nothing_reads_can_be_absent(steps: list[Any], tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    spectra, target, ids = rng.normal(size=(30, 5)), rng.normal(size=30), [f"n{row}" for row in range(30)]
    present = np.arange(30) % 3 != 0

    def source(rows: slice, columns: slice, mask: Any = None) -> TensorSource:
        return TensorSource(spectra[rows, columns], ids[rows], representation_id="tabular_numeric", presence_mask=mask)

    every = slice(None)
    data = MultimodalDataset({"z": source(every, slice(2)), "a": source(every, slice(2, 5), present)}, sample_ids=ids, y=target, task_type="regression")
    expected = Ridge().fit(spectra[:, :2], target).predict(spectra[:3, :2])
    with nirs4all.run([KFold(3), *steps], data, workspace_path=tmp_path, **QUIET) as result:
        alone = MultimodalDataset({"z": source(slice(3), slice(2))}, sample_ids=ids[:3], partitions=["predict"] * 3)
        for model in (result, result.export(tmp_path / "z.n4a")):
            np.testing.assert_allclose(numbers(nirs4all.predict(model, alone).predicted), expected)
    with pytest.raises(ValueError, match='"a" has no row for 10 sample'):
        nirs4all.run([KFold(3), MultimodalRegressor({"z": None, "a": None}, Ridge())], data, workspace_path=tmp_path, **QUIET)
