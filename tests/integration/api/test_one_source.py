"""A MultimodalDataset with one source gives what the same data give in another form."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from nirs4all_io import MultimodalDataset, RaggedSeriesSource, TensorSource
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models.multimodal import MultimodalRegressor, TensorPCA
from nirs4all.operators.transforms import RaggedSeriesEncoder

N = 48
IDS = [f"plot {index:02d}/a" for index in range(N)]
RNG = np.random.default_rng(0)
SPECTRA = (np.cumsum(RNG.normal(size=(N, 20)), axis=1) * np.linspace(0.5, 2, 20) + 5).astype("float32")
WAVELENGTHS = np.linspace(1000, 1380, 20)
WORDS = np.empty((N, 2), dtype=object)
WORDS[:, 0], WORDS[:, 1] = RNG.normal(size=N), np.where(RNG.random(N) > 0.5, "red", "black")
IMAGES = (RNG.random((N, 5, 4, 3)) * 255).astype("uint8")
Y = SPECTRA[:, 3] + WORDS[:, 0].astype(float) + (WORDS[:, 1] == "red") + RNG.normal(size=N) * 0.1
GROUPS = np.repeat([f"field {index:02d}" for index in range(12)], 4)
CONCAT = {"merge": {"sources": "concat"}}


def _cohort(kind: str, values: Any = SPECTRA, y: Any = Y, *, source: dict[str, Any] | None = None, **options: Any) -> MultimodalDataset:
    return MultimodalDataset({"only": TensorSource(values, IDS, representation_id=kind, **(source or {}))}, sample_ids=IDS, y=y, **options)


def _words() -> MultimodalDataset:
    return _cohort("tabular_mixed", WORDS, source={"feature_names": ["dose", "breed"]})


def _spectra(shift: float = 0, **options: Any) -> MultimodalDataset:
    return _cohort("signal_1d", source={"axis_units": {"wavelength": "nm"}, "axis_coordinates": {"wavelength": WAVELENGTHS + shift}}, **options)


def _encoder() -> ColumnTransformer:
    return ColumnTransformer([("dose", StandardScaler(), [0]), ("breed", OneHotEncoder(handle_unknown="ignore"), [1])])


def _lane(*steps: Any) -> dict[str, Any]:
    return {"branch": {"by_source": True, "steps": {"only": list(steps)}}}


def _rmse(predicted: Any, y: Any = Y) -> float:
    return float(np.sqrt(np.mean((np.ravel(predicted) - y) ** 2)))


def _run(steps: list[Any], dataset: Any, tmp_path: Path) -> tuple[float, np.ndarray]:
    """Return the score and the predictions, which the exported file must repeat."""
    result = nirs4all.run(steps, dataset, verbose=0, workspace_path=tmp_path, random_state=0)
    predicted = np.ravel(nirs4all.predict(result, dataset).y_pred)
    replayed = np.ravel(nirs4all.predict(result.export(tmp_path / "model.n4a"), dataset).y_pred)
    np.testing.assert_array_equal(replayed, predicted)
    return result.cv_best_score, predicted


@pytest.mark.parametrize("form", ["steps", "merge", "lane"])
@pytest.mark.parametrize(("kind", "values", "encoder"), [
    ("tabular_numeric", SPECTRA, StandardScaler),
    ("signal_1d", SPECTRA, StandardScaler),
    ("tabular_mixed", WORDS, _encoder),
    ("rgb_image", IMAGES, lambda: TensorPCA(3)),
])
def test_scores_and_predictions_are_those_of_scikit_learn(kind: str, values: Any, encoder: Any, form: str, tmp_path: Path) -> None:
    steps = {"steps": [encoder()], "merge": [encoder(), CONCAT], "lane": [_lane(encoder()), CONCAT]}[form]
    score, predicted = _run([KFold(3), *steps, {"model": Ridge()}], _cohort(kind, values), tmp_path)
    model = make_pipeline(encoder(), Ridge())
    expected = _rmse(cross_val_predict(model, values, Y, cv=KFold(3)))
    np.testing.assert_allclose(score, expected, rtol=1e-6)
    np.testing.assert_allclose(predicted, model.fit(values, Y).predict(values), rtol=1e-6)
    # An encoder fitted on all rows gives another score.
    encoded = encoder().fit_transform(values)
    assert abs(expected - _rmse(cross_val_predict(Ridge(), encoded, Y, cv=KFold(3)))) > 1e-4


@pytest.mark.parametrize("form", ["steps", "lane"])
def test_uneven_series_follow_the_same_rule(form: str, tmp_path: Path) -> None:
    lengths = RNG.integers(3, 8, N)
    offsets = np.r_[0, lengths.cumsum()]
    series = RaggedSeriesSource(RNG.normal(size=(offsets[-1], 2)) + np.repeat(Y, lengths)[:, None], offsets, IDS, channel_names=["a", "b"])
    summary = RaggedSeriesEncoder(roles.RaggedSummary(include_duration=False, include_presence=False))
    chain = [summary, StandardScaler()]
    steps = chain if form == "steps" else [_lane(*chain), CONCAT]
    score, _ = _run([KFold(3), *steps, {"model": Ridge()}], MultimodalDataset({"only": series}, sample_ids=IDS, y=Y), tmp_path)
    expected = np.empty(N)
    for train, held_out in KFold(3).split(Y):
        model = make_pipeline(*chain, Ridge()).fit(series.values.take_rows(train), Y[train])
        expected[held_out] = model.predict(series.values.take_rows(held_out))
    np.testing.assert_allclose(score, _rmse(expected), rtol=1e-9)


@pytest.mark.parametrize("steps", [
    [KFold(3), "n4m.roles.SNV", {"model": Ridge()}],
    [KFold(3), "n4m.roles.SNV", CONCAT, {"model": roles.PLSRegression(n_components=2)}],
    [roles.KennardStone(), StandardScaler(), {"model": Ridge()}],
    [KFold(3), {"branch": [["n4m.roles.SNV"], [StandardScaler()]]}, {"merge": "features"}, {"model": Ridge()}],
    [KFold(3), roles.Resampler(target_wavelengths=np.linspace(1010.0, 1300.0, 7)), {"model": Ridge()}],
], ids=["methods-step", "methods-model", "distance-split", "branches", "wavelengths"])
def test_a_spectral_source_gives_what_its_arrays_give(steps: list[Any], tmp_path: Path) -> None:
    arrays = SpectroDataset("arrays")
    arrays.add_samples(SPECTRA, {"partition": "train"}, headers=[str(value) for value in WAVELENGTHS], header_unit="nm")
    arrays.add_targets(Y)
    expected, reference = _run(steps, arrays, tmp_path)
    score, predicted = _run(steps, _spectra(), tmp_path)
    assert score == expected
    np.testing.assert_array_equal(predicted, reference)


def test_an_encoded_image_can_go_through_a_methods_step(tmp_path: Path) -> None:
    score, _ = _run([KFold(3), TensorPCA(3), "n4m.roles.SNV", {"model": Ridge()}], _cohort("rgb_image", IMAGES), tmp_path)
    model = make_pipeline(TensorPCA(3), roles.SNV(), Ridge())
    np.testing.assert_allclose(score, _rmse(cross_val_predict(model, IMAGES, Y, cv=KFold(3))), rtol=1e-9)


@pytest.mark.parametrize("form", ["cohort", "arrays"])
def test_a_multimodal_model_reads_the_values_after_a_methods_step(form: str, tmp_path: Path) -> None:
    name, dataset = ("only", _spectra()) if form == "cohort" else ("source_0", (SPECTRA, Y))
    score, predicted = _run([KFold(3), "n4m.roles.SNV", {"model": MultimodalRegressor({name: PCA(3)}, Ridge())}], dataset, tmp_path)
    model = make_pipeline(roles.SNV(), PCA(3), Ridge())
    np.testing.assert_allclose(score, _rmse(cross_val_predict(model, SPECTRA, Y, cv=KFold(3))), rtol=1e-6)
    np.testing.assert_allclose(predicted, model.fit(SPECTRA, Y).predict(SPECTRA), rtol=1e-6)


def test_groups_stay_whole_and_samples_keep_their_rows(tmp_path: Path) -> None:
    dataset = _spectra(groups=GROUPS)
    result = nirs4all.run([GroupKFold(3), StandardScaler(), {"model": Ridge()}], dataset, verbose=0, workspace_path=tmp_path)
    model = make_pipeline(StandardScaler(), Ridge())
    np.testing.assert_allclose(result.cv_best_score, _rmse(cross_val_predict(model, SPECTRA, Y, groups=GROUPS, cv=GroupKFold(3))), rtol=1e-6)
    order = RNG.permutation(N)
    predicted = nirs4all.predict(result, dataset.take([IDS[index] for index in order])).y_pred
    np.testing.assert_allclose(np.ravel(predicted), model.fit(SPECTRA, Y).predict(SPECTRA)[order], rtol=1e-6)


def test_repeated_scans_count_each_unit_once(tmp_path: Path) -> None:
    sizes = np.array([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 5])
    unit = np.repeat(np.arange(len(sizes)), sizes)
    y = Y[: len(sizes)][unit]
    names = [f"plant {index:02d}" for index in unit]
    dataset = _spectra(y=y, groups=names, task_type="regression", independent_unit_ids=names, repetition_ids=[str(index) for index in range(N)])
    score, _ = _run([GroupKFold(3), StandardScaler(), {"model": Ridge()}], dataset, tmp_path)
    expected, weights = np.empty(N), 1 / sizes[unit]
    for train, held_out in GroupKFold(3).split(SPECTRA, y, names):
        model = make_pipeline(StandardScaler(), Ridge())
        model.fit(SPECTRA[train], y[train], standardscaler__sample_weight=weights[train], ridge__sample_weight=weights[train])
        expected[held_out] = model.predict(SPECTRA[held_out])
    np.testing.assert_allclose(score, _rmse(np.bincount(unit, expected) / sizes, Y[: len(sizes)]), rtol=1e-6)


def test_a_file_can_be_trained_again(tmp_path: Path) -> None:
    result = nirs4all.run([KFold(3), StandardScaler(), CONCAT, {"model": Ridge()}], _spectra(), verbose=0, workspace_path=tmp_path)
    again = nirs4all.retrain(result.export(tmp_path / "model.n4a"), _spectra(y=2 * Y), mode="full", verbose=0)
    expected = make_pipeline(StandardScaler(), Ridge()).fit(SPECTRA, 2 * Y).predict(SPECTRA)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(again, _spectra()).y_pred), expected, rtol=1e-6)


@pytest.mark.parametrize("end", [[], [CONCAT], [{"merge": "mean"}]], ids=["alone", "concat", "mean"])
def test_a_lane_with_its_model_is_the_model(end: list[Any], tmp_path: Path) -> None:
    score, _ = _run([KFold(3), _lane(StandardScaler(), {"model": Ridge()}), *end], _spectra(), tmp_path)
    np.testing.assert_allclose(score, _rmse(cross_val_predict(make_pipeline(StandardScaler(), Ridge()), SPECTRA, Y, cv=KFold(3))), rtol=1e-6)


def _absent() -> MultimodalDataset:
    return _cohort("signal_1d", source={"presence_mask": [index != 4 for index in range(N)]})


def _two_sources() -> MultimodalDataset:
    return MultimodalDataset({name: TensorSource(SPECTRA, IDS, representation_id="signal_1d") for name in ("one", "two")}, sample_ids=IDS, y=Y)


@pytest.mark.parametrize(("dataset", "steps", "message"), [
    (_words, [], "'breed'"),
    (_words, [StandardScaler()], "'breed'"),
    (_words, ["n4m.roles.SNV"], "'breed'"),
    (_words, [{"branch": {"by_source": True, "steps": {"other": [_encoder()]}}}, CONCAT], "source names must exactly match"),
    (_absent, [], "no values for 1 samples, for example 'plot 04/a'"),
    (_absent, [_lane(StandardScaler()), CONCAT], "no values for 1 samples, for example 'plot 04/a'"),
    (lambda: _cohort("signal_1d"), [roles.Resampler(target_wavelengths=[1010.0, 1200.0])], "needs the wavelengths of the spectra"),
    (_two_sources, [], "raw multimodal sources require a source-aware model"),
    (_two_sources, [StandardScaler()], "raw multimodal sources require a source-aware model"),
])
def test_what_has_no_right_score_is_refused(dataset: Any, steps: list[Any], message: str, tmp_path: Path) -> None:
    with pytest.raises(Exception, match=message):
        nirs4all.run([KFold(3), *steps, {"model": Ridge()}], dataset(), verbose=0, workspace_path=tmp_path)


def test_a_model_refuses_other_wavelengths(tmp_path: Path) -> None:
    result = nirs4all.run([KFold(3), {"model": Ridge()}], _spectra(), verbose=0, workspace_path=tmp_path)
    with pytest.raises(ValueError, match="the coordinates of the source `only` differ"):
        nirs4all.predict(result, _spectra(shift=400))


def test_a_column_transformer_names_its_columns(tmp_path: Path) -> None:
    def named(dose: Any, breed: Any) -> ColumnTransformer:
        return ColumnTransformer([("dose", StandardScaler(), dose), ("breed", OneHotEncoder(handle_unknown="ignore"), breed)])

    expected = _run([KFold(3), _encoder(), Ridge()], _words(), tmp_path / "positions")
    for index, steps in enumerate([[named(["dose"], ["breed"])], [_lane(named(["dose"], ["breed"]))]]):
        score, predicted = _run([KFold(3), *steps, Ridge()], _words(), tmp_path / str(index))
        assert score == expected[0]
        np.testing.assert_array_equal(predicted, expected[1])
    with pytest.raises(ValueError, match=r"names the columns \['colour'\].*Its columns are: dose, breed"):
        nirs4all.run([KFold(3), named(["dose"], ["colour"]), Ridge()], _words(), verbose=0, workspace_path=tmp_path)


def test_a_methods_step_reads_the_numbers_beside_encoded_words(tmp_path: Path) -> None:
    """The columns that pass through the encoder keep the type of the table, which holds words."""
    encoder = ColumnTransformer([("breed", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [1])], remainder="passthrough")
    x = np.column_stack([WORDS[:, 1] == "black", WORDS[:, 1] == "red", WORDS[:, 0]]).astype(float)
    expected = cross_val_predict(make_pipeline(StandardScaler(), Ridge()), x, Y, cv=KFold(3))
    score, _ = _run([KFold(3), encoder, roles.StandardScale(), Ridge()], _words(), tmp_path)
    assert score == pytest.approx(_rmse(expected), abs=1e-6)


@pytest.mark.parametrize(("kind", "values", "encoder"), [("tabular_mixed", WORDS, _encoder), ("rgb_image", IMAGES, lambda: TensorPCA(3))])
@pytest.mark.parametrize("step", [
    {"exclude": roles.XOutlierFilter()}, {"exclude": [roles.XOutlierFilter(), roles.XOutlierFilter()]}, {"tag": {"far": roles.XOutlierFilter()}},
], ids=["exclude", "exclude-list", "tag"])
def test_a_methods_filter_names_the_table_that_it_needs(tmp_path: Path, kind: str, values: Any, encoder: Any, step: dict[str, Any]) -> None:
    with pytest.raises(Exception, match="n4m filter.*reads a table of numbers, and this source has images, series or words"):
        nirs4all.run([KFold(3), step, encoder(), Ridge()], _cohort(kind, values), verbose=0, workspace_path=tmp_path)
