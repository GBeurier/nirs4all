"""A MultimodalDataset with one source gives what the same data give in another form."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from n4m import roles
from nirs4all_io import MultimodalDataset, RaggedSeriesSource, TensorSource
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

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
# The sklearn host fits in double precision even for a float32 source.
REFERENCE_SPECTRA = SPECTRA.astype(np.float64)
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
    predicted = np.ravel(nirs4all.predict(result, dataset).predicted)
    replayed = np.ravel(nirs4all.predict(result.export(tmp_path / "model.n4a"), dataset).predicted)
    np.testing.assert_array_equal(replayed, predicted)
    return result.best.score(), predicted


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
    if kind in {"tabular_numeric", "signal_1d"}:
        values = values.astype(np.float64)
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


def test_uneven_series_beside_spectra(tmp_path: Path) -> None:
    lengths = RNG.integers(2, 9, N)
    offsets = np.r_[0, lengths.cumsum()]
    series = RaggedSeriesSource(RNG.normal(size=(offsets[-1], 1)) + np.repeat(Y, lengths)[:, None], offsets, IDS, channel_names=["co2"])
    dataset = MultimodalDataset({"growth": series, "spectra": TensorSource(SPECTRA, IDS, representation_id="signal_1d")}, sample_ids=IDS, y=Y)
    encoder = RaggedSeriesEncoder(roles.RaggedSummary(include_duration=False, include_presence=False))
    lanes = {"branch": {"by_source": True, "steps": {"growth": [encoder, StandardScaler()], "spectra": [StandardScaler()]}}}
    score, predicted = _run([KFold(3), lanes, CONCAT, {"model": Ridge()}], dataset, tmp_path)
    # The summary of a series reads no other series, so it can be a table here.
    table = np.hstack([encoder.fit_transform(series.values), SPECTRA.astype(float)])
    model = make_pipeline(StandardScaler(), Ridge())
    np.testing.assert_allclose(score, _rmse(cross_val_predict(model, table, Y, cv=KFold(3))), rtol=1e-9)
    np.testing.assert_allclose(predicted, model.fit(table, Y).predict(table), rtol=1e-9)
    # Another session has not loaded Methods yet when it reads the series of the new rows.
    (tmp_path / "rows").write_bytes(pickle.dumps(dataset))
    code = "import pickle, sys, numpy, nirs4all; numpy.save(sys.argv[3], nirs4all.predict(sys.argv[1], pickle.load(open(sys.argv[2], 'rb'))).predicted)"
    files = [str(tmp_path / name) for name in ("model.n4a", "rows", "answer.npy")]
    shown = subprocess.run([sys.executable, "-c", code, *files], capture_output=True, text=True, check=False)
    assert shown.returncode == 0, shown.stderr
    np.testing.assert_array_equal(np.ravel(np.load(files[-1])), predicted)
    with pytest.raises(ValueError, match="`n4m:utilities.ragged_summary` reads them first: .* the first step reads the other sources too"):
        nirs4all.run([KFold(3), {"model": MultimodalRegressor({"growth": StandardScaler(), "spectra": PCA(3)}, Ridge())}], dataset, verbose=0, workspace_path=tmp_path)


@pytest.mark.parametrize("steps", [
    [KFold(3), "n4m.roles.SNV", {"model": Ridge()}],
    [KFold(3), "n4m.roles.SNV", CONCAT, {"model": roles.PLSRegression(n_components=2)}],
    [roles.KennardStone(), StandardScaler(), {"model": Ridge()}],
    [KFold(3), {"branch": [["n4m.roles.SNV"], [StandardScaler()]]}, {"merge": "features"}, {"model": Ridge()}],
    [KFold(3), roles.Resampler(target_wavelengths=np.linspace(1010.0, 1300.0, 7)), {"model": Ridge()}],
], ids=["methods-step", "methods-model", "distance-split", "branches", "wavelengths"])
def test_a_spectral_source_gives_what_its_arrays_give(steps: list[Any], tmp_path: Path) -> None:
    arrays = SpectroDataset("arrays")
    arrays.add_samples(SPECTRA, {"partition": "train"}, wavelengths=[str(value) for value in WAVELENGTHS], unit="nm")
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
    np.testing.assert_allclose(result.best.score(), _rmse(cross_val_predict(model, REFERENCE_SPECTRA, Y, groups=GROUPS, cv=GroupKFold(3))), rtol=1e-6)
    order = RNG.permutation(N)
    predicted = nirs4all.predict(result, dataset.take([IDS[index] for index in order])).predicted
    np.testing.assert_allclose(np.ravel(predicted), model.fit(REFERENCE_SPECTRA, Y).predict(REFERENCE_SPECTRA)[order], rtol=1e-6)


def _units() -> tuple[np.ndarray, np.ndarray, MultimodalDataset]:
    """Plants of one to seven scans, and their dataset."""
    sizes = np.array([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 5])
    unit = np.repeat(np.arange(len(sizes)), sizes)
    names = [f"plant {index:02d}" for index in unit]
    dataset = _spectra(y=Y[: len(sizes)][unit], groups=names, task_type="regression", independent_unit_ids=names, repetition_ids=[str(index) for index in range(N)])
    return unit, Y[: len(sizes)][unit], dataset


def _once(rows: np.ndarray, unit: np.ndarray) -> np.ndarray:
    return 1 / np.bincount(unit[rows])[unit[rows]]


def _scaled_ridge(rows: np.ndarray, unit: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> Any:
    weights = _once(rows, unit)
    return make_pipeline(StandardScaler(), Ridge(alpha)).fit(SPECTRA[rows], y[rows], standardscaler__sample_weight=weights, ridge__sample_weight=weights).predict


def _unit_rmse(predicted: np.ndarray, y: np.ndarray, unit: np.ndarray) -> float:
    return _rmse(np.bincount(unit, predicted) / np.bincount(unit), y[np.unique(unit, return_index=True)[1]])


def test_repeated_scans_count_each_unit_once(tmp_path: Path) -> None:
    unit, y, dataset = _units()
    score, _ = _run([GroupKFold(3), StandardScaler(), {"model": Ridge()}], dataset, tmp_path)
    expected = np.empty(N)
    for train, held_out in GroupKFold(3).split(SPECTRA, y, unit):
        expected[held_out] = _scaled_ridge(train, unit, y)(SPECTRA[held_out])
    np.testing.assert_allclose(score, _unit_rmse(expected, y, unit), rtol=1e-6)


def test_the_scale_of_the_target_counts_each_unit_once(tmp_path: Path) -> None:
    unit, y, dataset = _units()
    score, _ = _run([GroupKFold(3), StandardScaler(), {"y_processing": StandardScaler()}, {"model": SVR(tol=1e-9)}], dataset, tmp_path)
    expected = np.empty(N)
    for train, held_out in GroupKFold(3).split(SPECTRA, y, unit):
        weights = _once(train, unit)
        scale = StandardScaler().fit(y[train, None], sample_weight=weights)
        model = make_pipeline(StandardScaler(), SVR(tol=1e-9))
        model.fit(SPECTRA[train], scale.transform(y[train, None]).ravel(), standardscaler__sample_weight=weights, svr__sample_weight=weights)
        expected[held_out] = scale.inverse_transform(model.predict(SPECTRA[held_out])[:, None]).ravel()
    np.testing.assert_allclose(score, _unit_rmse(expected, y, unit), rtol=1e-6)


def _two_folds(rows: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Return the inner fold of each row: the largest unit goes first, to the fold with fewer rows."""
    size, fold = np.bincount(unit[rows]), {}
    loads = [0, 0]
    for name in sorted(set(unit[rows]), key=lambda name: (-size[name], name)):
        fold[name] = int(loads[1] < loads[0])
        loads[fold[name]] += size[name]
    return np.array([fold[name] for name in unit[rows]])


def test_a_stack_counts_each_unit_once(tmp_path: Path) -> None:
    unit, y, dataset = _units()
    lanes = [[StandardScaler(), {"model": Ridge(alpha)}] for alpha in (0.1, 50.0)]
    score, _ = _run([GroupKFold(3), {"branch": lanes}, {"merge": "predictions"}, {"model": Ridge(0.5)}], dataset, tmp_path)
    expected = np.empty(N)
    for train, held_out in GroupKFold(3).split(SPECTRA, y, unit):
        inner, outer = np.empty((N, 2)), []
        for column, alpha in enumerate((0.1, 50.0)):
            fold = _two_folds(train, unit)
            for fit, rest in ((train[fold == 1], train[fold == 0]), (train[fold == 0], train[fold == 1])):
                inner[rest, column] = _scaled_ridge(fit, unit, y, alpha)(SPECTRA[rest])
            outer.append(_scaled_ridge(train, unit, y, alpha)(SPECTRA[held_out]))
        meta = Ridge(0.5).fit(inner[train], y[train], sample_weight=_once(train, unit))
        expected[held_out] = meta.predict(np.column_stack(outer))
    np.testing.assert_allclose(score, _unit_rmse(expected, y, unit), rtol=1e-6)


def test_the_search_of_each_fold_counts_each_unit_once(tmp_path: Path) -> None:
    unit, y, dataset = _units()
    tuned = {"model": Ridge(), "finetune_params": {"n_trials": 1, "sampler": "grid", "model_params": {"alpha": [2.0]}}}
    score, _ = _run([GroupKFold(3), StandardScaler(), tuned], dataset, tmp_path)
    expected = np.empty(N)
    for train, held_out in GroupKFold(3).split(SPECTRA, y, unit):
        expected[held_out] = _scaled_ridge(train, unit, y, 2.0)(SPECTRA[held_out])
    np.testing.assert_allclose(score, _unit_rmse(expected, y, unit), rtol=1e-6)


def test_a_file_can_be_trained_again(tmp_path: Path) -> None:
    result = nirs4all.run([KFold(3), StandardScaler(), CONCAT, {"model": Ridge()}], _spectra(), verbose=0, workspace_path=tmp_path)
    again = nirs4all.retrain(result.export(tmp_path / "model.n4a"), _spectra(y=2 * Y), mode="full", verbose=0)
    expected = make_pipeline(StandardScaler(), Ridge()).fit(REFERENCE_SPECTRA, 2 * Y).predict(REFERENCE_SPECTRA)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(again, _spectra()).predicted), expected, rtol=1e-6)


@pytest.mark.parametrize("end", [[], [CONCAT], [{"merge": "mean"}]], ids=["alone", "concat", "mean"])
def test_a_lane_with_its_model_is_the_model(end: list[Any], tmp_path: Path) -> None:
    score, _ = _run([KFold(3), _lane(StandardScaler(), {"model": Ridge()}), *end], _spectra(), tmp_path)
    np.testing.assert_allclose(score, _rmse(cross_val_predict(make_pipeline(StandardScaler(), Ridge()), SPECTRA, Y, cv=KFold(3))), rtol=1e-6)


def _absent() -> MultimodalDataset:
    return _cohort("signal_1d", source={"presence_mask": [index != 4 for index in range(N)]})


@pytest.mark.parametrize(("dataset", "steps", "message"), [
    (_words, [], "'breed'"),
    (_words, [StandardScaler()], "'breed'"),
    (_words, ["n4m.roles.SNV"], "the source `only` has a table with words"),
    (_words, [{"branch": {"by_source": True, "steps": {"other": [_encoder()]}}}, CONCAT], "the names of the branch must be the sources of the dataset"),
    (_absent, [], '"only" has no row for 1 sample'),
    (_absent, [_lane(StandardScaler()), CONCAT], '"only" has no row for 1 sample'),
    (lambda: _cohort("signal_1d"), [roles.Resampler(target_wavelengths=[1010.0, 1200.0])], "needs the wavelengths of the spectra with their unit"),
])
def test_what_has_no_right_score_is_refused(dataset: Any, steps: list[Any], message: str, tmp_path: Path) -> None:
    with pytest.raises(Exception, match=message):
        nirs4all.run([KFold(3), *steps, {"model": Ridge()}], dataset(), verbose=0, workspace_path=tmp_path)


def test_a_model_refuses_other_wavelengths(tmp_path: Path) -> None:
    result = nirs4all.run([KFold(3), {"model": Ridge()}], _spectra(), verbose=0, workspace_path=tmp_path)
    with pytest.raises(ValueError, match=r"the source `only` lacks 20 band\(s\) of the training data"):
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


def test_a_table_names_the_columns_of_a_column_transformer(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(rng.normal(size=(24, 3)), columns=["a", "b", "c"])
    target = rows["a"] - rows["c"]
    for columns in (["a", "b", "c"], ["1000", "1000.5", "1002"]):
        table = rows.set_axis(columns, axis=1)
        scores = []
        for index, chosen in enumerate(([2, 0], [columns[2], columns[0]])):
            step = ColumnTransformer([("chosen", StandardScaler(), chosen)])
            scores.append(nirs4all.run([KFold(3), step, Ridge()], (table, target), verbose=0, workspace_path=tmp_path / str(index)).best.score())
        assert scores[0] == scores[1]
    late = ColumnTransformer([("chosen", StandardScaler(), ["a"])])
    with pytest.raises(ValueError, match="Only a first step can name its columns"):
        nirs4all.run([KFold(3), StandardScaler(), late, Ridge()], (rows, target), verbose=0, workspace_path=tmp_path)


@pytest.mark.parametrize("lane", [False, True])
def test_named_columns_in_an_editor_recipe(tmp_path: Path, lane: bool) -> None:
    """JSON selectors and the corresponding sklearn object use the same source columns."""
    encoder = {"class": "sklearn.compose.ColumnTransformer", "params": {"transformers": [
        ["dose", {"class": "sklearn.preprocessing.StandardScaler"}, ["dose"]],
        ["breed", {"class": "sklearn.preprocessing.OneHotEncoder", "params": {"handle_unknown": "ignore"}}, ["breed"]],
    ]}}
    split = {"split": {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 3}}}
    recipe = [split, *([_lane(encoder), CONCAT] if lane else [encoder]), {"model": {"class": "sklearn.linear_model.Ridge"}}]
    original = json.dumps(recipe)
    expected = _run([KFold(3), _encoder(), Ridge()], _words(), tmp_path / "positions")
    score, predicted = _run(recipe, _words(), tmp_path / "names")
    assert json.dumps(recipe) == original
    assert score == expected[0]
    np.testing.assert_array_equal(predicted, expected[1])


def test_a_methods_step_reads_the_numbers_beside_encoded_words(tmp_path: Path) -> None:
    """The columns that pass through the encoder keep the type of the table, which holds words."""
    encoder = ColumnTransformer([("breed", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [1])], remainder="passthrough")
    x = np.column_stack([WORDS[:, 1] == "black", WORDS[:, 1] == "red", WORDS[:, 0]]).astype(float)
    expected = cross_val_predict(make_pipeline(StandardScaler(), Ridge()), x, Y, cv=KFold(3))
    score, _ = _run([KFold(3), encoder, roles.StandardScale(), Ridge()], _words(), tmp_path)
    assert score == pytest.approx(_rmse(expected), abs=1e-6)


@pytest.mark.parametrize(("kind", "values", "encoder"), [("tabular_mixed", WORDS, _encoder), ("rgb_image", IMAGES, lambda: TensorPCA(3))])
@pytest.mark.parametrize("step", [
    {"exclude": roles.XOutlierFilter()}, {"exclude": [roles.XOutlierFilter(), roles.XOutlierFilter()]}, {"tag": roles.XOutlierFilter()},
], ids=["exclude", "exclude-list", "tag"])
def test_a_methods_filter_names_the_table_that_it_needs(tmp_path: Path, kind: str, values: Any, encoder: Any, step: dict[str, Any]) -> None:
    with pytest.raises(Exception, match="the source `only` has .* for each sample, and `(filter|tag):compat.0` is of Methods, which reads rows of numbers"):
        nirs4all.run([KFold(3), step, encoder(), Ridge()], _cohort(kind, values), verbose=0, workspace_path=tmp_path)
