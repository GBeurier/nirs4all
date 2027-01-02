"""``nirs4all.explain`` on models with operators of Python.

Core has the tests of the explanation itself. Here: the operators of scikit-learn inside it, the data that Python
gives, and the packages ``shap`` and ``lime`` against n4m on a linear model whose values are known.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from tests._core_reads import lines, numbers

pytestmark = pytest.mark.sklearn

SLOPES = np.array([1.5, -2.0, 0.0, 0.25, 3.0])


def spectra(columns: int = 5, rows: int = 30) -> np.ndarray:
    return np.random.default_rng(3).normal(loc=2, size=(rows, columns))


def fitted(steps: list[Any], x: np.ndarray, y: np.ndarray, folder: Path) -> Any:
    return nirs4all.run([KFold(3), *steps], (x, y), workspace_path=folder, save_charts=False, verbose=0)


def explained(model: Any, data: Any, **options: Any) -> Any:
    return nirs4all.explain(model, data, verbose=0, plots_visible=False, **options)


@pytest.fixture(scope="module")
def line(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, np.ndarray]:
    """A model that predicts ``x @ SLOPES + 7`` exactly."""
    x = spectra()
    return fitted([StandardScaler(), LinearRegression()], x, x @ SLOPES + 7, tmp_path_factory.mktemp("line")), x


@pytest.mark.parametrize("engine, method", [
    ("n4m", "auto"), ("n4m", "linear"), ("n4m", "permutation"), ("n4m", "exact"), ("n4m", "kernel"),
    ("shap", "auto"), ("shap", "kernel"), ("shap", "exact"),
])
def test_each_engine_finds_the_slopes_of_a_line(engine: str, method: str, line: Any) -> None:
    if engine == "shap":
        pytest.importorskip("shap")
    model, x = line
    result = explained(model, x, engine=engine, method=method)
    np.testing.assert_allclose(result.values, SLOPES * (x - x.mean(axis=0)), atol=1e-7)
    np.testing.assert_allclose(result.base_value, x.mean(axis=0) @ SLOPES + 7, atol=1e-7)
    record = result.to_explanation_v1()
    assert record["engine"]["name"] == ("nirs4all-methods" if engine == "n4m" else "python-shap")
    assert record["additivity_max_abs_error"] < 1e-7
    if method == "auto":
        assert record["kind"] == ("linear_shap" if engine == "n4m" else "permutation_shap")


def test_lime_finds_the_slopes_of_a_line(line: Any) -> None:
    """Its ridge pulls each slope a little to zero."""
    pytest.importorskip("lime")
    model, x = line
    result = explained(model, x, engine="lime", sample_indices=[0, 4])
    expected = (SLOPES * (x - x.mean(axis=0)))[[0, 4]]
    np.testing.assert_allclose(result.values, expected, atol=0.02 * np.abs(expected).max())
    assert not result.to_explanation_v1()["additive"]


def test_an_archive_and_a_row_of_the_result_give_the_same_explanation(line: Any, tmp_path: Path) -> None:
    model, x = line
    expected = explained(model, x).to_explanation_v1()
    assert explained(model.best, x).to_explanation_v1() == expected
    assert explained(model.export(tmp_path / "line.n4a"), x).to_explanation_v1() == expected


def test_a_dataset_keeps_its_wavelengths(line: Any, tmp_path: Path) -> None:
    x = spectra(30)
    model = fitted([PLSRegression(3)], x, x[:, 4] - x[:, 20], tmp_path)
    data = SpectroDataset("new")
    data.add_samples(x[:8], {"partition": "test"}, wavelengths=[str(1100 + 2 * column) for column in range(30)], unit="nm")
    result = explained(model, data, group_width=10, output_dir=tmp_path / "out")
    record = result.to_explanation_v1()
    assert (record["axis"]["kind"], record["axis"]["values"][:2]) == ("wavelength", [1100.0, 1102.0])
    assert result.feature_names[0] == "1100–1118" and result.values.shape == (8, 3)
    # A group of a linear explanation is the sum of its columns.
    alone = explained(model, x[:8]).values
    np.testing.assert_allclose(result.values, alone.reshape(8, 3, 10).sum(axis=2), atol=1e-9)
    assert json.loads((tmp_path / "out" / "explanation_v1.json").read_text()) == record
    assert (tmp_path / "out" / "shap_values.csv").is_file()


@pytest.mark.parametrize("names, unit, kind", [("feature_names", {}, "feature_index"), ("wavelengths", {"unit": "cm-1"}, "wavenumber")])
def test_only_a_declared_unit_makes_wavenumbers(names: str, unit: dict[str, str], kind: str, line: Any) -> None:
    model, x = line
    data = SpectroDataset("new")
    data.add_samples(x, {"partition": "test"}, **{names: [str(4000 + 2 * column) for column in range(5)]}, **unit)
    assert explained(model, data).to_explanation_v1()["axis"]["kind"] == kind


def test_an_exponential_target_has_no_linear_explanation(tmp_path: Path) -> None:
    x = spectra()
    model = fitted([{"y_processing": FunctionTransformer(np.log, inverse_func=np.exp)}, LinearRegression()], x, np.exp(x @ SLOPES / 10), tmp_path)
    result = explained(model, x, sample_indices=[2, 9], n_background=20)
    assert result.kind == "permutation_shap"
    np.testing.assert_allclose(result.values.sum(axis=1) + result.base_value, np.exp(x[[2, 9]] @ SLOPES / 10), rtol=1e-9)
    with pytest.raises(ValueError, match="affine"):
        explained(model, x, method="linear")


def test_the_figures_of_the_first_row_start_from_its_own_base(line: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With `interpolate`, each row has its own base value, and the figure must end at the prediction."""
    shap = pytest.importorskip("shap")
    model, x = line
    drawn = []
    import matplotlib.axes

    barh = matplotlib.axes.Axes.barh

    def draw(self, y, width, **options):
        drawn.append(options["left"][-1] + width[-1])
        return barh(self, y, width, **options)

    monkeypatch.setattr(matplotlib.axes.Axes, "barh", draw)
    monkeypatch.setattr(shap, "force_plot", lambda base, values, *data, **options: drawn.append(base + values.sum()))
    monkeypatch.setattr(shap, "save_html", lambda *file: None)
    result = explained(model, x, method="permutation", baseline="interpolate", group_width=1, visualizations=["waterfall", "force"], output_dir=tmp_path)
    assert len(drawn) == 2
    assert np.ptp(result.base_value) > 1
    np.testing.assert_allclose(drawn, x[0] @ SLOPES + 7, atol=1e-7)


def test_a_forest_and_a_nonlinear_step_are_sampled(tmp_path: Path) -> None:
    x = spectra()
    y = np.sin(x[:, 0]) + x[:, 1]
    for name, steps in (("forest", [RandomForestRegressor(20, random_state=0)]), ("log", [FunctionTransformer(np.tanh), KNeighborsRegressor(3)])):
        model = fitted(steps, x, y, tmp_path / name)
        result = explained(model, x, sample_indices=[2, 9], n_background=20)
        assert result.kind == "permutation_shap"
        np.testing.assert_allclose(result.values.sum(axis=1) + result.base_value, numbers(nirs4all.predict(model, x).predicted)[[2, 9]], atol=1e-9)
        np.testing.assert_array_equal(result.values, explained(model, x, sample_indices=[2, 9], n_background=20).values)
        with pytest.raises(ValueError, match="affine"):
            explained(model, x, method="linear")


def test_shap_and_n4m_agree_on_every_combination_of_columns(tmp_path: Path) -> None:
    pytest.importorskip("shap")
    x = spectra()
    model = fitted([RandomForestRegressor(20, random_state=0)], x, np.sin(x[:, 0]) + x[:, 1], tmp_path)
    ours, theirs = (explained(model, x, engine=engine, method="exact", sample_indices=[1, 7]).values for engine in ("n4m", "shap"))
    np.testing.assert_allclose(ours, theirs, atol=1e-9)


@pytest.mark.parametrize("engine", ["n4m", "shap"])
def test_a_classifier_is_explained_by_the_probability_of_a_class(engine: str, tmp_path: Path) -> None:
    if engine == "shap":
        pytest.importorskip("shap")
    x = spectra()
    model = fitted([LinearDiscriminantAnalysis()], x, np.where(x[:, 0] + x[:, 1] > 4, "wheat", "maize"), tmp_path)
    result = explained(model, x, engine=engine, output="wheat")
    record = result.to_explanation_v1()
    assert record["output"] == {"index": 1, "label": "wheat", "space": "class_probability"}
    probabilities = nirs4all.predict(model, x).probabilities[:, 1]
    np.testing.assert_allclose(result.values.sum(axis=1) + result.base_value, probabilities, atol=1e-9)


@pytest.mark.parametrize("options, reason", [
    ({"engine": "captum"}, "n4m"),
    ({"engine": "shap", "method": "tree"}, "permutation"),
    ({"engine": "shap", "group_width": 2}, "group_width"),
    ({"method": "tree"}, "permutation"),
    ({"output": 4}, "output"),
])
def test_a_wrong_option_says_what_there_is(options: dict[str, Any], reason: str, line: Any) -> None:
    if options.get("engine") == "shap":
        pytest.importorskip("shap")
    model, x = line
    with pytest.raises(ValueError, match=reason):
        explained(model, x, **options)


def test_several_sources_are_explained_together(tmp_path):
    first, second = spectra(3), spectra(2, 60)[30:]
    target = first @ SLOPES[:3] + second @ SLOPES[3:] + 7
    data = {"X": [first, second], "y": target}
    model = nirs4all.run([KFold(3), LinearRegression()], data, save_artifacts=False, verbose=0)
    result = explained(model, {"X": [first, second]}, output_dir=tmp_path)
    both = np.hstack([first, second])
    np.testing.assert_allclose(result.values, (both - both.mean(axis=0)) * SLOPES, atol=1e-9)
    assert result.feature_names == ["source_0:x0", "source_0:x1", "source_0:x2", "source_1:x0", "source_1:x1"]
    assert (tmp_path / "shap_values.csv").is_file() and not (tmp_path / "input_features.csv").exists()
    with pytest.raises(ValueError, match="engine='shap' reads one source, and this data has several"):
        explained(model, data, engine="shap")
    with pytest.raises(ValueError, match="`visualizations` reads one source"):
        explained(model, data, visualizations=["spectral"])


def test_a_stack_with_original_columns_is_explained_on_the_spectra(tmp_path):
    """The values of a row of the run and of its archive add up to the predictions, one column for each band."""
    x = spectra()
    y = np.tanh(x @ SLOPES) + x[:, 0] * x[:, 1]
    steps = [KFold(3), {"branch": {"scaled": [StandardScaler(), PLSRegression(2)], "raw": [KNeighborsRegressor(3), LinearRegression()]}},
             {"merge": {"predictions": [{"branch": "scaled"}, {"branch": "raw", "select": "best"}], "include_original": True}}, {"model": LinearRegression(), "name": "Last"}]
    run = nirs4all.run(steps, (x, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0)
    row, = (row for row in lines(run, fold="refit", partition="train") if row["name"] == "Last")
    predicted = numbers(nirs4all.predict(row["model"].export(tmp_path / "stack.n4a"), x[:6]).predicted)
    for model in (row["model"], tmp_path / "stack.n4a"):
        result = explained(model, x[:6], method="kernel")
        assert np.shape(result.values) == (6, 5)
        np.testing.assert_allclose(np.sum(result.values, axis=1) + result.base_value, predicted, rtol=1e-6)


@pytest.mark.parametrize("engine", ["shap", "lime"])
def test_packages_use_the_same_background_and_bands_as_methods(line, engine):
    pytest.importorskip(engine)
    model, x = line
    data = SpectroDataset("new")
    data.add_samples(x, {"partition": "test"}, wavelengths=[str(1100 + i) for i in range(5)], unit="nm")
    options = {"sample_indices": [7, 2], "background_indices": [1, 4, 10, 6, 8, 16], "n_background": 4, "random_state": 91}
    native = explained(model, data, **options).to_explanation_v1()
    result = explained(model, data, engine=engine, **options)
    record = result.to_explanation_v1()
    for key in ("background", "rows", "axis", "groups", "output", "prediction"):
        assert record[key] == native[key]
    background = x[native["background"]["sample_indices"]]
    rows = x[[7, 2]]
    slopes = SLOPES
    if engine == "lime":
        # LIME fits a ridge on standardized columns. Ask it for the slopes of the known line.
        from lime.lime_tabular import LimeTabularExplainer

        lime = LimeTabularExplainer(background, mode="regression", discretize_continuous=False, feature_selection="none",
                                    random_state=options["random_state"])
        fits = [lime.explain_instance(row, lambda x: x @ SLOPES + 7) for row in rows]
        slopes = np.array([[weight for _, weight in sorted(fit.as_map()[1])] for fit in fits]) / background.std(axis=0)
    np.testing.assert_allclose(result.values, slopes * (rows - background.mean(axis=0)), atol=1e-7)


class GroupLine(LinearRegression):
    """Multiply the first column by the group of the sample."""
    calls = 0

    def predict(self, X, groups=None):
        GroupLine.calls += 1
        if GroupLine.calls > 12:
            raise AssertionError("Expected batches of masks")
        return X[:, 0] * (1 if groups is None else np.asarray(groups, dtype=float))


@pytest.mark.parametrize("engine, method", [("shap", "exact"), ("lime", "auto")])
def test_masks_keep_the_group_in_one_batch(engine: str, method: str, tmp_path: Path) -> None:
    pytest.importorskip(engine)
    x = spectra(2, 18)
    groups = np.arange(18) // 2 + 1
    y = x[:, 0] * groups
    GroupLine.calls = 0
    run = fitted([GroupLine()], x[:12], y[:12], tmp_path)
    GroupLine.calls = 0
    data = x[12:], y[12:], {"groups": groups[12:]}
    result = explained(run, data, engine=engine, method=method, sample_indices=[0, 2], random_state=2**34)
    assert GroupLine.calls == 3
    expected = (x[[12, 14], 0] - x[12:, 0].mean()) * groups[[12, 14]]
    np.testing.assert_allclose(result.values[:, 0], expected, rtol=0.01 if engine == "lime" else 1e-10)


def test_fitted_importance(tmp_path: Path) -> None:
    from sklearn.linear_model import Ridge

    x = spectra()
    y = x @ SLOPES
    model = fitted([{"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.5, "scale_x": False}}}], x, y, tmp_path)
    result = explained(model, x, method="coefficients", sample_indices=[3, 0], feature_names=list("abcde"))
    assert list(result.to_dataframe().columns) == ["feature", "coefficients"]
    expected = Ridge(alpha=0.5).fit(x, y).coef_
    np.testing.assert_allclose(result.values, expected, atol=1e-10)
    assert result.n_samples == 2 and result.base_value is None
    assert result.top_features[0] == "e"
    assert result.get_feature_importance()["b"] == pytest.approx(abs(expected[1]))
    with pytest.raises(ValueError, match="per sample"):
        result.get_sample_explanation(0)
    with pytest.raises(ValueError, match="per sample"):
        explained(model, x, method="coefficients", visualizations=["beeswarm"])


def test_infinite_selectivity_ratio(tmp_path: Path) -> None:
    x = spectra()
    model = fitted([{"model": {"class": "n4m:models.regularized.ridge"}}], x, x @ SLOPES, tmp_path)
    query = np.array([[-1., 0, 0, 0, 0], [1., 0, 0, 0, 0]])
    result = explained(model, query, method="selectivity_ratio", visualizations=["spectral"], output_dir=tmp_path / "out")
    assert result.visualizations["spectral"].is_file()
    assert result.values[0] == np.inf
    assert result.get_feature_importance()["x0"] == np.inf
    with pytest.raises(ValueError, match="infinite"):
        result.get_feature_importance(normalize=True)
    assert (tmp_path / "out" / "importance.csv").is_file()
    assert json.loads(result.visualizations["explanation_v1"].read_text())["values"][0] == "Infinity"


def test_fitted_importance_refuses_host(line: Any) -> None:
    with pytest.raises(ValueError, match="native"):
        explained(*line, method="vip")
