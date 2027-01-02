"""Check the documented YAML pair against the public SDK and raw test rows."""

from pathlib import Path

import numpy as np
import pytest
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from tests._core_reads import lines


def test_simple_pls_yaml_keeps_headerless_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    pipeline_path = "examples/configs/pipelines/simple_pls.yaml"
    dataset_path = "examples/configs/datasets/regression_basic.yaml"
    dataset = DatasetConfigs(dataset_path)
    result = nirs4all.run(pipeline_path, dataset, workspace_path=tmp_path, verbose=0, save_charts=False)
    assert isinstance(result, nirs4all.Results)
    with result:
        assert result.best.name == "PLSRegression"
        test, = lines(result, partition="test", fold="refit")

    data = Path("examples/sample_data/regression")
    # The run keeps the values of the files: a target is 27.53, where 1.10.0 gave 27.530000686645508.
    x_train, y_train, x_test, y_test = [np.loadtxt(data / f"{name}.csv.gz", delimiter=";") for name in ("Xcal", "Ycal", "Xval", "Yval")]
    assert (len(x_train), len(x_test)) == (131, 60)
    reference = make_pipeline(MinMaxScaler(), PLSRegression(n_components=10)).fit(x_train, y_train)
    np.testing.assert_array_equal(test["measured"], y_test)
    np.testing.assert_allclose(test["predicted"], reference.predict(x_test).ravel(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("name", "variants"), [("advanced_preprocessing.yaml", 1), ("generator_search.yaml", 10), ("multi_model.json", 3), ("documented_multisource_residual.yaml", 1)])
def test_each_example_recipe_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, variants: int) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    data = Path("examples/sample_data/regression")
    x_train, y_train, x_test, y_test = [np.loadtxt(data / f"{part}.csv.gz", delimiter=";") for part in ("Xcal", "Ycal", "Xval", "Yval")]
    x, y = np.vstack([x_train, x_test]), np.r_[y_train, y_test]
    if "multisource" in name:
        x = [x[:, :60], x[:, 60:]]
    with nirs4all.run(f"examples/configs/pipelines/{name}", (x, y, {"train": list(range(131))}), workspace_path=tmp_path, verbose=0, save_charts=False) as result:
        assert len(set(result.models.filter(role=["candidate", "input"]).table(columns=["variant"])["variant"])) == variants
        predicted = result.best.predictions("test").predicted.ravel()
        assert np.isfinite(predicted).all()
    if name.startswith("advanced"):
        snv = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
        slope = savgol_filter(snv, 11, 2, deriv=1, mode="interp", axis=1)
        reference = make_pipeline(MinMaxScaler(), PLSRegression(n_components=15)).fit(slope[:131], y_train)
        np.testing.assert_allclose(predicted, reference.predict(slope[131:]).ravel(), rtol=1e-7)
