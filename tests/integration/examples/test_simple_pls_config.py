"""Check the documented YAML pair against the public SDK and raw test rows."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.config import validate_config_file
from nirs4all.data import DatasetConfigs
from nirs4all.pipeline import PipelineConfigs


def test_simple_pls_yaml_keeps_headerless_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    pipeline_path = "examples/configs/pipelines/simple_pls.yaml"
    dataset_path = "examples/configs/datasets/regression_basic.yaml"
    for path in (pipeline_path, dataset_path):
        valid, errors, _ = validate_config_file(path)
        assert valid, errors

    pipeline = PipelineConfigs(pipeline_path, name="simple_pls")
    dataset = DatasetConfigs(dataset_path)
    result = nirs4all.run(pipeline, dataset, workspace_path=tmp_path, verbose=0, save_charts=False)
    assert isinstance(result, nirs4all.RunResult)
    with result:
        assert result.best["model_name"] == "PLSRegression"
        test, = result.predictions.filter_predictions(partition="test", fold_id="final")

    data = Path("examples/sample_data/regression")
    # The features are read in 32 bits. The targets keep the values of the file: 27.53, where 1.10.0 gave 27.530000686645508.
    x_train, y_train, x_test, y_test = [
        np.loadtxt(data / f"{name}.csv.gz", delimiter=";", dtype=dtype)
        for name, dtype in (("Xcal", np.float32), ("Ycal", np.float64), ("Xval", np.float32), ("Yval", np.float64))
    ]
    assert (len(x_train), len(x_test)) == (131, 60)
    reference = make_pipeline(MinMaxScaler(), PLSRegression(n_components=10)).fit(x_train, y_train)
    np.testing.assert_array_equal(test["y_true"], y_test)
    np.testing.assert_allclose(test["y_pred"], reference.predict(x_test).ravel(), rtol=1e-5, atol=1e-5)
