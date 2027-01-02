"""A model keeps the name of the recipe, in its file and in its explanations."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all

pytestmark = pytest.mark.sklearn


@pytest.mark.parametrize(("step", "name"), [(PLSRegression(2), "PLSRegression"), ({"model": PLSRegression(2), "name": "moisture"}, "moisture")])
def test_a_row_and_a_file_give_the_name_of_the_model(tmp_path: Path, step, name: str) -> None:
    x = np.random.default_rng(8).normal(size=(40, 6)).astype(np.float32)
    y = x[:, 0] * 2 - x[:, 3]
    with nirs4all.run([KFold(3), step], (x, y), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        best = result.best
        assert best.name == name
        file = result.export(tmp_path / "model.n4a")
        assert nirs4all.load_model(file).name == name
        for source in (best, file):
            assert nirs4all.explain(source, x[:5], verbose=0).model_name == name
