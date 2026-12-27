"""What the Python host declares about the columns of its operators, compared with a real fit."""

import nirs4all_core as core
import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA, FastICA, KernelPCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.random_projection import GaussianRandomProjection

ROWS, WIDTH = 24, 8


class Pairs(TransformerMixin, BaseEstimator):
    """A step of a user, which says how many columns it gives."""

    def __init__(self, n_pairs=3):
        self.n_pairs = n_pairs

    @property
    def columns(self):
        return {"form": "exact", "columns": self.n_pairs}

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        return x[:, : self.n_pairs] - x[:, -self.n_pairs :]


class Quiet(Pairs):
    columns = None


class Chosen(BaseEstimator, TransformerMixin):
    """`n_components` is a setting of its fit, not the number of its columns."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        return x[:, :5]


def _data():
    x = np.random.default_rng(3).normal(size=(ROWS, WIDTH))
    ids = [f"r{row}" for row in range(ROWS)]
    source = {"name": "nir", "sample_ids": ids, "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
              "feature_names": None, "axis_units": {}, "axis_coordinates": {}, "array": {"dtype": "float64", "shape": [ROWS, WIDTH], "values": x.tolist()}}
    data = {"schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "columns", "sample_ids": ids, "sources": [source],
            "groups": None, "y": {"dtype": "float64", "shape": [ROWS], "values": (x[:, 0] - x[:, 1]).tolist()},
            "partitions": {"dtype": "<U5", "shape": [ROWS], "values": ["train"] * ROWS}}
    return {"schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids, "fold_ids": [None] * ROWS, "dataset": data}


@pytest.mark.parametrize(
    ("step", "form", "columns"),
    [
        (StandardScaler(), "exact", 8),
        (PCA(n_components=3), "exact", 3),
        (PCA(n_components=0.9), "at_most", 8),
        (PCA(), "unknown", None),
        (PLSRegression(n_components=2), "exact", 2),
        (FastICA(n_components=20), "at_most", 20),
        (KernelPCA(n_components=4), "exact", 4),
        (Nystroem(n_components=12), "at_most", 12),
        (GaussianRandomProjection(n_components=5), "exact", 5),
        (SelectKBest(f_regression, k=4), "exact", 4),
        (SelectKBest(f_regression, k="all"), "at_most", 8),
        (VarianceThreshold(), "at_most", 8),
        (PolynomialFeatures(2), "unknown", None),
        (Pipeline([("scale", StandardScaler())]), "unknown", None),
        (Pairs(), "exact", 3),
        (Quiet(), "unknown", None),
        (Chosen(), "unknown", None),
    ],
    ids=lambda value: type(value).__name__ if hasattr(value, "fit") else str(value),
)
@pytest.mark.filterwarnings("ignore")
def test_a_run_has_the_columns_that_were_said(step, form, columns):
    host, data = core.SklearnHost(), _data()
    if isinstance(step, PLSRegression):  # Without a word, a PLS is a model.
        step = {"preprocessing": step}
    recipe = [KFold(3), step, {"model": Ridge()}]
    answer = core.pipeline_columns(data, recipe, host=host)
    row = answer["steps"][0]
    assert row["reads"] == {"form": "exact", "columns": WIDTH}
    assert row["gives"] == ({"form": form} if columns is None else {"form": form, "columns": columns})
    assert core.pipeline_columns(WIDTH, recipe, host=host)["steps"][0]["reads"] == row["reads"]

    shapes = core.run_pipeline(data, recipe, host=host)._record["results"]["manifest"]["run"]["shapes"]
    (rows, given), = shapes.values()
    assert rows == ROWS
    assert columns is None or (given == columns if form == "exact" else given <= columns)


def test_too_many_components_are_refused_before_the_first_fit():
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"class": "n4m:preprocessing.scatter.snv"}, {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 50}}}]}
    refusal = core.pipeline_columns({"nir": 20}, recipe)["refusal"]
    assert refusal.endswith("receives 20 columns, and n_components upper bound is 20; got 50")
    with pytest.raises(RuntimeError, match="receives 8 columns, and n_components upper bound is 8; got 50"):
        core.run_pipeline(_data(), recipe)
