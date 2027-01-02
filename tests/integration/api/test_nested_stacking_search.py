"""Public nested stack isolation and fitted archive replay on retained samples."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all import Results
from nirs4all.operators.models import MetaModel
from tests._core_reads import lines


def test_mixed_cv_aligns_processed_features_by_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the downstream training matrix with independent fold-local sklearn fits."""
    x, y = make_regression(n_samples=48, n_features=4, random_state=17)
    x = x.astype(np.float32)
    captured = []
    fit = Ridge.fit

    def record(estimator: Ridge, features: np.ndarray, targets: np.ndarray, **kwargs: Any) -> Any:
        if features.shape[1] == 5:
            captured.append((features.copy(), targets.copy()))
        return fit(estimator, features, targets, **kwargs)

    monkeypatch.setattr(Ridge, "fit", record)
    pipeline = [
        KFold(3), {"branch": [[{"model": Ridge(alpha=0.1)}, {"model": Ridge(alpha=1e6)}], [StandardScaler()]]},
        {"merge": {"predictions": [{"branch": 0, "select": "best", "metric": "rmse"}], "features": [1],
                   "output_as": "features"}}, {"model": Ridge()},
    ]
    run = nirs4all.run(pipeline, (x, y), refit=False, workspace_path=tmp_path, verbose=0)
    assert isinstance(run, Results)
    try:
        assert not any(row["fold"] == "refit" for row in lines(run))
        for (train, _), (matrix, targets) in zip(KFold(3).split(x), captured, strict=True):
            ordered = np.asarray(sorted(train, key=lambda i: f"s{i}"))
            predicted = np.empty(len(train))
            for fold in range(2):
                valid = np.arange(len(train)) % 2 == fold
                model = Ridge(alpha=0.1).fit(x[ordered[~valid]], y[ordered[~valid]])
                predicted[valid] = model.predict(x[ordered[valid]])
            # Targets are unique and identify the received order independently.
            lookup = np.argsort(y[ordered])
            pos = np.argsort(targets.ravel())
            np.testing.assert_allclose(targets.ravel()[pos], y[ordered][lookup], rtol=1e-6)
            np.testing.assert_allclose(matrix[pos, -1], predicted[lookup], rtol=1e-5, atol=1e-4)
            processed = StandardScaler().fit(x[train]).transform(x[ordered])
            np.testing.assert_allclose(matrix[pos, :-1], processed[lookup], atol=1e-6)
    finally:
        run.close()


@pytest.mark.parametrize("named", ["pairs", "steps"])
def test_a_search_finds_the_named_steps_of_a_branch(named: str) -> None:
    """A pair `("pca", PCA(2))` in a branch and a named `MetaModel` are searched like named steps."""
    x, y = make_regression(n_samples=45, n_features=6, noise=2.0, random_state=3)
    steps = {"pairs": [("pca", PCA(2)), Ridge()], "steps": [{"name": "pca", "preprocessing": PCA(2)}, Ridge()]}
    last = {"pairs": ("last", MetaModel(Ridge())), "steps": {"name": "last", "model": Ridge()}}

    def recipe(size: int | None = None, alpha: float | None = None) -> list[Any]:
        if size is None:
            return [KFold(3), {"branch": {"a": steps[named], "b": [Ridge(50.0)]}}, {"merge": "predictions"}, last[named]]
        return [KFold(3), {"branch": {"a": [PCA(size), Ridge()], "b": [Ridge(50.0)]}}, {"merge": "predictions"}, Ridge(alpha)]

    space = {"pca.n_components": [1, 4], "last.alpha": [0.1, 1000.0]}
    options: dict[str, Any] = {"verbose": 0, "save_artifacts": False}
    found = nirs4all.run(recipe(), (x, y), tuning={"sampler": "grid", "space": space}, **options)
    scores = {
        (size, alpha): nirs4all.run(recipe(size, alpha), (x, y), **options).best.score()
        for size in space["pca.n_components"]
        for alpha in space["last.alpha"]
    }
    size, alpha = min(scores, key=lambda key: scores[key])
    assert found.best.search["params"] == {"pca.n_components": size, "last.alpha": alpha}
    assert found.best.score() == pytest.approx(scores[size, alpha], rel=1e-9)
