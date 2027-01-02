"""Exercise both protocols of the complete sample through the public runner."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from tests._core_reads import lines


@pytest.mark.slow
def test_complete_recipe_augments_training_rows_and_stacks_the_selected_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path(__file__).resolve().parents[3] / "examples/pipeline_samples/10_complete_all_features.json"
    protocols = json.loads(path.read_text(encoding="utf-8"))["pipeline"]
    candidates = protocols[1][3]["branch"]["generator_path"][1:]
    assert [step["model"]["params"]["alpha"] for step in candidates] == [0.1, 0.5, 0.9, 1.3]

    x = np.random.default_rng(42).standard_normal((102, 35))
    y = x[:, 3] + 2 * x[:, 4] - x[:, 10]
    (train, valid), = roles.SPXY(test_size=0.2).split(x[:90], y[:90])
    folds = list(KFold(3, shuffle=True, random_state=42).split(x[:90]))
    augmented = []
    fit = PLSRegression.fit

    def record_fit(self: PLSRegression, X: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        if len(X) > 90:
            augmented.append((self.n_components, len(X)))
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(PLSRegression, "fit", record_fit)
    stacked = []
    fit_ridge = Ridge.fit

    def record_stack(self: Ridge, X: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        if X.shape == (90, 40):
            stacked.append(np.array(X))
        return fit_ridge(self, X, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", record_stack)
    with nirs4all.run(
        protocols, (x, y, {"train": 90}), workspace_path=tmp_path, refit={"top_k": 2}, save_artifacts=False, save_charts=False, verbose=0,
    ) as batch:
        pls, stacking = (batch.models.filter(run=run) for run in batch.runs["run"])
        for run, model in ((pls, "PLS-SPXY-Augmented"), (stacking, "Meta-Ridge-Stacked"), (stacking, "Meta-GBR-Final")):
            rows = lines(run, name=model)
            if run is stacking:
                assert {row["model"].n_features for row in rows} == {20 + 15 + 5}
            validation = [r for r in rows if r["partition"] == "cv" and str(r["fold"]).removeprefix("fold").isdigit()]
            expected = [valid] if run is pls else [val for _, val in folds]
            for row, indices in zip(validation, expected, strict=True):
                np.testing.assert_array_equal(np.sort(row["positions"]), np.sort(indices))
            test, = [r for r in rows if r["partition"] == "test" and r["fold"] == "refit"]
            np.testing.assert_array_equal(test["positions"], np.arange(90, 102))
            np.testing.assert_allclose(np.ravel(test["measured"]), y[90:], atol=1e-6)
            assert test["score"] == pytest.approx(np.sqrt(np.mean((np.ravel(test["predicted"]) - y[90:]) ** 2)))
        # The last Ridge reads 20 columns of a PCA, 15 of a truncated SVD, and a prediction of 5 models.
        scaled = roles.SNV().fit(x[:90]).transform(MinMaxScaler((0.1, 0.9)).fit_transform(x[:90]))
        features = np.hstack([made.fit_transform(scaled) for made in (PCA(20, random_state=42), TruncatedSVD(15, random_state=42))])
        (columns,) = stacked
        np.testing.assert_allclose(columns[:, :35], features, atol=1e-8)
        assert min(np.corrcoef(predicted, y[:90])[0, 1] for predicted in columns[:, 35:].T) > 0.3
        # The final model of a single split learns every training row.
        assert augmented == [(5, 3 * len(train)), (5, 3 * 90)]
