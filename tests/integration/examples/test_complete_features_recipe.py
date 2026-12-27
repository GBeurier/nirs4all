"""Exercise both protocols of the complete sample through the public runner."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all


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
    with nirs4all.run(
        protocols, (x, y, {"train": 90}), workspace_path=tmp_path, refit={"top_k": 2}, save_artifacts=False, save_charts=False, verbose=0,
    ) as batch:
        pls, stacking = batch.runs
        for run, model in ((pls, "PLS-SPXY-Augmented"), (stacking, "Meta-Ridge-Stacked"), (stacking, "Meta-GBR-Final")):
            rows = run.predictions.filter_predictions(model_name=model)
            if run is stacking:  # 20 columns of a PCA, 15 of the derivatives, and a prediction of 5 models.
                assert {row["n_features"] for row in rows} == {20 + 15 + 5}
            validation = [r for r in rows if r["partition"] == "val" and str(r["fold_id"]).removeprefix("fold").isdigit()]
            expected = [valid] if run is pls else [val for _, val in folds]
            for row, indices in zip(validation, expected, strict=True):
                np.testing.assert_array_equal(np.sort(row["sample_indices"]), np.sort(indices))
            test, = [r for r in rows if r["partition"] == "test" and r["fold_id"] == "final"]
            np.testing.assert_array_equal(test["sample_indices"], np.arange(90, 102))
            np.testing.assert_allclose(np.ravel(test["y_true"]), y[90:], atol=1e-6)
            assert test["test_score"] == pytest.approx(np.sqrt(np.mean((np.ravel(test["y_pred"]) - y[90:]) ** 2)))
        # The final model of a single split learns every training row.
        assert augmented == [(5, 3 * len(train)), (5, 3 * 90)]
