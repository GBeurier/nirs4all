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
from nirs4all.pipeline.dagml import host_finetune


@pytest.mark.slow
def test_complete_recipe_preserves_augmentation_and_nested_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    path = Path(__file__).resolve().parents[3] / "examples/pipeline_samples/10_complete_all_features.json"
    protocols = json.loads(path.read_text(encoding="utf-8"))["pipeline"]
    candidates = protocols[1][3]["branch"]["generator_path"][1:]
    assert [step["model"]["params"]["alpha"] for step in candidates] == [0.1, 0.5, 0.9, 1.3]

    x = np.random.default_rng(42).standard_normal((102, 35))
    y = x[:, 3] + 2 * x[:, 4] - x[:, 10]
    (train, valid), = roles.SPXY(test_size=0.2).split(x[:90], y[:90])
    folds = list(KFold(3, shuffle=True, random_state=42).split(x[:90]))
    augmented = []
    searches = []
    fit = PLSRegression.fit
    tune = host_finetune.run_scoped_finetune

    def record_fit(self: PLSRegression, X: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        if len(X) > 90:
            augmented.append((self.n_components, len(X)))
        return fit(self, X, *args, **kwargs)

    def record_search(*args: Any, **kwargs: Any) -> Any:
        params, evidence = tune(*args, **kwargs)
        assert len(evidence["trials"]) == 5
        assert 2 <= params["n_components"] <= 10
        scope = evidence["scope"]
        searches.append((scope.get("fold_id"), {int(s.rsplit(".s", 1)[1]) for s in scope["training_sample_ids"]}))
        return params, evidence

    monkeypatch.setattr(PLSRegression, "fit", record_fit)
    monkeypatch.setattr(host_finetune, "run_scoped_finetune", record_search)
    with nirs4all.run(
        protocols, (x, y, {"train": 90}), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    ) as batch:
        pls, stacking = batch.runs
        ridge, gbr = stacking.runs
        assert augmented == [(5, 3 * len(train)), (5, 3 * 90)]
        for run, model in zip((pls, ridge, gbr), ("PLS-SPXY-Augmented", "Meta-Ridge-Stacked", "Meta-GBR-Final"), strict=True):
            rows = run.predictions.filter_predictions(load_arrays=True)
            assert {row["model_name"] for row in rows} == {model}
            validation = [r for r in rows if r["partition"] == "val" and str(r["fold_id"]).isdigit()]
            expected = [valid] if run is pls else [val for _, val in folds]
            for row, indices in zip(validation, expected, strict=True):
                np.testing.assert_array_equal(np.sort(row["sample_indices"]), np.sort(indices))
            test, = [r for r in rows if r["partition"] == "test" and r["fold_id"] == "final"]
            np.testing.assert_array_equal(test["sample_indices"], np.arange(90, 102))
            np.testing.assert_allclose(np.ravel(test["y_true"]), y[90:], atol=1e-6)
            assert test["test_score"] == pytest.approx(np.sqrt(np.mean((np.ravel(test["y_pred"]) - y[90:]) ** 2)))
            if run is not pls:
                assert {r["n_features"] for r in rows} == {20 + 15 + 5}
                artifact, = run._dagml_refit_artifacts
                order = artifact["mixed_producers"]
                assert len(set(order)) == 5
                assert [node.split(".")[0] for node in order] == ["branch:0", "branch:1", "branch:2", "branch:3", "branch:3"]

    # Every search sees only the corresponding training IDs, including
    # the two inner folds that produce each outer fold's training features.
    assert len(searches) == 20
    for offset in (0, 10):
        scopes = dict(searches[offset:offset + 10])
        assert scopes[None] == set(range(90))
        for i, (train, _) in enumerate(folds):
            assert scopes[f"fold{i}"] == set(train)
            left, right = (scopes[f"fold{i}.inner.fold{j}"] for j in range(2))
            assert left.isdisjoint(right) and left | right == set(train)
