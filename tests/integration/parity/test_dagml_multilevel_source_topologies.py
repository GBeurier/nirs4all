"""Named MetaModels can reuse earlier prediction producers at later levels."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.operators.models import MetaModel


@pytest.mark.parity
@pytest.mark.parametrize("second_sources", [["first", "Ridge"], ["Ridge", "first"]])
def test_named_metamodel_reuses_base_prediction_at_second_level(
    tmp_path, monkeypatch: pytest.MonkeyPatch, second_sources: list[str],
) -> None:
    """A diamond source graph retains its declared feature order and replay closure."""
    features, targets = make_regression(n_samples=48, n_features=6, noise=0.1, random_state=42)
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        PLSRegression(n_components=2),
        Ridge(alpha=100),
        {"model": MetaModel(Ridge(), source_models=["PLSRegression", "Ridge"], name="first")},
        {"model": MetaModel(Lasso(alpha=0.1), source_models=second_sources, name="second")},
    ]
    native = nirs4all.run(pipeline, (features, targets),
                          refit=True, workspace_path=tmp_path / "native", save_artifacts=True,
                          save_charts=False, verbose=0)
    try:
        path = Path(__file__).with_name("fixtures") / "historical-multilevel-oof.json"
        historical = json.loads(path.read_text(encoding="utf-8"))["regression"]["second_sources0" if second_sources[0] == "first" else "second_sources1"]
        indices = historical["sample_indices"]
        assert sorted(indices) == list(range(len(targets)))
        np.testing.assert_array_equal(historical["y_true"], np.asarray(targets[indices], dtype=np.float32))
        assert root_mean_squared_error(historical["y_true"], historical["y_pred"]) == pytest.approx(historical["val_score"], abs=1e-6)
        assert historical["val_score"] == pytest.approx(12.489151848289701 if second_sources[0] == "first" else 12.489720546134414, abs=1e-6)
        assert np.isfinite(native.cv_best_score)
        # Independently check the active nested-CV observations against
        # their outer split and report the score at the same sample grain.
        validation = {str(row["fold_id"]): row for row in native.predictions.filter_predictions(partition="val") if ".inner." not in row["fold_id"]}
        folds = list(KFold(3, shuffle=True, random_state=42).split(features, targets))
        assert set(validation) == {"fold0", "fold1", "fold2", "avg", "w_avg"}
        for label, row in validation.items():
            samples = row["sample_indices"]
            expected_ids = folds[int(label.removeprefix("fold"))][1] if label.removeprefix("fold").isdigit() else range(len(targets))
            assert sorted(samples) == sorted(expected_ids)
            assert len(set(row["sample_ids"])) == len(samples)
            truth = np.asarray(row["y_true"]).ravel()
            predicted = np.asarray(row["y_pred"]).ravel()
            np.testing.assert_array_equal(truth, np.asarray(targets[samples]))
            assert np.isfinite(predicted).all()
            assert row["val_score"] == pytest.approx(root_mean_squared_error(truth, predicted), abs=1e-6)
        x = features[:7]
        oof = {}
        for name in ("PLSRegression", "Ridge", "first"):
            (row,) = native.filter(model_name=name, partition="val", fold_id="avg")
            oof[name] = np.ravel(row["y_pred"])[np.argsort(row["sample_indices"])]
        new = {"PLSRegression": PLSRegression(n_components=2).fit(features, targets).predict(x).ravel(),
               "Ridge": Ridge(alpha=100).fit(features, targets).predict(x)}
        new["first"] = Ridge().fit(np.column_stack([oof["PLSRegression"], oof["Ridge"]]), targets).predict(
            np.column_stack([new["PLSRegression"], new["Ridge"]]))
        expected = Lasso(alpha=0.1).fit(np.column_stack([oof[name] for name in second_sources]), targets).predict(
            np.column_stack([new[name] for name in second_sources]))
        archive = native.export(tmp_path / "multi_source_meta.n4a")
        def forbid_fit(*args, **kwargs):
            pytest.fail("explicit archive replay refitted a stacking producer")

        with monkeypatch.context() as no_fit:
            for model in (PLSRegression, Ridge, Lasso):
                no_fit.setattr(model, "fit", forbid_fit)
            np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x).y_pred), expected, rtol=1e-6)
    finally:
        native.close()
