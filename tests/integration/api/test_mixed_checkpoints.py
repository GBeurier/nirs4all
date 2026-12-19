"""Public mixed-feature checkpoints on a shared, feature-dependent FoldSet."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.in_process_runner import in_process_enabled


def test_mixed_checkpoints_reuse_design_and_preserve_unranked_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(72, 5)).astype(np.float32)
    y = (x[:, 0] + x[:, 2]).astype(np.float32)
    observed = []
    terminal_fits = []
    fit = Ridge.fit

    def track(model, features, targets, **options):
        if features.shape == (40, 7):
            terminal_fits.append((features.copy(), targets.ravel().copy()))
        return fit(model, features, targets, **options)

    monkeypatch.setattr(Ridge, "fit", track)

    class RecordingSplit(KFold):
        def split(self, X, y=None, groups=None):
            observed.append(X.copy())
            yield from super().split(X, y, groups)

    def evaluate(name: str, targets: np.ndarray) -> list[np.ndarray]:
        pipeline = [
            StandardScaler(), RecordingSplit(3),
            {"branch": {"base": [StandardScaler(), Ridge(alpha=100), Ridge(alpha=0.1)], "spectra": [StandardScaler()]}},
            {"merge": {"predictions": [{"branch": "base", "select": "all", "metric": "rmse"}], "features": ["spectra"]}},
            {"model": Ridge(alpha=0.5), "name": "weak"},
            {"model": Ridge(alpha=50), "name": "strong"},
        ]
        if name == "perturbed":
            pipeline[-2:] = [Ridge(alpha=0.5), Ridge(alpha=50)]
        batch = nirs4all.run(
            pipeline, (x, targets, {"train": 60}), workspace_path=tmp_path / name, save_charts=False, save_artifacts=True, verbose=0, random_state=42,
        )
        try:
            assert len(batch.runs) == 2
            predictions = []
            identifiers = set()
            for run, label in zip(batch.runs, ("weak", "strong"), strict=True):
                artifact, = run._dagml_refit_artifacts
                assert artifact["mixed_producers"] == ["branch:0.node:1", "branch:0.node:2"]
                rows = run.predictions.filter_predictions(load_arrays=True)
                assert {r["model_name"] for r in rows} == ({label} if name == "reference" else {"Ridge"})
                assert {r["n_features"] for r in rows} == {7}
                validation = [r for r in rows if r["partition"] == "val" and r["fold_id"] not in {"avg", "w_avg"}]
                for row, (_, expected) in zip(validation, KFold(3).split(x[:60]), strict=True):
                    np.testing.assert_array_equal(row["sample_indices"], expected)
                test, = [r for r in rows if r["partition"] == "test" and r["fold_id"] == "final"]
                np.testing.assert_array_equal(test["sample_indices"], np.arange(60, 72))
                identifiers.add(test["id"])
                predictions.append(np.ravel(test["y_pred"]))
                path = run.export(tmp_path / f"{name}-{label}.n4a")
                with monkeypatch.context() as guard:
                    guard.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected fit during prediction"))
                    replay = nirs4all.predict(path, x[60:][::-1])
                np.testing.assert_allclose(np.ravel(replay.y_pred), predictions[-1][::-1], atol=1e-5, rtol=1e-6)
            assert len(identifiers) == 2
            return predictions
        finally:
            batch.close()

    baseline = evaluate("reference", y)
    if in_process_enabled():
        assert len(terminal_fits) == 6
        for fold, (train, _) in enumerate(KFold(3).split(x[:60])):
            ordered = np.asarray(sorted(train, key=lambda i: f"s{i}"))
            expected = np.empty((len(train), 2))
            for inner in range(2):
                valid = np.arange(len(train)) % 2 == inner
                for column, alpha in enumerate((100, 0.1)):
                    model = make_pipeline(StandardScaler(), StandardScaler(), Ridge(alpha=alpha))
                    model.fit(x[ordered[~valid]], y[ordered[~valid]])
                    expected[valid, column] = model.predict(x[ordered[valid]])
            # Independent alignment by unique target, without assuming dispatch order.
            for features, targets in terminal_fits[fold::3]:
                pos, lookup = np.argsort(targets), np.argsort(y[ordered])
                np.testing.assert_allclose(targets[pos], y[ordered][lookup], atol=1e-6)
                np.testing.assert_allclose(features[pos, :2], expected[lookup], atol=1e-5)
    y[60:] += 1e4
    perturbed = evaluate("perturbed", y)
    assert len(observed) == 2
    for coordinates in observed:
        np.testing.assert_allclose(coordinates, StandardScaler().fit_transform(x[:60]), atol=1e-6)
    assert not np.allclose(*baseline)
    np.testing.assert_allclose(baseline, perturbed, atol=1e-6)
