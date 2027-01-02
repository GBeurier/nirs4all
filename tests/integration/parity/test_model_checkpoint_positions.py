"""Public oracles for ordered model checkpoints around pipeline stages."""

import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from tests._core_reads import lines

from ._reference import reference_lines

# Measured SDK 1.10.0 final rows retain their historical branch order.
_CHECKPOINT_REFERENCES = json.loads(Path(__file__).with_name("model_checkpoint_reference.json").read_text(encoding="utf-8"))


def _dataset(*, outlier: bool = False) -> tuple[SpectroDataset, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(804)
    features = rng.normal(size=(34, 8))
    targets = 2 * features[:, 0] - features[:, 1] + 0.1 * rng.normal(size=34)
    if outlier:
        targets[3] = 25.0
    dataset = SpectroDataset("checkpoint_positions")
    dataset.add_samples(features[:30], {"partition": "train"}, feature_names=[str(index) for index in range(8)])
    dataset.add_samples(features[30:], {"partition": "test"})
    dataset.add_targets(targets.reshape(-1, 1))
    return dataset, features[30:], targets[30:]


def _splitter() -> KFold:
    return KFold(2, shuffle=True, random_state=1)


def _first_model() -> dict:
    return {"model": PLSRegression(n_components=2)}


def _second_model() -> dict:
    return {"model": Ridge(alpha=0.3)}


def _pipeline(stage: str) -> list:
    if stage == "none":
        return [_splitter(), _first_model(), _second_model()]
    if stage == "preprocessing":
        return [_splitter(), _first_model(), StandardScaler(), _second_model()]
    if stage == "y_processing":
        return [_splitter(), _first_model(), {"y_processing": StandardScaler()}, _second_model()]
    if stage == "feature_augmentation":
        return [_splitter(), _first_model(), {"feature_augmentation": [StandardScaler()], "action": "add"}, _second_model()]
    if stage == "concat_transform":
        return [_splitter(), _first_model(), {"concat_transform": [StandardScaler(), MinMaxScaler()]}, _second_model()]
    if stage == "splitter":
        return [_splitter(), _first_model(), _splitter(), _second_model()]
    if stage == "branch":
        return [_splitter(), _first_model(), {"branch": [[StandardScaler()], [MinMaxScaler()]]}, _second_model()]
    if stage == "merge":
        return [_splitter(), {"branch": [[StandardScaler()], [MinMaxScaler()]]}, _first_model(), {"merge": "features"}, _second_model()]
    if stage == "exclude":
        return [_splitter(), _first_model(), {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]}, _second_model()]
    raise ValueError(f"unknown checkpoint stage {stage!r}")


@pytest.mark.parity
@pytest.mark.parametrize("stage", ["none", "preprocessing", "y_processing", "feature_augmentation", "concat_transform"])
def test_two_model_checkpoints_preserve_final_predictions_and_archive(tmp_path, stage: str) -> None:
    """Both model identities survive; each final prediction agrees with legacy."""
    historical = _CHECKPOINT_REFERENCES[stage]
    native_data, x_test, _ = _dataset()
    native = nirs4all.run(_pipeline(stage), native_data,
                         workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        assert sorted(model.name for model in native.models) == historical["models"] == ["PLSRegression", "Ridge"]
        native_rows = lines(native)
        legacy_rows = reference_lines(historical["rows"])
        for model in historical["models"]:
            native_final = next(row for row in native_rows if row["name"] == model
                                and row["partition"] == "test" and row["fold"] == "refit")
            legacy_final = next(row for row in legacy_rows if row["name"] == model
                                and row["partition"] == "test" and row["fold"] == "refit")
            assert native_final["score"] == pytest.approx(legacy_final["score"], abs=1e-5)
            np.testing.assert_allclose(np.asarray(native_final["predicted"]).ravel(),
                                       np.asarray(legacy_final["predicted"]).ravel(), atol=1e-5)
        selected_model = native.best.name
        selected_final = next(row for row in native_rows if row["name"] == selected_model
                              and row["partition"] == "test" and row["fold"] == "refit")
        archive = native.export(tmp_path / "checkpoint.n4a")
        replay = np.asarray(nirs4all.predict(archive, x_test).predicted).ravel()
        np.testing.assert_allclose(replay, np.asarray(selected_final["predicted"]).ravel(), atol=1e-4)
    finally:
        native.close()


@pytest.mark.parity
def test_exclusion_between_model_checkpoints_preserves_original_folds_and_refits(tmp_path) -> None:
    """The first model uses all rows; the second retains its original fold sides after exclusion."""
    historical = _CHECKPOINT_REFERENCES["exclude"]
    native_data, x_test, _ = _dataset(outlier=True)
    native = nirs4all.run(_pipeline("exclude"), native_data,
                         workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        assert sorted(model.name for model in native.models) == historical["models"] == ["PLSRegression", "Ridge"]
        native_rows = lines(native)
        legacy_rows = reference_lines(historical["rows"])
        for model in historical["models"]:
            native_final = next(row for row in native_rows if row["name"] == model
                                and row["partition"] == "test" and row["fold"] == "refit")
            legacy_final = next(row for row in legacy_rows if row["name"] == model
                                and row["partition"] == "test" and row["fold"] == "refit")
            assert np.isfinite(native_final["score"])
            assert native_final["score"] == pytest.approx(legacy_final["score"], abs=1e-5)
            np.testing.assert_allclose(np.asarray(native_final["predicted"]).ravel(),
                                       np.asarray(legacy_final["predicted"]).ravel(), atol=1e-5)
        assert native.best.name == "Ridge"
        selected_final = next(row for row in native_rows if row["name"] == "Ridge"
                              and row["partition"] == "test" and row["fold"] == "refit")
        archive = native.export(tmp_path / "checkpoint_exclude.n4a")
        np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x_test).predicted).ravel(),
                                   np.asarray(selected_final["predicted"]).ravel(), atol=1e-4)
    finally:
        native.close()


@pytest.mark.parity
@pytest.mark.parametrize("named", [False, True])
def test_shared_branch_terminal_fits_and_replays_its_own_preprocessing(tmp_path, monkeypatch, named: bool) -> None:
    """Compare every native branch to fold-local fits and replay the CV winner without fitting."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 50))
    y = np.sum(x[:, :5], axis=1) + 0.1 * rng.normal(size=100)
    dataset = (x, y, {"train": 80})
    if named:
        # Preserve declaration order even when JSON map keys would sort differently.
        branches = {"z-range": [MinMaxScaler()], "a-scale": [StandardScaler()]}
        transforms = {"z-range": MinMaxScaler, "a-scale": StandardScaler}
    else:
        branches = [[{"class": "sklearn.preprocessing.StandardScaler"}]]
        transforms = {"branch_0": StandardScaler}
    splitter = ShuffleSplit(n_splits=2, test_size=0.2, random_state=42)
    pipeline = [splitter, {"branch": branches}, {"model": Ridge(alpha=1.0)}]
    native = nirs4all.run(pipeline, dataset, workspace_path=tmp_path, save_artifacts=True, save_charts=False, verbose=0)
    try:
        rows = lines(native)
        assert {r["branch"] for r in rows} == set(transforms)
        finals = {}
        scores = {}
        for name, transform in transforms.items():
            oof: dict[int, list[float]] = {}
            for fold, (train, validation) in enumerate(splitter.split(x[:80])):
                row, = [r for r in rows if r["branch"] == name and r["partition"] == "cv" and str(r["fold"]) == f"fold{fold}"]
                ids = np.asarray(row["positions"])
                np.testing.assert_array_equal(np.sort(ids), np.sort(validation))
                fitted = make_pipeline(transform(), Ridge(alpha=1.0)).fit(x[train], y[train])
                expected_fold = fitted.predict(x[ids])
                np.testing.assert_allclose(np.ravel(row["predicted"]), expected_fold, rtol=2e-5, atol=2e-5)
                for sample, prediction in zip(ids, expected_fold, strict=True):
                    oof.setdefault(int(sample), []).append(float(prediction))
            # A resampled validation row contributes once, using its mean OOF prediction.
            assert len(oof) == 28 and any(len(values) > 1 for values in oof.values())
            scores[name] = np.sqrt(np.mean([(y[sample] - np.mean(values)) ** 2 for sample, values in oof.items()]))
            average, = [r for r in rows if r["branch"] == name and r["partition"] == "cv" and r["fold"] == "folds"]
            assert average["score"] == pytest.approx(scores[name], abs=1e-5)
            final, = [r for r in rows if r["branch"] == name and r["partition"] == "test" and r["fold"] == "refit"]
            np.testing.assert_array_equal(final["positions"], np.arange(80, 100))
            expected = make_pipeline(transform(), Ridge(alpha=1.0)).fit(x[:80], y[:80]).predict(x[80:])
            finals[name] = np.ravel(final["predicted"])
            np.testing.assert_allclose(finals[name], expected, rtol=2e-5, atol=2e-5)
            assert not np.allclose(finals[name], Ridge().fit(x[:80], y[:80]).predict(x[80:]))
        if named:
            assert not np.allclose(finals["z-range"], finals["a-scale"])
            assert scores["a-scale"] < scores["z-range"]
        (winner,) = native.best.branch
        assert winner == min(scores, key=scores.__getitem__)
        archive = native.export(tmp_path / "common-terminal.n4a")
        monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected refit"))
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[80:]).predicted), finals[winner], rtol=1e-8, atol=1e-9)
    finally:
        native.close()


@pytest.mark.parity
def test_model_before_a_feature_merge_is_an_extra_output(tmp_path) -> None:
    """The first model is scored in each branch. The last model is fitted once, on the merged features.

    Releases up to 1.10.0 fitted the last model on each branch alone. Its
    expected values come from scikit-learn; those of the first model are unchanged.
    """
    historical = _CHECKPOINT_REFERENCES["merge"]
    native_data, x_test, y_test = _dataset()
    features = np.asarray(native_data.x({"partition": "train"}, layout="2d"))
    targets = np.asarray(native_data.y({"partition": "train"})).ravel()
    merged = make_pipeline(FeatureUnion([("standard", StandardScaler()), ("minmax", MinMaxScaler())]), Ridge(alpha=0.3))
    native = nirs4all.run(_pipeline("merge"), native_data,
                         workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        assert {model.name for model in native.models} == {"PLSRegression", "Ridge"}
        native_rows = lines(native)
        actual = [row for row in native_rows if row["name"] == "PLSRegression" and row["partition"] == "test" and row["fold"] == "refit"]
        reference = [row for row in reference_lines(historical["rows"]) if row["name"] == "PLSRegression" and row["partition"] == "test" and row["fold"] == "refit"]
        actual.sort(key=lambda row: row["branch"])
        assert [row["branch"] for row in actual] == ["branch_0", "branch_1"]
        for row, expected in zip(actual, reference, strict=True):
            np.testing.assert_allclose(np.ravel(row["predicted"]), np.ravel(expected["predicted"]), atol=1e-5)
        ridge = {(row["partition"], str(row["fold"])): row for row in native_rows if row["name"] == "Ridge"}
        final = merged.fit(features, targets).predict(x_test)
        np.testing.assert_allclose(np.ravel(ridge["test", "refit"]["predicted"]), final, atol=1e-5)
        assert ridge["test", "refit"]["score"] == pytest.approx(np.sqrt(np.mean((final - y_test) ** 2)), abs=1e-5)
        for fold, (train, validation) in enumerate(_splitter().split(features)):
            row = ridge["cv", f"fold{fold}"]
            expected = dict(zip(validation, merged.fit(features[train], targets[train]).predict(features[validation]), strict=True))
            np.testing.assert_allclose(np.ravel(row["predicted"]), [expected[int(sample)] for sample in row["positions"]], atol=1e-5)
        winner = native.best
        selected_final = next(row for row in native_rows if row["name"] == winner.name
                              and row["partition"] == "test" and row["fold"] == "refit")
        archive = native.export(tmp_path / "checkpoint_merge.n4a")
        replay = np.asarray(nirs4all.predict(archive, x_test).predicted).ravel()
        np.testing.assert_allclose(replay, np.asarray(selected_final["predicted"]).ravel(), atol=1e-4)
    finally:
        native.close()
