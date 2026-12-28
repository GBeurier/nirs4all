"""Executable legacy-controller coverage boundaries for DAG-ML.

The scalars, configurations and validation identities below come from SDK 1.10.0
runs of the same frozen recipes on the regression fixtures. The values of the single
fold are computed with scikit-learn in float64: 1.10.0 fitted Ridge in float32.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from .test_ported_a_residual_oof_oracle import _Residual


@pytest.mark.parity
def test_fold_file_loader_imports_sample_ids_into_native_foldset(tmp_path) -> None:
    """A saved legacy fold file yields the same CV sample partition in DAG-ML."""
    import nirs4all
    from nirs4all.data.dataset import SpectroDataset


    features = np.arange(60, dtype=float).reshape(15, 4) / 20
    features[:, 1] = np.sin(features[:, 1])
    target = 1 + features[:, 0] * 2 + features[:, 1] * 3
    dataset = SpectroDataset("nonpositional_fold_ids")
    headers = [str(column) for column in range(4)]
    dataset.add_samples(features[:3], {"partition": "test"}, feature_names=headers)
    dataset.add_samples(features[3:], {"partition": "train"}, feature_names=headers)
    dataset.add_targets(target.reshape(-1, 1))
    train_ids = list(map(int, dataset.index_column("sample", {"partition": "train"})))
    assert train_ids[0] == 3  # file IDs are absolute, not offsets into the train matrix
    fold_file = tmp_path / "folds.json"
    fold_file.write_text(json.dumps([
        {"train": train_ids[:6], "val": train_ids[6:]},
        {"train": train_ids[6:], "val": train_ids[:6]},
    ]), encoding="utf-8")
    pipeline = [{"split": str(fold_file)}, {"model": Ridge(alpha=1.0)}]

    historical_cv = 1.6479751878740871
    assert np.isfinite(historical_cv)

    native = nirs4all.run(
        pipeline, dataset, refit=False,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert native.cv_best_score == pytest.approx(historical_cv, abs=1e-6)
    native.close()


@pytest.mark.parametrize("omit_train_rows", [False, True])
@pytest.mark.parity
def test_single_fold_file_is_a_validation_holdout(tmp_path, omit_train_rows: bool) -> None:
    """A single file fold holds validation rows out, even when it omits train rows."""
    import nirs4all
    from nirs4all.data.dataset import SpectroDataset


    features = np.arange(60, dtype=float).reshape(15, 4) / 20
    features[:, 1] = np.sin(features[:, 1])
    target = 1 + features[:, 0] * 2 + features[:, 1] * 3
    dataset = SpectroDataset("single_fold_holdout")
    dataset.add_samples(features, {"partition": "train"}, feature_names=[str(column) for column in range(4)])
    dataset.add_targets(target.reshape(-1, 1))
    sample_ids = list(map(int, dataset.index_column("sample", {"partition": "train"})))
    train_ids = sample_ids[:8] if omit_train_rows else sample_ids[:10]
    test_ids = sample_ids[10:]
    fold_file = tmp_path / "one_fold.json"
    fold_file.write_text(json.dumps([{"train": train_ids, "val": test_ids}]), encoding="utf-8")
    pipeline = [{"split": str(fold_file)}, {"model": Ridge(alpha=1.0)}]

    historical_train_ids, historical_test_ids, historical_rmse, historical_pred = {
        False: ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14], 1.6475903871661608, [8.180870050875377, 8.67143183641107, 9.137808671126699, 9.584361782293456, 10.016242706483045]),
        True: ([0, 1, 2, 3, 4, 5, 6, 7], [10, 11, 12, 13, 14], 1.8012934245025172, [8.293118468498886, 8.804253632169777, 9.292285181390149, 9.761379348051651, 10.216457337728198]),
    }[omit_train_rows]
    assert historical_train_ids == train_ids
    assert historical_test_ids == test_ids

    native = nirs4all.run(
        pipeline, dataset, refit=False,
        workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0,
    )
    native_train = native.predictions.filter_predictions(partition="train")[0]
    native_test = native.predictions.filter_predictions(partition="val")[0]
    assert list(native_train["sample_indices"]) == train_ids
    assert list(native_test["sample_indices"]) == test_ids
    # The rows that the only fold holds out are its validation rows. The dataset has no test rows.
    assert not native.predictions.filter_predictions(partition="test")
    assert native.cv_best_score == pytest.approx(historical_rmse, abs=1e-6)
    np.testing.assert_allclose(np.asarray(native_test["y_pred"]).ravel(), np.asarray(historical_pred).ravel(), atol=1e-6)

    with pytest.raises(RuntimeError, match="its recipe has `refit: false`"):
        native.export(tmp_path / "single_fold.n4a")
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("gate", [False, 0.25])
@pytest.mark.parametrize("preprocessing", [False, True])
def test_residual_model_native_graph_fits_oof_targets_and_fuses_predictions(tmp_path, gate, preprocessing) -> None:
    """The learner fits OOF-derived residuals; DAG-ML fuses held-out predictions."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    import nirs4all
    from nirs4all.operators.models.residual import ResidualModel

    from ._datasets import dataset_path

    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        *([StandardScaler()] if preprocessing else []),
        {"model": ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(alpha=1.0), gate=gate)},
    ]
    native = nirs4all.run(
        pipeline, dataset_path("regression"), refit=True,
        workspace_path=tmp_path / f"native-residual-{gate}-{preprocessing}", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.cv_best_score)
    assert np.isfinite(native.best_rmse)
    from nirs4all.data import DatasetConfigs

    archive = native.export(tmp_path / f"residual_{gate}_{preprocessing}.n4a")
    fresh = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    replay = nirs4all.predict(archive, fresh.x({"partition": "test"}, layout="2d"))
    x, y = np.asarray(fresh.x({"partition": "train"}, layout="2d")), np.ravel(fresh.y({"partition": "train"}))
    scaled = [StandardScaler()] if preprocessing else []
    by_hand = _Residual(x, y, lambda: make_pipeline(*scaled, PLSRegression(n_components=2)), lambda: make_pipeline(*scaled, Ridge(alpha=1.0)), gate or 1.0)
    oof = by_hand.cross_validate(list(KFold(2, shuffle=True, random_state=1).split(x)))
    assert native.cv_best_score == pytest.approx(np.sqrt(np.mean((oof - y) ** 2)), rel=1e-8)
    expected = by_hand.predict(np.arange(len(y)), np.asarray(fresh.x({"partition": "test"}, layout="2d")))
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected, rtol=1e-8)
    replay_rmse = np.sqrt(np.mean((np.asarray(fresh.y({"partition": "test"})).ravel() - np.asarray(replay.y_pred).ravel()) ** 2))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-5)
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("preprocessing", [False, True])
def test_residual_auto_gate_calibrates_on_nested_oof_and_replays(tmp_path, preprocessing) -> None:
    """The automatic gate comes from nested learner OOF and survives refit/export."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    import nirs4all
    from nirs4all.data import DatasetConfigs
    from nirs4all.operators.models.residual import ResidualModel

    from ._datasets import dataset_path

    pipeline = [KFold(2, shuffle=True, random_state=1), *([StandardScaler()] if preprocessing else []), {
        "model": ResidualModel(base=PLSRegression(n_components=2), learner=Ridge(), gate="auto"),
    }]
    native = nirs4all.run(
        pipeline, dataset_path("regression"), refit=True,
        workspace_path=tmp_path / "native-auto", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert np.isfinite(native.cv_best_score)
    assert np.isfinite(native.best_rmse)
    archive = native.export(tmp_path / "residual_auto.n4a")
    fresh = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    replay = nirs4all.predict(archive, fresh.x({"partition": "test"}, layout="2d"))
    x, y = np.asarray(fresh.x({"partition": "train"}, layout="2d")), np.ravel(fresh.y({"partition": "train"}))
    scaled = [StandardScaler()] if preprocessing else []
    by_hand = _Residual(x, y, lambda: make_pipeline(*scaled, PLSRegression(n_components=2)), lambda: make_pipeline(*scaled, Ridge()), "auto")
    oof = by_hand.cross_validate(list(KFold(2, shuffle=True, random_state=1).split(x)))
    assert native.cv_best_score == pytest.approx(np.sqrt(np.mean((oof - y) ** 2)), rel=1e-8)
    expected = by_hand.predict(np.arange(len(y)), np.asarray(fresh.x({"partition": "test"}, layout="2d")))
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected, rtol=1e-8)
    replay_rmse = np.sqrt(np.mean((np.asarray(fresh.y({"partition": "test"})).ravel() - np.asarray(replay.y_pred).ravel()) ** 2))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-5)
    native.close()


@pytest.mark.parity
@pytest.mark.parametrize("syntax", ["keyword", "operator"])
def test_residual_nested_operator_choices_select_cv_winner_and_replay(tmp_path, syntax) -> None:
    """Legacy's base × learner choices run as independent native residual graphs."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import ElasticNet
    from sklearn.model_selection import KFold

    import nirs4all
    from nirs4all.data import DatasetConfigs
    from nirs4all.operators.models.residual import ResidualModel

    from ._datasets import dataset_path


    base = {"_or_": [PLSRegression(n_components=2), Ridge(alpha=0.5)]}
    learner = {"_or_": [Ridge(alpha=1.0), ElasticNet(alpha=0.1)]}
    residual = (
        {"residual": {"base": base, "learner": learner, "gate": False}}
        if syntax == "keyword"
        else {"model": ResidualModel(base=base, learner=learner, gate=False)}
    )
    pipeline = [KFold(2, shuffle=True, random_state=1), residual]
    native = nirs4all.run(
        pipeline, dataset_path("regression"), name="choices", refit=True,
        workspace_path=tmp_path / "native-choices", save_artifacts=False, save_charts=False, verbose=0,
    )
    names = {f"Residual_{base}+{learner}" for base in ("PLSRegression", "Ridge") for learner in ("Ridge", "ElasticNet")}
    scores = {row["model_name"]: row["val_score"] for row in native.filter(partition="val", fold_id="avg") if row["model_name"] in names}
    assert scores.keys() == names
    assert native.cv_best_score == min(scores.values())
    assert native.final["model_name"] == native.cv_best["model_name"] == min(scores, key=scores.__getitem__)
    archive = native.export(tmp_path / "residual_choices.n4a")
    fresh = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    replay = nirs4all.predict(archive, fresh.x({"partition": "test"}, layout="2d"))
    replay_rmse = np.sqrt(np.mean((np.asarray(fresh.y({"partition": "test"})).ravel() - np.asarray(replay.y_pred).ravel()) ** 2))
    assert replay_rmse == pytest.approx(native.best_rmse, abs=1e-5)
    native.close()
