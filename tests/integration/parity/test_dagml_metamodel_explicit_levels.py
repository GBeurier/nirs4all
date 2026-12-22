"""Explicit MetaModel levels and raised depth limits on the native path."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.config import DatasetConfigs
from nirs4all.operators.models.meta import MetaModel, StackingConfig, StackingLevel
from nirs4all.pipeline.dagml.detect import _detect_named_multi_level_metamodel
from nirs4all.pipeline.dagml.native_results import read_native_results

from ._datasets import dataset_path


def _pipeline(second_limit: int = 4) -> list:
    return [
        KFold(2, shuffle=True, random_state=42),
        Ridge(),
        {"model": MetaModel(Ridge(), source_models=["Ridge"], name="first",
                            stacking_config=StackingConfig(level=StackingLevel.LEVEL_1, max_level=4))},
        {"model": MetaModel(Ridge(), source_models=["first"], name="second",
                            stacking_config=StackingConfig(level=StackingLevel.LEVEL_2, max_level=second_limit))},
    ]


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_explicit_levels_with_raised_depth_limit_run_and_replay(tmp_path, monkeypatch, mechanism):
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")

    pipeline = _pipeline()
    assert _detect_named_multi_level_metamodel(pipeline) is not None
    assert _detect_named_multi_level_metamodel(_pipeline(second_limit=1)) is None
    path = dataset_path("regression")
    native = nirs4all.run(pipeline, path, engine="dag-ml", allow_fallback=False, refit=True,
                          workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert np.isfinite(native.cv_best_score)
        producers = {report["producer_node"] for report in native._dagml_score_set["reports"]}
        assert {"merge:stack", "merge:stack.level2"} <= producers

        final = [row for row in native.predictions._buffer
                 if row.get("partition") == "test" and row.get("fold_id") == "final"]
        assert len(final) == 1
        archive = native.export(tmp_path / "explicit_levels.n4a")
        dataset = DatasetConfigs(path).get_dataset_at(0)
        x_test = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        np.testing.assert_allclose(replay, np.asarray(final[0]["y_pred"]).ravel(), rtol=1e-5, atol=3e-4)
    finally:
        native.close()


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_four_automatic_meta_levels_with_raised_limit_replay(tmp_path, monkeypatch, mechanism):
    """A fourth legacy-valid stacking level retains its full native replay chain."""
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")

    features, targets = make_regression(n_samples=36, n_features=6, noise=0.1, random_state=3)
    pipeline = [KFold(2, shuffle=True, random_state=3), Ridge()]
    previous = "Ridge"
    for level in range(1, 5):
        name = f"meta{level}"
        pipeline.append({"model": MetaModel(Ridge(), source_models=[previous], name=name,
                                      stacking_config=StackingConfig(max_level=4))})
        previous = name

    assert _detect_named_multi_level_metamodel(pipeline) is not None
    native = nirs4all.run(pipeline, (features, targets), engine="dag-ml", allow_fallback=False,
                          refit=True, workspace_path=tmp_path / "native", save_artifacts=True,
                          save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert np.isfinite(native.cv_best_score)
        stages = read_native_results(native._dagml_results_dir)["manifest"]["stacking_replay"]["stages"]
        assert len(stages) == 4
        archive = native.export(tmp_path / "four_levels.n4a")
        replay = np.asarray(nirs4all.predict(archive, features[:5]).y_pred).ravel()
        assert replay.shape == (5,)
        assert np.all(np.isfinite(replay))
    finally:
        native.close()


@pytest.mark.parity
def test_ten_levels_need_more_rows_for_native_nested_oof(tmp_path, monkeypatch):
    """Legacy scores a deep chain using validation labels that native OOF excludes."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    features, targets = make_regression(n_samples=20, n_features=4, noise=0.1, random_state=9)
    pipeline = [KFold(2, shuffle=True, random_state=9), Ridge()]
    previous = "Ridge"
    for level in range(1, 11):
        name = f"meta{level}"
        pipeline.append({"model": MetaModel(Ridge(), source_models=[previous], name=name,
                                      stacking_config=StackingConfig(max_level=10))})
        previous = name

    assert _detect_named_multi_level_metamodel(pipeline) is not None
    fixture = Path(__file__).with_name("fixtures") / "legacy-ten-level-fold0.json"
    historical = json.loads(fixture.read_text(encoding="utf-8"))
    assert set(historical["validation_models"]) >= {f"meta{level}" for level in range(1, 11)}
    before, after = (scope["rows"] for scope in historical["scopes"])
    validation_rows = next(KFold(2, shuffle=True, random_state=9).split(features))[1]
    for rows in (before, after):
        for row in rows.values():
            assert row["sample_indices"] == validation_rows.tolist()
            assert np.asarray(row["y_pred"]).shape == validation_rows.shape
            assert np.isfinite(row["y_pred"]).all()
    # The historical run perturbed one outer validation target by +1000.
    # Its base predictions stayed fixed and the fitted meta predictions moved.
    np.testing.assert_allclose(after["Ridge"]["y_pred"], before["Ridge"]["y_pred"], rtol=0, atol=0)
    assert np.max(np.abs(np.asarray(after["meta1"]["y_pred"]) - before["meta1"]["y_pred"])) > 1

    with pytest.raises(Exception, match=r"KFold n_splits=2 exceeds sample count 1"):
        nirs4all.run(pipeline, (features, targets), engine="dag-ml", allow_fallback=False,
                     refit=False, workspace_path=tmp_path / "native", save_artifacts=False,
                     save_charts=False, verbose=0)
