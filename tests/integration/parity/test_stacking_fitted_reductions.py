"""Public archive replay of a weighted stacking reduction fitted by DAG-ML."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

import nirs4all
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.meta import StackingConfig
from nirs4all.operators.models.meta import TestAggregation as FoldAggregation
from nirs4all.operators.models.selection import TopKByMetricSelector
from nirs4all.pipeline.dagml.native_results import read_native_results

from ..pipeline._cold_replay import run_cold_replay


def test_cold_weighted_stacking_uses_refit_members_and_weights(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    monkeypatch.delenv("N4A_NATIVE_RESULTS", raising=False)
    x, y = make_regression(n_samples=48, n_features=6, noise=0.1, random_state=42)
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    splits = KFold(3, shuffle=True, random_state=42)
    alphas = (1, 100, 10000, 10)
    pipeline = [
        splits,
        {"branch": [[{"model": Ridge(alpha=alpha)} for alpha in alphas[:3]], [{"model": Ridge(alpha=alphas[3])}]]},
        {"merge": {"predictions": [
            {"branch": 0, "select": {"top_k": 2}, "aggregate": "weighted_mean", "metric": "rmse"},
            {"branch": 1},
        ]}},
        {"model": Ridge(alpha=0.1)},
    ]

    # Calculate outer OOFs, candidate ranking, inverse-error weights and full
    # refits independently. No SDK reports or fitted objects enter this oracle.
    train_x, train_y = x.astype(float), y.astype(float)
    oof = np.empty((len(x), len(alphas)))
    fold_rmse = np.empty((splits.n_splits, len(alphas)))
    for fold, (train, validation) in enumerate(splits.split(x)):
        for column, alpha in enumerate(alphas):
            oof[validation, column] = Ridge(alpha=alpha).fit(train_x[train], train_y[train]).predict(train_x[validation])
        fold_rmse[fold] = np.sqrt(np.mean((oof[validation] - train_y[validation, None]) ** 2, axis=0))
    rmse = fold_rmse.mean(axis=0)
    members = np.argsort(rmse[:3])[:2]
    assert members.tolist() == [0, 1]
    weights = 1 / (rmse[members] + 1e-10)
    assert weights[0] > 4 * weights[1]
    meta = Ridge(alpha=0.1).fit(np.column_stack([oof[:, 3], np.average(oof[:, members], axis=1, weights=weights)]), train_y)

    rng = np.random.default_rng(2026)
    replay_x = rng.normal(size=(16, x.shape[1])).astype(np.float32)[rng.permutation(16)]
    base = np.column_stack([Ridge(alpha=alpha).fit(train_x, train_y).predict(replay_x.astype(float)) for alpha in alphas])
    expected = meta.predict(np.column_stack([base[:, 3], np.average(base[:, members], axis=1, weights=weights)]))
    # These valid-looking reporting metrics would pick member 2 and assign it
    # almost all of the weight if the writer reconstructed the reduction.
    misleading_rmse = [10000.0, 100.0, 0.01]
    misleading_members = np.argsort(misleading_rmse)[:2]
    misleading_weights = 1 / (np.asarray(misleading_rmse)[misleading_members] + 1e-10)
    reconstructed = meta.predict(np.column_stack([base[:, 3], np.average(base[:, misleading_members], axis=1, weights=misleading_weights)]))
    assert np.max(np.abs(reconstructed - expected)) > 1

    with nirs4all.run(
        pipeline, (x, y), engine="dag-ml", refit=True, allow_fallback=False,
        save_artifacts=False, save_charts=False, workspace_path=tmp_path / "training", verbose=0,
    ) as result:
        assert result.execution_engine == "dag-ml"
        assert result._dagml_results_dir is None  # noqa: SLF001  # Export must materialize the archive after the score perturbation.
        meta_artifact, = [artifact for artifact in result._dagml_refit_artifacts if artifact.get("stacking_schema")]  # noqa: SLF001
        fitted_schema = meta_artifact["stacking_schema"]
        score_reports = result._dagml_score_set["reports"]  # noqa: SLF001
        outer_folds = {f"fold{fold}" for fold in range(splits.n_splits)}
        assert outer_folds <= {
            report["fold_id"] for report in score_reports
            if report["producer_node"] == "merge:stack" and report["partition"] == "validation"
            and report["level"] == "sample"
        }
        for column in range(3):
            producer = f"branch:0.node:{column}"
            reports = [
                report for report in score_reports
                if report["producer_node"] == producer and report["partition"] == "validation"
                and report["level"] == "sample"
            ]
            assert outer_folds <= {report["fold_id"] for report in reports}
            for report in reports:
                report["metrics"]["rmse"] = misleading_rmse[column]
        archive = result.export(tmp_path / "stacking.n4a")
        manifest = json.loads((result._dagml_results_dir / "manifest.json").read_text(encoding="utf-8"))  # noqa: SLF001

    np.savez(tmp_path / "replay.npz", features=replay_x, expected=expected)
    completed = run_cold_replay(
        """
import sys
import numpy as np
from sklearn.linear_model import Ridge

def no_fit(*args, **kwargs):
    raise AssertionError("Cold stacking replay tried to fit")

Ridge.fit = no_fit
with np.load(sys.argv[2]) as data:
    replay = nirs4all.predict(sys.argv[1], data["features"], engine="dag-ml")
    expected = data["expected"]
ids = replay.metadata["sample_ids"]
assert [int(sample_id.rsplit(".s", 1)[1]) for sample_id in ids] == list(range(len(expected)))
assert replay.metadata["phase"] == "PREDICT"
assert replay.metadata["training_performed"] is False
np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), expected, rtol=2e-6, atol=1e-4)
block, = [block for node in replay.metadata["node_results"] for block in node["predictions"]]
assert block["sample_ids"] != ids
assert set(block["sample_ids"]) == set(ids)
by_id = dict(zip(ids, expected, strict=True))
np.testing.assert_allclose(np.asarray(block["values"]).ravel(),
                           [by_id[sample_id] for sample_id in block["sample_ids"]],
                           rtol=2e-6, atol=1e-4)
""",
        [str(archive), str(tmp_path / "replay.npz")],
        tmp_path,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    reduction, = [item["reduction"] for item in fitted_schema if item.get("reduction")]
    assert reduction["aggregate"] == "weighted_mean"
    assert reduction["members"] == [
        {"producer_node": f"branch:0.node:{member}", "source_port": "oof", "target_names": ["y"]}
        for member in members
    ]
    np.testing.assert_allclose(reduction["weights"], weights, rtol=3e-6)
    replay_manifest = manifest["stacking_replay"]
    group, = [group for group in replay_manifest["reduction_groups"] if group.get("aggregate") == "weighted_mean"]
    assert group["key"] == "merge:stack.branch.branch_0.oof"
    assert group["target_names"] == [member["target_names"] for member in reduction["members"]]
    assert group["weights"] == reduction["weights"]
    assert [replay_manifest["base_producers"][index]["producer_node"] for index in group["members"]] == [
        member["producer_node"] for member in reduction["members"]
    ]


@pytest.mark.parametrize("aggregation", [FoldAggregation.BEST_FOLD, FoldAggregation.WEIGHTED_MEAN])
def test_second_named_meta_replays_first_meta_fold_feature_order(tmp_path: Path, monkeypatch, aggregation: FoldAggregation) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    rng = np.random.default_rng(16)
    x = rng.normal(size=(64, 5))
    y = 1.2 * x[:, 0] + 1.5 * np.sin(2 * x[:, 1]) + rng.normal(0, 0.6, size=len(x))
    pipeline = [
        KFold(3, shuffle=True, random_state=42),
        Ridge(alpha=1), KNeighborsRegressor(n_neighbors=5), DecisionTreeRegressor(max_depth=3, random_state=8),
        {"model": MetaModel(Ridge(alpha=0.1), name="first", selector=TopKByMetricSelector(k=2, metric="rmse"))},
        {"model": MetaModel(Ridge(alpha=0.2), name="second", source_models=["first"],
                            stacking_config=StackingConfig(test_aggregation=aggregation))},
    ]
    x_test = x[48:].astype(np.float32).astype(float)
    with nirs4all.run(
        pipeline, (x, y, {"train": 48}), engine="dag-ml", refit=True, allow_fallback=False,
        save_artifacts=True, save_charts=False, workspace_path=tmp_path / "training", verbose=0,
    ) as result:
        assert result.execution_engine == "dag-ml"
        persisted = read_native_results(result._dagml_results_dir)  # noqa: SLF001
        first_stage, second_stage = persisted["manifest"]["stacking_replay"]["stages"]
        artifacts = {artifact["artifact_id"]: artifact for artifact in persisted["artifacts"]}
        first = artifacts[first_stage["meta_artifact_id"]]
        second = artifacts[second_stage["meta_artifact_id"]]
        bases = {producer["producer_node"]: artifacts[producer["artifact_id"]] for producer in first_stage["base_producers"]}
        refit_order = tuple(first_stage["base_producers"][group["members"][0]]["producer_node"] for group in first_stage["reduction_groups"])
        captured_first, = [
            artifact for artifact in result._dagml_refit_artifacts  # noqa: SLF001
            if artifact["artifact_id"] == first_stage["meta_artifact_id"]
        ]
        blocks = {
            (block["producer_node"], block["partition"], block["fold_id"]): block
            for node in result._dagml_node_results for block in node.get("predictions", [])  # noqa: SLF001
            if block.get("producer_port") == "oof"
        }
        fold_order = {}
        fold_predictions = {}
        full_refit_order_predictions = {}
        fold_errors = {}
        for fold, meta in first["fold_estimators"].items():
            native_test = blocks["merge:stack", "test", fold]
            row_indices = [int(sample_id.rsplit(".s", 1)[1]) - 48 for sample_id in native_test["sample_ids"]]
            assert sorted(row_indices) == list(range(len(x_test)))
            native_values = np.asarray(native_test["values"]).ravel()
            base = {node: artifact["fold_estimators"][fold].predict(x_test).ravel() for node, artifact in bases.items()}
            # Recover the exact two input columns from real FIT_CV test
            # outputs. No captured schema, archive replay or selector is used.
            possibilities = {
                order: meta.predict(np.column_stack([base[node] for node in order])).ravel()
                for order in permutations(base, 2)
            }
            order, = [order for order, values in possibilities.items()
                      if np.allclose(values[row_indices], native_values, rtol=2e-6, atol=1e-6)]
            fold_order[fold] = order
            fold_predictions[fold] = possibilities[order]
            full_refit_order_predictions[fold] = possibilities[refit_order]
            validation = blocks["merge:stack", "validation", fold]
            val_indices = [int(sample_id.rsplit(".s", 1)[1]) for sample_id in validation["sample_ids"]]
            fold_errors[fold] = np.sqrt(np.mean((y[val_indices] - np.asarray(validation["values"]).ravel()) ** 2))
        assert len(set(fold_order.values())) == 3
        assert refit_order in fold_order.values()

        selection = first["fold_selection"]
        if aggregation == FoldAggregation.BEST_FOLD:
            winner = min(fold_errors, key=fold_errors.__getitem__)
            assert selection["selected_fold"] == winner and fold_order[winner] != refit_order
            first_test = fold_predictions[winner]
            wrong_order_test = full_refit_order_predictions[winner]
        else:
            folds = list(fold_errors)
            weights = 1 / (np.asarray([fold_errors[fold] for fold in folds]) + 1e-10)
            np.testing.assert_allclose([selection["weights"][fold] for fold in folds], weights / weights.sum(), rtol=2e-6)
            first_test = np.average([fold_predictions[fold] for fold in folds], axis=0, weights=weights)
            wrong_order_test = np.average([full_refit_order_predictions[fold] for fold in folds], axis=0, weights=weights)
        expected = second["estimator"].predict(first_test.reshape(-1, 1)).ravel()
        wrong_order = second["estimator"].predict(wrong_order_test.reshape(-1, 1)).ravel()
        assert np.max(np.abs(wrong_order - expected)) > 0.05
        final_test = blocks["merge:stack.level2", "test", None]
        final_positions = [int(sample_id.rsplit(".s", 1)[1]) - 48 for sample_id in final_test["sample_ids"]]
        np.testing.assert_allclose(np.asarray(final_test["values"]).ravel(), expected[final_positions], rtol=2e-6, atol=1e-6)
        archive = result.export(tmp_path / "paired-stacking.n4a")

    permutation = [10, 5, 0, 15, 2, 9, 1, 13, 3, 12, 4, 8, 11, 6, 14, 7]
    np.savez(tmp_path / "paired-replay.npz", features=x_test[permutation], expected=expected[permutation])
    completed = run_cold_replay(
        """
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

def no_fit(*args, **kwargs):
    raise AssertionError("Cold fold-paired stacking replay tried to fit")

for learner in (Ridge, KNeighborsRegressor, DecisionTreeRegressor):
    learner.fit = no_fit
with np.load(sys.argv[2]) as data:
    replay = nirs4all.predict(sys.argv[1], data["features"], engine="dag-ml")
    np.testing.assert_allclose(np.asarray(replay.y_pred).ravel(), data["expected"], rtol=2e-6, atol=1e-6)
assert replay.metadata["phase"] == "PREDICT"
assert replay.metadata["training_performed"] is False
""",
        [str(archive), str(tmp_path / "paired-replay.npz")],
        tmp_path,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    fold_schemas = captured_first["fold_stacking_schemas"]
    fold_features = first_stage["fold_features"]
    assert fold_features.keys() == fold_schemas.keys() == fold_order.keys()
    for fold, order in fold_order.items():
        assert tuple(item["producer_node"] for item in fold_schemas[fold]) == order
        stage = fold_features[fold]
        assert all(len(group["members"]) == 1 for group in stage["reduction_groups"])
        assert tuple(stage["base_producers"][group["members"][0]]["producer_node"] for group in stage["reduction_groups"]) == order
