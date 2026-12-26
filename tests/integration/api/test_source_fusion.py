"""Unequal-source witness for the declared DAG early-fusion contract."""

import numpy as np
import pytest
from n4m import roles
from n4m.roles import FirstDerivative
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

import nirs4all
from nirs4all.data import SpectroDataset
from tests._historical_snv import HistoricalSNV


def test_plain_dag_preprocessing_reads_each_of_unequal_sources():
    rng = np.random.default_rng(142)
    left = rng.normal(size=(48, 7)) + 10
    right = rng.normal(size=(48, 3)) * 4 - 5
    target = left[:, 0] - right[:, 0] + rng.normal(size=48) * 0.1
    dataset = SpectroDataset("unequal-source-fusion")
    dataset.add_samples([left[:36], right[:36]], {"partition": "train"})
    dataset.add_samples([left[36:], right[36:]], {"partition": "test"})
    dataset.add_targets(target)
    result = nirs4all.run([roles.SNV(), KFold(3), {"model": Ridge(0.2)}], dataset,
                         refit=True, verbose=0, save_artifacts=False, save_charts=False)
    # Compare the same stored inputs/targets as the native callbacks.
    fused = dataset.x({}, layout="2d", concat_source=True)
    stored_target = dataset.y({}).ravel()
    separately_normalized = np.hstack([roles.SNV().fit_transform(fused[:, :7]), roles.SNV().fit_transform(fused[:, 7:])])
    per_source = Ridge(0.2).fit(separately_normalized[:36], stored_target[:36])
    expected = root_mean_squared_error(stored_target[36:], per_source.predict(separately_normalized[36:]))
    np.testing.assert_allclose(result.best_rmse, expected, rtol=1e-6, atol=1e-7)
    joined = make_pipeline(roles.SNV(), Ridge(0.2)).fit(fused[:36], stored_target[:36])
    different = root_mean_squared_error(stored_target[36:], joined.predict(fused[36:]))
    assert abs(expected - different) > 0.1, "witness must distinguish both scientific contracts"


def test_explicit_source_concat_uses_each_transformed_source_once():
    rng = np.random.default_rng(192)
    left = rng.normal(size=(48, 7)) + 10
    right = rng.normal(size=(48, 3)) * 4 - 5
    target = left[:, 0] - right[:, 0] + rng.normal(size=48) * 0.1
    dataset = SpectroDataset("explicit-unequal-source-concat")
    dataset.add_samples([left[:36], right[:36]], {"partition": "train"})
    dataset.add_samples([left[36:], right[36:]], {"partition": "test"})
    dataset.add_targets(target)
    model_params = {"n_estimators": 19, "max_depth": 5, "random_state": 23, "n_jobs": 1}
    result = nirs4all.run(
        [roles.SNV(), {"merge": {"sources": "concat"}}, KFold(3),
         {"model": RandomForestRegressor(**model_params)}],
        dataset, refit=True, verbose=0, save_artifacts=False, save_charts=False,
    )
    stored = dataset.x({}, layout="2d", concat_source=True)
    stored_target = dataset.y({}).ravel()
    transformed = np.hstack([
        roles.SNV().fit_transform(stored[:, :7]),
        roles.SNV().fit_transform(stored[:, 7:]),
    ])
    reference = RandomForestRegressor(**model_params).fit(transformed[:36], stored_target[:36])
    expected = root_mean_squared_error(stored_target[36:], reference.predict(transformed[36:]))
    np.testing.assert_allclose(result.best_rmse, expected, rtol=1e-6, atol=1e-7)
    duplicated = np.hstack([transformed, transformed[:, 7:]])
    historical = RandomForestRegressor(**model_params).fit(duplicated[:36], stored_target[:36])
    wrong = root_mean_squared_error(stored_target[36:], historical.predict(duplicated[36:]))
    assert abs(expected - wrong) > 0.001, "witness must detect the duplicated-source layout"


@pytest.mark.parametrize("shared_prefix", [True, False])
def test_distinct_source_final_captures_upstream_prefix_and_cold_replay(tmp_path, shared_prefix):
    """Fit the prefix within each training source and replay all three inputs cold."""
    from sklearn.base import clone
    from sklearn.preprocessing import MinMaxScaler

    from nirs4all.workspace import open_workspace
    from tests.integration.pipeline._cold_replay import run_cold_replay

    rng = np.random.default_rng(2219)
    widths = (7, 5, 6)
    blocks = [rng.normal(size=(48, width)).astype(np.float32) + 3 * index for index, width in enumerate(widths)]
    for block in blocks:
        block[36:] += 20
    targets = blocks[0][:, 0] - blocks[1][:, 1] + 2 * blocks[2][:, 2]
    dataset = SpectroDataset("declared-source-local-prefix")
    dataset.add_samples([block[:36] for block in blocks], {"partition": "train"})
    dataset.add_samples([block[36:] for block in blocks], {"partition": "test"})
    dataset.add_targets(targets)
    operators = [roles.SNV(), roles.MSC(), FirstDerivative()]
    prefix = MinMaxScaler(feature_range=(1, 2))
    source_steps = {f"source_{index}": [operator] if shared_prefix else [clone(prefix), operator]
                    for index, operator in enumerate(operators)}
    pipeline = [KFold(2, shuffle=True, random_state=17), {"branch": {"by_source": True, "steps": source_steps}}, {"merge": "concat"}, {"model": Ridge(5.0)}]
    if shared_prefix:
        pipeline.insert(0, prefix)
    train_blocks, test_blocks = [], []
    for operator, block in zip(operators, blocks, strict=True):
        prefix = MinMaxScaler(feature_range=(1, 2)).fit(block[:36])
        training = np.asarray(prefix.transform(block[:36]), dtype=np.float32)
        heldout = np.asarray(prefix.transform(block[36:]), dtype=np.float32)
        assert np.any(heldout > 2), "the prefix must not have fitted the holdout sentinel"
        transform = clone(operator).fit(training)
        train_blocks.append(np.asarray(transform.transform(training), dtype=np.float32))
        test_blocks.append(np.asarray(transform.transform(heldout), dtype=np.float32))
    assert tuple(block.shape[1] for block in train_blocks) == widths
    oracle = Ridge(5.0).fit(np.hstack(train_blocks), targets[:36]).predict(np.hstack(test_blocks))

    workspace = tmp_path / "workspace"
    with nirs4all.run(pipeline, dataset, workspace_path=workspace, save_charts=False, verbose=0) as result:
        (final,) = result.predictions.filter_predictions(partition="test", fold_id="final")
        np.testing.assert_array_equal(final["sample_indices"], np.arange(36, 48))
        np.testing.assert_allclose(np.ravel(final["y_pred"]), oracle, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(result.best_rmse, root_mean_squared_error(targets[36:], oracle), rtol=1e-5, atol=1e-8)
        archive = result.export(tmp_path / "final.n4a")

    with open_workspace(workspace) as stored:
        (run,) = stored.runs()
        assert run["model_retained"]
        (row,) = [r for r in stored.query_predictions(run["run_id"]) if r["partition"] == "test" and r["fold_id"] == "final"]
        assert row["score_links"]["test"]["report"]["producer_node"] == "model:source_concat"
        assert row["sample_indices"] == list(range(36, 48))
        np.testing.assert_allclose(np.ravel(row["y_pred"]), oracle, rtol=1e-5, atol=1e-8)

    ids = [f"sample-{i}" for i in range(47, 35, -1)]
    np.savez(tmp_path / "inputs.npz", X=np.hstack([block[36:][::-1] for block in blocks]), ids=np.asarray(ids), expected=oracle[::-1])
    script = r"""
import pathlib, sys
import numpy as np
import nirs4all
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler
from n4m.roles import FirstDerivative, MSC
from n4m.roles import SNV

workspace = pathlib.Path(sys.argv[1]).resolve()
def audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = pathlib.Path(args[0]).resolve()
        assert path != workspace and workspace not in path.parents, "Cold replay opened its training workspace"

def refuse(*args, **kwargs):
    raise AssertionError("Cold replay attempted a fit")

sys.addaudithook(audit)
for cls in (Ridge, MinMaxScaler, SNV, MSC, FirstDerivative):
    cls.fit = refuse

with np.load(sys.argv[3]) as values:
    ids = values["ids"].tolist()
    result = nirs4all.predict(sys.argv[2], values["X"], sample_ids=ids)
    assert list(result.sample_ids) == ids
    np.testing.assert_allclose(np.ravel(result.y_pred), values["expected"], rtol=1e-5, atol=1e-8)
"""
    completed = run_cold_replay(script, [str(workspace), str(archive), str(tmp_path / "inputs.npz")], tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
