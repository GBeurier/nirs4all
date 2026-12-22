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
from nirs4all.operators.transforms.scalers import StandardNormalVariate
from tests import _legacy_oracle


def test_plain_dag_preprocessing_uses_concatenated_unequal_sources():
    rng = np.random.default_rng(142)
    left = rng.normal(size=(48, 7)) + 10
    right = rng.normal(size=(48, 3)) * 4 - 5
    target = left[:, 0] - right[:, 0] + rng.normal(size=48) * 0.1
    dataset = SpectroDataset("unequal-source-fusion")
    dataset.add_samples([left[:36], right[:36]], {"partition": "train"})
    dataset.add_samples([left[36:], right[36:]], {"partition": "test"})
    dataset.add_targets(target)
    result = nirs4all.run([StandardNormalVariate(), KFold(3), {"model": Ridge(0.2)}], dataset,
                         engine="dag-ml", refit=True, verbose=0, save_artifacts=False, save_charts=False)
    # Compare the same stored float32 inputs/targets as the native callbacks.
    fused = dataset.x({}, layout="2d", concat_source=True)
    stored_target = dataset.y({}).ravel()
    reference = make_pipeline(StandardNormalVariate(), Ridge(0.2)).fit(fused[:36], stored_target[:36])
    expected = root_mean_squared_error(stored_target[36:], reference.predict(fused[36:]))
    np.testing.assert_allclose(result.best_rmse, expected, rtol=1e-6, atol=1e-7)
    separately_normalized = np.hstack([StandardNormalVariate().fit_transform(fused[:, :7]), StandardNormalVariate().fit_transform(fused[:, 7:])])
    per_source = Ridge(0.2).fit(separately_normalized[:36], stored_target[:36])
    different = root_mean_squared_error(stored_target[36:], per_source.predict(separately_normalized[36:]))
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
        [StandardNormalVariate(), {"merge": {"sources": "concat"}}, KFold(3),
         {"model": RandomForestRegressor(**model_params)}],
        dataset, engine="dag-ml", refit=True, verbose=0, save_artifacts=False, save_charts=False,
    )
    stored = dataset.x({}, layout="2d", concat_source=True)
    stored_target = dataset.y({}).ravel()
    transformed = np.hstack([
        StandardNormalVariate().fit_transform(stored[:, :7]),
        StandardNormalVariate().fit_transform(stored[:, 7:]),
    ])
    reference = RandomForestRegressor(**model_params).fit(transformed[:36], stored_target[:36])
    expected = root_mean_squared_error(stored_target[36:], reference.predict(transformed[36:]))
    np.testing.assert_allclose(result.best_rmse, expected, rtol=1e-6, atol=1e-7)
    duplicated = np.hstack([transformed, transformed[:, 7:]])
    historical = RandomForestRegressor(**model_params).fit(duplicated[:36], stored_target[:36])
    wrong = root_mean_squared_error(stored_target[36:], historical.predict(duplicated[36:]))
    assert abs(expected - wrong) > 0.001, "witness must detect the duplicated-source layout"


def test_distinct_source_concat_lowering_assembles_three_sources_once(tmp_path):
    """New distinct-source runs use three blocks; old fitted layouts remain replayable."""
    import joblib
    from sklearn.base import clone

    from nirs4all.pipeline.dagml.methods_operands import bind_branch_transform
    from nirs4all.pipeline.dagml.node_runner import _SourceConcatEstimator
    from nirs4all.pipeline.dagml.run_paths import _source_preprocessing_metadata

    rng = np.random.default_rng(1192)
    blocks = [rng.normal(size=(48, width)).astype(np.float32) + index * 4 for index, width in enumerate((7, 5, 6))]
    target = blocks[0][:, 0] - 3 * blocks[1][:, 1] + 2 * blocks[2][:, 2]
    source_steps = {"source_2": [FirstDerivative()], "source_0": [StandardNormalVariate()], "source_1": [roles.MSC()]}
    names = ["source_0", "source_1", "source_2"]
    metadata = _source_preprocessing_metadata(source_steps, {"source_order": names, "source_ids": ["src0", "src1", "src2"]})
    assert [source["source_name"] for source in metadata["sources"]] == names
    assert [source["source_index"] for source in metadata["sources"]] == [0, 1, 2]
    templates = [[bind_branch_transform(step) for step in source_steps[name]] for name in names]
    train, test = [block[:36] for block in blocks], [block[36:] for block in blocks]
    fitted = _SourceConcatEstimator(Ridge(5.0), templates,
                                    preserve_legacy_sources_after_merge=metadata["preserve_legacy_sources_after_merge"]).fit(train, target[:36])
    transforms = [clone(source_steps[name][0]).fit(block) for name, block in zip(names, train, strict=True)]
    processed_train = [transform.transform(block) for transform, block in zip(transforms, train, strict=True)]
    processed_test = [transform.transform(block) for transform, block in zip(transforms, test, strict=True)]
    expected_train, expected_test = np.hstack(processed_train), np.hstack(processed_test)
    assert fitted._model.n_features_in_ == expected_train.shape[1] == sum(block.shape[1] for block in processed_train)
    reference = Ridge(5.0).fit(expected_train, target[:36])
    np.testing.assert_allclose(fitted.predict(test), reference.predict(expected_test), rtol=1e-6, atol=1e-7)

    # Preserve the declared historical layout rather than silently reinterpreting
    # already fitted model coefficients with a different feature matrix.
    historical = _SourceConcatEstimator(Ridge(5.0), templates, preserve_legacy_sources_after_merge=True).fit(train, target[:36])
    duplicated_train = np.hstack([expected_train, *processed_train[1:]])
    duplicated_test = np.hstack([expected_test, *processed_test[1:]])
    assert historical._model.n_features_in_ == duplicated_train.shape[1] > expected_train.shape[1]
    old_reference = Ridge(5.0).fit(duplicated_train, target[:36])
    archive = tmp_path / "historical-source-layout.joblib"
    joblib.dump(historical, archive)
    restored = joblib.load(archive)
    np.testing.assert_allclose(restored.predict(test), old_reference.predict(duplicated_test), rtol=1e-6, atol=1e-7)
    assert np.max(np.abs(fitted.predict(test) - restored.predict(test))) > 0.01, "witness must expose duplicated-source predictions"


@pytest.mark.parametrize("shared_prefix", [True, False])
def test_distinct_source_final_captures_upstream_prefix_and_cold_replay(tmp_path, shared_prefix):
    """Fit the prefix within each training source and replay all three inputs cold."""
    from nirs4all_core import open_workspace
    from sklearn.base import clone
    from sklearn.preprocessing import MinMaxScaler

    from nirs4all.pipeline.dagml.host_container import BUNDLE_MANIFEST_MEMBER, open_n4a_source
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
    operators = [StandardNormalVariate(), roles.MSC(), FirstDerivative()]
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
    with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=workspace, save_charts=False, verbose=0) as result:
        assert result.execution_engine == "dag-ml"
        (final,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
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
    with open_n4a_source(archive) as source:
        manifest = source.require_host().read_json(BUNDLE_MANIFEST_MEMBER)
    assert manifest["dagml_artifact_id"] == "artifact:model:source_concat:nirs4all:refit:variant:base"

    ids = [f"sample-{i}" for i in range(47, 35, -1)]
    np.savez(tmp_path / "inputs.npz", X=np.hstack([block[36:][::-1] for block in blocks]), ids=np.asarray(ids), expected=oracle[::-1])
    script = r"""
import pathlib, sys
import numpy as np
import nirs4all
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler
from n4m.roles import FirstDerivative, MSC
from nirs4all.operators.transforms import StandardNormalVariate
from nirs4all.workspace.store import WorkspaceStore

workspace = pathlib.Path(sys.argv[1]).resolve()
def audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = pathlib.Path(args[0]).resolve()
        assert path != workspace and workspace not in path.parents, "Cold replay opened its training workspace"

def refuse(*args, **kwargs):
    raise AssertionError("Cold replay attempted fit or workspace construction")

sys.addaudithook(audit)
WorkspaceStore.__init__ = refuse
for cls in (Ridge, MinMaxScaler, StandardNormalVariate, MSC, FirstDerivative):
    cls.fit = refuse

with np.load(sys.argv[3]) as values:
    ids = values["ids"].tolist()
    result = nirs4all.predict(sys.argv[2], values["X"], sample_ids=ids)
    assert list(result.sample_ids) == ids
    assert result.metadata["training_performed"] is False
    np.testing.assert_allclose(np.ravel(result.y_pred), values["expected"], rtol=1e-5, atol=1e-8)
"""
    completed = run_cold_replay(script, [str(workspace), str(archive), str(tmp_path / "inputs.npz")], tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_historical_source_concat_requires_its_raw_input_closure(tmp_path):
    """A later source merge cannot qualify a flat historical preprocessing list."""
    from unittest.mock import patch

    import pytest

    from nirs4all.pipeline.analysis.topology import require_legacy_raw_input_closure
    from nirs4all.pipeline.bundle import BundleLoader

    steps = [{"branch": {"by_source": True, "steps": {"source_0": [StandardNormalVariate()], "source_1": [roles.MSC()]}}},
             {"merge": "concat"}, {"model": Ridge()}]
    with pytest.raises(NotImplementedError, match="source-local raw-input dependency closure was not captured"):
        require_legacy_raw_input_closure(steps, 3, {"branch_id": None})
    # An explicitly selected model within a source precedes the merged input.
    require_legacy_raw_input_closure(steps, 1, {"branch_path": [0], "branch_id": 0})

    rng = np.random.default_rng(2217)
    left = rng.normal(size=(24, 5)).astype(np.float32) + 5
    right = rng.normal(size=(24, 3)).astype(np.float32) - 4
    dataset = SpectroDataset("historical-source-snv")
    dataset.add_samples([left[:18], right[:18]], {"partition": "train"})
    dataset.add_samples([left[18:], right[18:]], {"partition": "test"})
    dataset.add_targets(left[:, 0] - right[:, 0])
    # Reproduce an old producer without graph capture. Its actual training,
    # fitted objects and predictions are untouched; only capture/admission is
    # bypassed while constructing the deliberately incomplete historical file.
    with patch("tests._legacy_fitted.prepare_sequential_fitted_capture", return_value=False):
        result = _legacy_oracle.run(
            [KFold(2), {"branch": {"by_source": True, "steps": [StandardNormalVariate()]}}, {"merge": "concat"}, {"model": Ridge(.2)}],
            dataset, engine="legacy", workspace_path=tmp_path / "historical", save_charts=False, verbose=0,
        )
    final = next(row for row in result.predictions.iter_entries()
                 if row["partition"] == "test" and str(row["fold_id"]) == "final")
    raw = np.hstack([left[18:], right[18:]])
    with patch("nirs4all.pipeline.analysis.topology.require_legacy_raw_input_closure"):
        archive = result.export(tmp_path / "historical-partial.n4a", source=final)
        with BundleLoader(archive) as loader:
            wrong = np.asarray(loader.predict(raw)).ravel()
    result.close()
    assert np.isfinite(wrong).all()
    assert np.max(np.abs(wrong - np.asarray(final["y_pred"]).ravel())) > 0.01, "historical flat SNV must be observably wrong"
    with patch("nirs4all.pipeline.bundle.loader.load_host_joblib", side_effect=AssertionError("deserialized partial fitted state")) as load:
        with pytest.raises(NotImplementedError, match="source-local raw-input dependency closure was not captured"):
            BundleLoader(archive)
        assert load.call_count == 0


def test_source_concat_before_model_branches_refuses_partial_cv_and_final(tmp_path):
    """A selected nested model still depends on its outer source-local prefix."""
    from unittest.mock import patch

    import pytest

    from nirs4all.pipeline.bundle import BundleLoader

    rng = np.random.default_rng(4217)
    left = rng.normal(size=(32, 5)).astype(np.float32) + 5
    right = rng.normal(size=(32, 3)).astype(np.float32) - 4
    dataset = SpectroDataset("source-concat-before-model-branches")
    dataset.add_samples([left[:24], right[:24]], {"partition": "train"})
    dataset.add_samples([left[24:], right[24:]], {"partition": "test"})
    dataset.add_targets(2 * left[:, 0] - right[:, 0])
    steps = [KFold(2), {"branch": {"by_source": True, "steps": {
        "source_0": [StandardNormalVariate()], "source_1": [roles.MSC()],
    }}}, {"merge": "concat"}, {"branch": [[Ridge(.2)], [Ridge(3.0)]]}]
    with _legacy_oracle.run(steps, dataset, engine="legacy", workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        selected = [row for row in result.predictions.iter_entries()
                    if row["partition"] == "test" and str(row["fold_id"]) in {"0", "final"}]
        assert {(row["branch_id"], str(row["fold_id"])) for row in selected} == {(0, "0"), (1, "0"), (0, "final"), (1, "final")}
        assert len(selected) == 4
        for index, row in enumerate(selected):
            output = tmp_path / f"selected-{index}.n4a"
            output.write_bytes(b"previous valid destination")
            with patch("nirs4all.pipeline.bundle.loader.load_host_joblib", side_effect=AssertionError("loaded partial state")) as load:
                with pytest.raises(NotImplementedError, match="source-local raw-input dependency closure was not captured"):
                    result.export(output, source=row)
                assert load.call_count == 0
            assert output.read_bytes() == b"previous valid destination"
        # Reconstruct the prior archive, bypassing admission alone. The new
        # reader must refuse its missing outer closure before deserializing.
        with patch("nirs4all.pipeline.analysis.topology.require_legacy_raw_input_closure"):
            archive = result.export(tmp_path / "historical-nested-partial.n4a", source=selected[0])
        with patch("nirs4all.pipeline.bundle.loader.load_host_joblib", side_effect=AssertionError("loaded partial state")) as load:
            with pytest.raises(NotImplementedError, match="source-local raw-input dependency closure was not captured"):
                BundleLoader(archive)
            assert load.call_count == 0
