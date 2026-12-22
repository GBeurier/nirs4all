"""Independent residual checkpoints and unsupported downstream dependency."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.pipeline.dagml.rt import RtError


@pytest.mark.parity
def test_native_residual_checkpoint_is_independent_of_preceding_meta(tmp_path) -> None:
    rng = np.random.default_rng(44)
    features = rng.normal(size=(24, 5))
    targets = features[:, 0] * 2 + features[:, 1] + rng.normal(scale=0.1, size=24)
    snapshots = []
    for alpha in (0.1, 100.0):
        pipeline = [
            KFold(2, shuffle=True, random_state=1),
            Ridge(),
            {"model": MetaModel(model=Ridge(alpha=alpha))},
            {"model": ResidualModel(base=Ridge(), learner=Ridge(), gate=False)},
        ]
        with nirs4all.run(
            pipeline, (features, targets), engine="dag-ml", refit=False,
            workspace_path=tmp_path / f"native_{alpha}", save_artifacts=False,
            save_charts=False, verbose=0,
        ) as result:
            assert len(result.runs) == 3
            _, meta, residual = result.runs
            meta_row, = meta.predictions.filter_predictions(partition="val", fold_id="avg", load_arrays=True)
            residual_row, = residual.predictions.filter_predictions(partition="val", fold_id="avg", load_arrays=True)
            ids = residual_row["sample_indices"]
            assert len(ids) == len(features) and set(ids) == set(range(len(features)))
            meta_ids = meta_row["sample_indices"]
            assert len(meta_ids) == len(ids) and set(meta_ids) == set(ids)
            residual_points = np.asarray(residual_row["y_pred"])
            meta_points = np.asarray(meta_row["y_pred"])
            assert residual_points.shape == meta_points.shape == targets.shape
            assert np.isfinite(residual_points).all() and np.isfinite(meta_points).all()
            assert np.isfinite(residual_row["val_score"])
            recipe = next(iter(residual.per_dataset.values()))["residual_replay"]
            producers = {recipe["base_producer_node"], recipe["learner_producer_node"]}
            components = {}
            for frame in residual._dagml_node_results:
                for block in frame.get("result", frame).get("predictions", []):
                    producer, fold = block["producer_node"], block.get("fold_id")
                    if producer not in producers or block["partition"] != "validation" or fold not in {"fold0", "fold1"}:
                        continue
                    assert (producer, fold) not in components
                    points = np.asarray(block["values"])
                    assert points.size == len(block["sample_ids"]) and points.size > 0
                    assert np.isfinite(points).all()
                    components[producer, fold] = block["sample_ids"], points.copy()
            assert set(components) == {(producer, fold) for producer in producers for fold in ("fold0", "fold1")}
            snapshots.append((ids, residual_row["val_score"], residual_points.copy(), meta_points.copy(), components, meta_ids))

    left, right = snapshots
    assert left[0] == right[0]
    assert left[1] == pytest.approx(right[1], abs=1e-12)
    np.testing.assert_allclose(left[2], right[2], atol=1e-12, rtol=0)
    assert left[5] == right[5]
    assert not np.allclose(left[3], right[3])
    assert left[4].keys() == right[4].keys()
    for key, (sample_ids, points) in left[4].items():
        other_ids, other_points = right[4][key]
        assert sample_ids == other_ids
        np.testing.assert_allclose(points, other_points, atol=1e-12, rtol=0)


@pytest.mark.parity
def test_native_residual_source_dependency_is_refused(tmp_path) -> None:
    """A downstream named MetaModel cannot use a nonterminal residual checkpoint."""
    rng = np.random.default_rng(44)
    features = rng.normal(size=(32, 5))
    targets = features[:, 0] * 2 + features[:, 1] + rng.normal(scale=0.1, size=32)
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        Ridge(),
        {"model": ResidualModel(base=Ridge(), learner=Ridge(), gate=False)},
        {"model": MetaModel(model=Ridge(), source_models=["Residual_Ridge+Ridge"], name="second")},
    ]
    with pytest.raises(RtError, match="residual model requires one terminal residual step") as rejected:
        nirs4all.run(
            pipeline, (features, targets), engine="dag-ml", refit=False,
            workspace_path=tmp_path / "native", save_artifacts=False,
            save_charts=False, verbose=0,
        )
    assert (rejected.value.verb, rejected.value.cause) == ("run", "unsupported_shape")


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("residual_keyword", [False, True])
def test_sequential_meta_then_residual_runs_with_native_nested_oof(tmp_path, monkeypatch, mechanism: str, residual_keyword: bool) -> None:
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")

    rng = np.random.default_rng(44)
    features = rng.normal(size=(24, 5))
    targets = features[:, 0] * 2 + features[:, 1] + rng.normal(scale=0.1, size=24)
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        Ridge(),
        {"model": MetaModel(model=Ridge())},
        {"residual" if residual_keyword else "model": ResidualModel(base=Ridge(), learner=Ridge(), gate=False)},
    ]
    native = nirs4all.run(
        pipeline, (features, targets), engine="dag-ml", refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    assert len(native.runs) == 3
    assert all(np.isfinite(checkpoint.cv_best_score) for checkpoint in native.runs)
    assert np.isfinite(native.cv_best_score)
    assert np.all(np.isfinite(nirs4all.predict(native.export(tmp_path / "meta_residual.n4a"), features).y_pred))
    native.close()
