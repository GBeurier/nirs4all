"""Scientific support and refusal contracts for fold-local preprocessing."""

from copy import deepcopy

import numpy as np
import pytest
from n4m import roles
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.augmentation.native import NativeRoleAugmenter
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.pipeline.steps.step_runner import StepRunner
from nirs4all.utils import framework
from tests import _legacy_oracle
from tests._legacy_preprocessing import FoldPreprocessing


def _dataset(sources=1):
    rng = np.random.default_rng(37)
    X = [rng.normal(size=(30, 8 + 2 * i)) for i in range(sources)]
    y = rng.normal(size=30)
    dataset = SpectroDataset("cv_contract")
    dataset.add_samples(X[0][:24] if sources == 1 else [x[:24] for x in X], {"partition": "train"})
    dataset.add_samples(X[0][24:] if sources == 1 else [x[24:] for x in X], {"partition": "test"})
    dataset.add_targets(y)
    return dataset, X, y


def _assert_cv_test_mean(result, expected, archive, *, rtol=1e-7):
    rows = result.predictions.filter_predictions(partition="test", load_arrays=True)
    (average,) = [row for row in rows if row["fold_id"] == "avg"]
    np.testing.assert_array_equal(average["sample_indices"], np.arange(24, 30))
    np.testing.assert_allclose(average["y_pred"].ravel(), expected, rtol=rtol, atol=1e-6)
    with pytest.raises(RtError, match="requires captured native artifacts") as refused:
        result.export(archive)
    assert (refused.value.verb, refused.value.cause) == ("export", "unsupported_capability")
    assert not archive.exists()


@pytest.mark.parametrize("kind", ["native", "local_native", "wrapped_native", "pipeline"])
@pytest.mark.parametrize("balanced", [False, True])
def test_mixup_refuses_before_mutating_labels_or_samples(kind, balanced):
    from n4m import roles

    operators = {
        "native": roles.Mixup(seed=3),
        "local_native": roles.LocalMixup(seed=3),
        "wrapped_native": NativeRoleAugmenter(roles.Mixup(seed=3)),
        "pipeline": make_pipeline(StandardScaler(), NativeRoleAugmenter(roles.Mixup(seed=3))),
    }
    dataset, _, _ = _dataset()
    before = deepcopy(dataset)
    config = {"transformers": [FunctionTransformer(), operators[kind]], "selection": "all", "count": 2}
    if balanced:
        config.update(balance="y", max_factor=2)
    with pytest.raises(RuntimeError, match="joint X/y mixing"):
        StepRunner(verbose=0).execute({"sample_augmentation": config}, dataset, ExecutionContext(), RuntimeContext())
    np.testing.assert_array_equal(dataset.x({}), before.x({}))
    np.testing.assert_array_equal(dataset.y({}), before.y({}))
    assert dataset._indexer.df.equals(before._indexer.df)


@pytest.mark.parametrize("method", ["mixup", "local_mixup"])
def test_catalog_mixup_uses_training_parents_for_both_spectra_and_targets(method):
    from nirs4all_io import Dataset, MultimodalDataset, TensorSource

    ids = ["a", "b", "c", "d"]
    # Duplicate spectra with different targets expose self-selection by rank.
    X = np.array([[0., 0.], [0., 0.], [1., 2.], [1., 2.]])
    y = np.arange(4, dtype=float)
    source = TensorSource(X, ids, representation_id="signal_1d", axes=["sample", "wavelength"])
    dataset = Dataset(MultimodalDataset({"spectra": source}, sample_ids=ids, y=y, partitions=["train"] * 4))
    params = {"seed": 3, "alpha": 2.0}
    if method == "local_mixup":
        params["k_neighbors"] = 1
    step = {
        "role": "augmenter", "method_id": f"augmentation.mixup.{method}", "params": params,
        "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"},
    }
    result = nirs4all.run({"steps": [step], "candidates": [{}]}, dataset.to_dict(), engine="native")
    blocks = result.record["blocks"]
    assert [b["phase"] for b in blocks] == ["FIT_CV", "FIT_CV", "REFIT"]
    for block in blocks:
        parents = block["parents"]
        assert set(parents) == set(ids) - set(block.get("validation", {}).get("sample_ids", []))
        assert len(block["sample_ids"]) == 2 * len(parents)
        for row, (parent, mix) in enumerate(zip(parents, block["mixing"], strict=True), start=len(parents)):
            assert mix["partner"] in parents
            i, j = ids.index(parent), ids.index(mix["partner"])
            if method == "local_mixup":
                assert i != j
                if block["phase"] == "REFIT":
                    np.testing.assert_array_equal(X[i], X[j])
            w = mix["primary_weight"]
            np.testing.assert_allclose(block["values"][row], w * X[i] + (1 - w) * X[j])
            assert block["targets"][row][0] == pytest.approx(w * y[i] + (1 - w) * y[j])


@pytest.mark.parametrize("engine", [None, "dag-ml"], ids=["default", "dag-ml"])
@pytest.mark.parametrize("kind", ["native", "local_native"])
def test_public_sample_augmentation_refuses_unmixed_targets(tmp_path, engine, kind):
    from n4m import roles

    operator = {
        "native": roles.Mixup(seed=3), "local_native": roles.LocalMixup(seed=3),
    }[kind]
    dataset, _, _ = _dataset()
    before = deepcopy(dataset)
    pipeline = [{"sample_augmentation": {"transformers": [FunctionTransformer(), operator], "count": 2}}, KFold(2), Ridge()]
    with pytest.raises((ValueError, RuntimeError), match="joint X/y mixing"):
        nirs4all.run(pipeline, dataset, engine=engine, workspace_path=tmp_path, refit=False, verbose=0, save_charts=False)
    np.testing.assert_array_equal(dataset.x({}), before.x({}))
    np.testing.assert_array_equal(dataset.y({}), before.y({}))
    assert dataset._indexer.df.equals(before._indexer.df)


@pytest.mark.parametrize("merge_position", ["before_selector", "after_selector"])
@pytest.mark.parametrize("refit", [False, True])
@pytest.mark.parametrize("merge", [{"merge_sources": "concat"}, {"merge": {"sources": "concat"}}], ids=["legacy-spelling", "canonical"])
def test_multisource_merge_cv_matches_independent_fold_oracle_and_replays(tmp_path, monkeypatch, merge_position, refit, merge):
    dataset, sources, y = _dataset(sources=2)
    selector = SelectKBest(f_regression, k=3)
    stages = [StandardScaler(), merge, selector] if merge_position == "before_selector" else [StandardScaler(), selector, merge]
    expected_oof = np.zeros(24)
    expected_test = []
    held_out = np.arange(24, 30)
    folds = list(KFold(3).split(sources[0][:24]))

    def fit_predict(train, evaluate):
        transformed_train, transformed_evaluate = [], []
        for source in sources:
            preprocessor = StandardScaler() if merge_position == "before_selector" else make_pipeline(StandardScaler(), SelectKBest(f_regression, k=3))
            preprocessor.fit(source[train], y[train])
            transformed_train.append(preprocessor.transform(source[train]))
            transformed_evaluate.append(preprocessor.transform(source[evaluate]))
        train_x = np.concatenate(transformed_train, axis=1)
        eval_x = np.concatenate(transformed_evaluate, axis=1)
        if merge_position == "before_selector":
            selection = SelectKBest(f_regression, k=3).fit(train_x, y[train])
            train_x, eval_x = selection.transform(train_x), selection.transform(eval_x)
        return Ridge().fit(train_x, y[train]).predict(eval_x)

    for train, val in folds:
        expected_oof[val] = fit_predict(train, val)
        expected_test.append(fit_predict(train, held_out))
    expected = fit_predict(np.arange(24), held_out) if refit else np.mean(expected_test, axis=0)

    # Count genuine fits by physical rows and source width, without counting
    # the independent fits above or depending on the scheduler's order.
    def rows(values):
        return tuple(sorted(map(tuple, np.asarray(values, dtype=np.float32))))

    fit_calls = []
    fit = StandardScaler.fit

    def capture(self, X, *args, **kwargs):
        fit_calls.append(rows(X))
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", capture)
    fit_sets = [train for train, _ in folds] + ([np.arange(24)] if refit else [])
    expected_fits = [rows(source[train]) for train in fit_sets for source in sources]
    project = tmp_path / "ws"
    with nirs4all.run(
        stages + [KFold(3), Ridge()], dataset, engine="dag-ml", workspace_path=project, save_charts=False, verbose=0, refit=refit,
    ) as result:
        validation = result.predictions.filter_predictions(partition="val", load_arrays=True)
        measured = [record for record in validation if record["fold_id"] not in ("avg", "w_avg", "final")]
        assert len(measured) == 3
        assert {str(record["fold_id"]) for record in measured} == {"0", "1", "2"}
        for record in measured:
            _, fold_ids = folds[int(record["fold_id"])]
            indices = np.asarray(record["sample_indices"])
            np.testing.assert_array_equal(np.sort(indices), fold_ids)
            np.testing.assert_allclose(record["y_pred"].ravel(), expected_oof[indices], rtol=1e-5, atol=1e-6)
        assert sorted(fit_calls) == sorted(expected_fits)
        archive = tmp_path / "sources.n4a"
        if not refit:
            # The old runner could also cold-replay the fold ensemble from
            # this archive. Native CV exposes the same measured mean and
            # explicitly refuses export when no REFIT state was captured.
            assert not any(row["fold_id"] == "final" for row in result.predictions.to_dicts(load_arrays=False))
            _assert_cv_test_mean(result, expected, archive, rtol=1e-5)
            return
        (final,) = [row for row in result.predictions.filter_predictions(partition="test", load_arrays=True) if row["fold_id"] == "final"]
        np.testing.assert_array_equal(np.sort(final["sample_indices"]), held_out)
        np.testing.assert_allclose(final["y_pred"].ravel(), expected[np.asarray(final["sample_indices"]) - 24], rtol=1e-5, atol=1e-6)
        archive = result.export(archive)
        selection = result.best

    raw = np.concatenate([source[held_out] for source in sources], axis=1)
    permutation = [3, 0, 5, 1, 4, 2]
    cold = nirs4all.predict(archive, raw[permutation], engine="dag-ml", verbose=0)
    np.testing.assert_allclose(cold.y_pred.ravel(), expected[permutation], rtol=1e-5, atol=1e-6)
    replay = nirs4all.predict(model=selection, data=raw[permutation], workspace_path=project, engine="dag-ml", trust_host_state=True, verbose=0)
    np.testing.assert_allclose(replay.y_pred.ravel(), expected[permutation], rtol=1e-5, atol=1e-6)
    assert sorted(fit_calls) == sorted(expected_fits)


def test_source_concat_applies_a_non_idempotent_prefix_once(tmp_path):
    from scipy.signal import savgol_filter

    from nirs4all.operators.transforms.nirs import SavitzkyGolay

    dataset, sources, y = _dataset(sources=2)
    sources = [np.asarray(source, dtype=np.float32) for source in sources]

    def transform(block):
        return savgol_filter(block, window_length=5, polyorder=2)

    once = np.hstack([transform(block) for block in sources])
    twice = np.hstack([transform(transform(block)) for block in sources])
    expected = Ridge().fit(once[:24], y[:24]).predict(once[24:])
    duplicated = Ridge().fit(twice[:24], y[:24]).predict(twice[24:])
    assert np.max(np.abs(expected - duplicated)) > 1e-2

    with nirs4all.run(
        [SavitzkyGolay(window_length=5, polyorder=2), {"merge": {"sources": "concat"}}, KFold(3), Ridge()],
        dataset, engine="dag-ml", workspace_path=tmp_path / "project", refit=True, save_charts=False, verbose=0,
    ) as result:
        archive = result.export(tmp_path / "non-idempotent-prefix.n4a")
    raw = np.concatenate([source[24:] for source in sources], axis=1)
    replay = nirs4all.predict(archive, raw, engine="dag-ml", verbose=0)
    np.testing.assert_allclose(replay.y_pred.ravel(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("layout", ["2d", "2d_interleaved", "3d", "3d_transpose"])
def test_fold_replay_preserves_multiple_processing_layouts(layout):
    dataset, X, y = _dataset()
    dataset.update_features(source_processings=[""], features=[X[0] * 2 + 1], processings=["second"], source=0)
    context = ExecutionContext().with_processing([["raw", "second"]])
    plan = FoldPreprocessing.capture(dataset, context)
    plan.replay.steps = [(1, StandardScaler()), (2, SelectKBest(f_regression, k=3))]
    train = np.arange(12)
    replay = plan.prepare_fold(dataset, context.with_layout(layout), train)
    raw = plan.raw_features(np.arange(24, 30), layout)
    actual = replay.transform(raw)
    expected = []
    for values in (X[0], X[0] * 2 + 1):
        stage = make_pipeline(StandardScaler(), SelectKBest(f_regression, k=3)).fit(values[train], y[train])
        expected.append(stage.transform(values[24:]))
    expected_array = np.stack(expected, axis=1)
    if layout in ("2d_interleaved", "3d_transpose"):
        expected_array = expected_array.transpose(0, 2, 1)
    if layout.startswith("2d"):
        expected_array = expected_array.reshape(6, -1)
    np.testing.assert_allclose(actual, expected_array, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("learned_before", [False, True])
def test_augmentation_after_learning_is_fold_local(tmp_path, learned_before):
    dataset, sources, y = _dataset()
    X = sources[0].astype(np.float32)
    selector = SelectKBest(f_regression, k=3)
    augmentation = {"sample_augmentation": {"transformers": [FunctionTransformer()], "count": 1}}
    prefix = [selector, augmentation] if learned_before else [StandardScaler(), augmentation, selector]
    expected = np.empty(24)
    test = []
    for train, val in KFold(3).split(X[:24]):
        doubled = np.tile(train, 2)
        scaled = X if learned_before else StandardScaler().fit(X[train]).transform(X)
        fit_ids = train if learned_before else doubled
        features = deepcopy(selector).fit(scaled[fit_ids], y[fit_ids]).transform(scaled)
        model = Ridge().fit(features[doubled], y[doubled])
        expected[val] = model.predict(features[val])
        test.append(model.predict(features[24:]))
    with nirs4all.run(prefix + [KFold(3), Ridge()], dataset, engine="dag-ml", workspace_path=tmp_path,
                      refit=False, verbose=0, save_charts=False) as result:
        seen = []
        for record in result.predictions.filter_predictions(partition="val", load_arrays=True):
            if record["fold_id"] not in ("avg", "w_avg"):
                seen.extend(record["sample_indices"])
                np.testing.assert_allclose(record["y_pred"].ravel(), expected[record["sample_indices"]], atol=1e-6)
        assert sorted(seen) == list(range(24))
        _assert_cv_test_mean(result, np.mean(test, axis=0), tmp_path / "augmentation.n4a")

    train = np.arange(24)
    doubled = np.tile(train, 2)
    scaled = X if learned_before else StandardScaler().fit(X[train]).transform(X)
    fit_ids = train if learned_before else doubled
    features = deepcopy(selector).fit(scaled[fit_ids], y[fit_ids]).transform(scaled)
    expected_refit = Ridge().fit(features[doubled], y[doubled]).predict(features[24:])
    with nirs4all.run(
        prefix + [KFold(3), Ridge()], dataset, engine="dag-ml", workspace_path=tmp_path / "retained",
        refit=True, verbose=0, save_charts=False,
    ) as result:
        archive = result.export(tmp_path / "augmentation-refit.n4a")
    replay = nirs4all.predict(archive, X[24:], engine="dag-ml", verbose=0)
    np.testing.assert_allclose(replay.y_pred.ravel(), expected_refit, atol=1e-6)


@pytest.mark.parametrize("per_source", [False, True])
def test_supervised_source_branch_routing_fits_only_fold_training_rows(tmp_path, per_source):
    from nirs4all.workspace.store import WorkspaceStore

    dataset, _, _ = _dataset(sources=2)
    selection = [SelectKBest(f_regression, k=3)]
    stages = {"source_0": selection, "source_1": selection} if per_source else selection
    splitter = KFold(3)
    pipeline = [{"branch": {"by_source": True, "steps": stages}}, {"merge_sources": "concat"}, splitter, Ridge()]
    before = deepcopy(dataset)
    x = before.x({}, layout="2d", concat_source=False)
    y = before.y({}).ravel()
    expected = {}
    heldout = np.arange(24, 30)
    for fold, (train, val) in enumerate(splitter.split(y[:24])):
        selectors = [SelectKBest(f_regression, k=3).fit(source[train], y[train]) for source in x]
        features = np.hstack([selector.transform(source) for selector, source in zip(selectors, x, strict=True)])
        assert features.shape == (30, 6)
        model = Ridge().fit(features[train], y[train])
        expected[str(fold), "val"] = (val, model.predict(features[val]))
        expected[str(fold), "test"] = (heldout, model.predict(features[heldout]))
    unsafe = np.hstack([SelectKBest(f_regression, k=3).fit_transform(source, y) for source in x])
    assert any(
        np.max(np.abs(Ridge().fit(unsafe[train], y[train]).predict(unsafe[val]) - expected[str(fold), "val"][1])) > 1e-3
        for fold, (train, val) in enumerate(splitter.split(y[:24]))
    ), "the witness must distinguish leakage through a globally fitted selector"

    with nirs4all.run(
        pipeline, dataset, engine="dag-ml", workspace_path=tmp_path, refit=False,
        save_artifacts=False, verbose=0, save_charts=False,
    ) as result:
        assert result.execution_engine == "dag-ml"
        attached = {}
        for row in result.predictions.to_dicts():
            scope = str(row["fold_id"]), row["partition"]
            if scope not in expected:
                continue
            assert scope not in attached
            attached[scope] = row
            ids, values = expected[scope]
            np.testing.assert_array_equal(row["sample_indices"], ids)
            np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), values, rtol=1e-7, atol=1e-6)
        assert attached.keys() == expected.keys()

    with WorkspaceStore.open_readonly(tmp_path) as store:
        for row in attached.values():
            stored = store.get_prediction(row["id"], load_arrays=True)
            assert stored["sample_ids"] == row["metadata"]["physical_sample_id"]
            np.testing.assert_array_equal(np.asarray(stored["y_pred"]).ravel(), np.asarray(row["y_pred"]).ravel())
    for actual, original in zip(dataset.x({}, concat_source=False), before.x({}, concat_source=False), strict=True):
        np.testing.assert_array_equal(actual, original)
    np.testing.assert_array_equal(dataset.y({}), before.y({}))
    assert dataset._indexer.df.equals(before._indexer.df)


def test_augmentation_before_preprocessing_keeps_fold_children_local(tmp_path):
    dataset, X, y = _dataset()
    stages = [{"sample_augmentation": {"transformers": [FunctionTransformer()], "count": 1, "selection": "all"}},
              StandardScaler(), SelectKBest(f_regression, k=3), KFold(3), Ridge()]
    expected_oof = np.zeros(24)
    for train, val in KFold(3).split(X[0][:24]):
        duplicated_x, duplicated_y = np.tile(X[0][train], (2, 1)), np.tile(y[train], 2)
        model = make_pipeline(StandardScaler(), SelectKBest(f_regression, k=3), Ridge()).fit(duplicated_x, duplicated_y)
        expected_oof[val] = model.predict(X[0][val])
    with nirs4all.run(stages, dataset, engine="dag-ml", workspace_path=tmp_path, refit=False, verbose=0, save_charts=False) as result:
        seen = []
        for record in result.predictions.filter_predictions(partition="val", load_arrays=True):
            if record["fold_id"] not in ("avg", "w_avg", "final"):
                seen.extend(record["sample_indices"])
                np.testing.assert_allclose(record["y_pred"].ravel(), expected_oof[record["sample_indices"]], rtol=1e-5, atol=1e-6)
    assert sorted(seen) == list(range(24))


@framework("tensorflow")
def _sum_network(input_shape, params=None):
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape), tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(1, kernel_initializer="ones", bias_initializer="zeros"),
    ])


@pytest.mark.tensorflow
def test_tensorflow_supervised_cv_preserves_layout_and_archive(tmp_path):
    pytest.importorskip("tensorflow")
    dataset, X, y = _dataset()
    stages = [StandardScaler(), SelectKBest(f_regression, k=3), KFold(2),
              {"model": _sum_network, "train_params": {"epochs": 1, "learning_rate": 0.0, "verbose": 0}}]
    expected_oof, expected_test = np.zeros(24), []
    for train, val in KFold(2).split(X[0][:24]):
        features = make_pipeline(StandardScaler(), SelectKBest(f_regression, k=3)).fit(X[0][train], y[train])
        expected_oof[val] = features.transform(X[0][val]).sum(axis=1)
        expected_test.append(features.transform(X[0][24:]).sum(axis=1))
    with _legacy_oracle.run(stages, dataset, engine="legacy", workspace_path=tmp_path / "ws", refit=False, verbose=0, save_charts=False) as result:
        for record in result.predictions.filter_predictions(partition="val", load_arrays=True):
            if record["fold_id"] not in ("avg", "w_avg", "final"):
                np.testing.assert_allclose(record["y_pred"].ravel(), expected_oof[record["sample_indices"]], rtol=1e-5, atol=1e-6)
        archive = result.export(tmp_path / "neural.n4a")
        replay = _legacy_oracle.predict(archive, X[0][24:], engine="legacy", verbose=0)
        np.testing.assert_allclose(replay.y_pred.ravel(), np.mean(expected_test, axis=0), rtol=1e-5, atol=1e-6)


def test_resampler_keeps_skipped_source_headers_and_features():
    """CTD-10: the local skip guard preserves an unselected source's axis."""

    dataset, _, _ = _dataset(sources=2)
    dataset._features.sources[0].set_headers([str(v) for v in np.linspace(1000, 1200, 8)], unit="cm-1")
    dataset._features.sources[1].set_headers([str(v) for v in np.linspace(1100, 2400, 10)], unit="nm")
    headers = dataset.headers(1)
    original = dataset.x({}, "3d", concat_source=False)[1].copy()
    context = ExecutionContext().with_processing([["raw"], []])
    context.selector.partition = None
    result = StepRunner(verbose=0).execute(roles.Resampler(target_wavelengths=np.linspace(1020, 1180, 4)), dataset, context, RuntimeContext())
    assert dataset.headers(1) == headers
    assert dataset.header_unit(1) == "nm"
    assert result.updated_context.selector.processing[1] == []
    np.testing.assert_array_equal(dataset.x({}, "3d", concat_source=False)[1], original)


def test_resampler_uses_requested_unit_on_second_source():
    dataset, _, _ = _dataset(sources=2)
    dataset._features.sources[0].set_headers([f"f{i}" for i in range(8)], unit="text")
    grid = np.linspace(1100, 2400, 10)
    dataset._features.sources[1].set_headers([str(v) for v in grid], unit="nm")
    original = dataset.x({}, "3d", concat_source=False)[1].copy()
    context = ExecutionContext().with_processing([[], ["raw"]])
    context.selector.partition = None
    op = roles.Resampler(axis_unit="nm", target_wavelengths=grid[1::2])
    StepRunner(verbose=0).execute(op, dataset, context, RuntimeContext())
    assert dataset.header_unit(1) == "nm"
    np.testing.assert_allclose(dataset.float_headers(1), grid[1::2])
    np.testing.assert_allclose(dataset.x({}, "3d", concat_source=False)[1], original[:, :, 1::2])


def test_cv_fits_scaler_only_on_training_rows(tmp_path, monkeypatch):
    dataset, _, _ = _dataset()
    seen = []
    fit = StandardScaler.fit

    def capture(self, X, *args, **kwargs):
        seen.append(len(X))
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", capture)
    with nirs4all.run([StandardScaler(), KFold(3), Ridge()], dataset, engine="dag-ml", workspace_path=tmp_path, refit=False, verbose=0, save_charts=False):
        assert seen == [16, 16, 16]


def test_cv_exclusion_fits_and_removes_only_training_rows(tmp_path):

    data, sources, y = _dataset()
    X = sources[0].astype(np.float32)
    expected = np.empty(24)
    for train, val in KFold(3).split(X[:24]):
        filt = roles.YOutlierFilter(method="iqr", threshold=0.5).fit(X[train], y[train])
        kept = train[filt.get_mask(X[train], y[train])]
        expected[val] = Ridge().fit(X[kept], y[kept]).predict(X[val])
    stages = [{"exclude": [roles.YOutlierFilter(method="iqr", threshold=0.5)]}, KFold(3), Ridge()]
    with nirs4all.run(stages, data, engine="dag-ml", workspace_path=tmp_path, refit=False, verbose=0, save_charts=False) as result:
        seen = []
        for record in result.predictions.filter_predictions(partition="val", load_arrays=True):
            if record["fold_id"] not in ("avg", "w_avg"):
                seen.extend(record["sample_indices"])
                np.testing.assert_allclose(record["y_pred"].ravel(), expected[record["sample_indices"]], atol=1e-6)
        assert sorted(seen) == list(range(24))


@pytest.mark.parametrize("refit", [False, True])
@pytest.mark.parametrize("selection", [False, True])
def test_cv_branch_feature_merge_matches_fold_fits_and_replay(tmp_path, selection, refit):
    from sklearn.preprocessing import MinMaxScaler

    data, sources, y = _dataset()
    X = sources[0].astype(np.float32)
    expected = np.empty(24)
    test = []
    first = SelectKBest(f_regression, k=3) if selection else MinMaxScaler()
    for train, val in KFold(3).split(X[:24]):
        features = np.hstack([op.fit(X[train], y[train]).transform(X) for op in (deepcopy(first), StandardScaler())])
        model = Ridge().fit(features[train], y[train])
        expected[val] = model.predict(features[val])
        test.append(model.predict(features[24:]))
    stages = [{"branch": [[first], [StandardScaler()]]}, {"merge": "features"}, KFold(3), Ridge()]
    with nirs4all.run(stages, data, engine="dag-ml", workspace_path=tmp_path, refit=refit, verbose=0, save_charts=False) as result:
        seen = []
        for record in result.predictions.filter_predictions(partition="val", load_arrays=True):
            if record["fold_id"] not in ("avg", "w_avg"):
                seen.extend(record["sample_indices"])
                np.testing.assert_allclose(record["y_pred"].ravel(), expected[record["sample_indices"]], atol=1e-6)
        assert sorted(seen) == list(range(24))
        if not refit:
            _assert_cv_test_mean(result, np.mean(test, axis=0), tmp_path / "branches.n4a")
            return
        features = np.hstack([op.fit(X[:24], y[:24]).transform(X) for op in (deepcopy(first), StandardScaler())])
        expected_test = Ridge().fit(features[:24], y[:24]).predict(features[24:])
        archive = result.export(tmp_path / "branches.n4a")
        selection = result.best
    np.testing.assert_allclose(nirs4all.predict(archive, X[24:], engine="dag-ml", verbose=0).y_pred.ravel(), expected_test, atol=1e-6)
    replay = nirs4all.predict(model=selection, data=X[24:], engine="dag-ml", workspace_path=tmp_path, trust_host_state=True, verbose=0)
    assert not replay.metadata["training_performed"]
    np.testing.assert_allclose(replay.y_pred.ravel(), expected_test, atol=1e-6)


def test_cv_target_scaler_fits_only_training_rows_and_replays(tmp_path, monkeypatch):
    from sklearn.dummy import DummyRegressor

    dataset, _, y = _dataset()
    seen = []
    fit = StandardScaler.fit

    def capture(self, X, *args, **kwargs):
        seen.append(len(X))
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", capture)
    stages = [{"y_processing": StandardScaler()}, KFold(3), DummyRegressor(strategy="constant", constant=0)]
    with nirs4all.run(stages, dataset, engine="dag-ml", workspace_path=tmp_path, refit=False, verbose=0, save_charts=False) as result:
        assert seen == [16, 16, 16]
        folds = list(KFold(3).split(y[:24]))
        for row in result.predictions.filter_predictions(partition="val", load_arrays=True):
            if row["fold_id"] not in ("avg", "w_avg"):
                train, _ = folds[int(row["fold_id"])]
                np.testing.assert_allclose(row["y_pred"], np.mean(y[train]), atol=1e-6)
        _assert_cv_test_mean(result, np.full(6, np.mean(y[:24])), tmp_path / "targets.n4a")

    seen.clear()
    with nirs4all.run(
        stages, dataset, engine="dag-ml", workspace_path=tmp_path / "retained",
        refit=True, verbose=0, save_charts=False,
    ) as result:
        assert seen == [16, 16, 16, 24]
        archive = result.export(tmp_path / "target-refit.n4a")
    predicted = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"), engine="dag-ml", verbose=0)
    np.testing.assert_allclose(predicted.y_pred, np.mean(y[:24]), atol=1e-6)
