"""Scientific support and refusal contracts for fold-local preprocessing."""

from copy import deepcopy

import numpy as np
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.inputs import read_dataset
from nirs4all.workspace import open_workspace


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
    rows = result.predictions.filter_predictions(partition="test")
    (average,) = [row for row in rows if row["fold_id"] == "avg"]
    np.testing.assert_array_equal(average["sample_indices"], np.arange(24, 30))
    np.testing.assert_allclose(average["y_pred"].ravel(), expected, rtol=rtol, atol=1e-6)
    with pytest.raises(RuntimeError, match="no fitted model|several sources"):
        result.export(archive)
    assert not archive.exists()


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
    with pytest.raises((ValueError, RuntimeError), match="mixes the targets of two rows"):
        nirs4all.run(pipeline, dataset, workspace_path=tmp_path, refit=False, verbose=0, save_charts=False)
    np.testing.assert_array_equal(dataset.x({}), before.x({}))
    np.testing.assert_array_equal(dataset.y({}), before.y({}))
    assert dataset.index_column("sample") == before.index_column("sample")


class Learned(RegressorMixin, BaseEstimator):
    """Keeps what each fit receives."""

    fits: list[tuple[np.ndarray, np.ndarray]] = []

    def __init__(self, mean=0.0):
        self.mean = mean

    def fit(self, X, y):
        self.fits.append((np.array(X), np.array(y)))
        self.mean_ = np.mean(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


@pytest.mark.parametrize("name", ["Mixup", "LocalMixup"])
def test_a_mixed_row_has_the_same_parents_and_weight_in_its_target(name):
    """The last column is the target, so it stays equal to the target in each mix. The other columns come twice, with other targets."""
    x = np.random.default_rng(0).normal(size=(24, 6))
    x[12:, :5] = x[:12, :5]
    Learned.fits.clear()
    nirs4all.run([{"sample_augmentation": {"transformers": [getattr(roles, name)()], "count": 2}}, KFold(3), Learned()], (x, x[:, 5]), save_artifacts=False)
    assert [len(rows) for rows, _ in Learned.fits] == [48, 48, 48, 72]
    for rows, targets in Learned.fits:
        np.testing.assert_allclose(rows[:, 5], targets, rtol=0, atol=1e-12)
        given = np.isin(targets, x[:, 5])
        assert given.sum() < len(targets) - 10  # The mixes are no copies.
        parents = x[np.isin(x[:, 5], targets)]
        first, second = parents[np.stack(np.triu_indices(len(parents), 1))]
        for row in rows[~given]:  # One pair of rows of this fit and one weight give every column.
            weight = ((row - first) * (second - first)).sum(axis=1) / ((second - first) ** 2).sum(axis=1)
            mixed = first + np.clip(weight, 0, 1)[:, None] * (second - first)
            assert np.abs(mixed - row).max(axis=1).min() < 1e-9


class Seen(TransformerMixin, BaseEstimator):
    """Keeps the numbers in the first column of the rows of each fit."""

    fits: list[list[int]] = []

    def fit(self, X, y=None):
        self.fits.append(sorted(int(number) for number in X[:, 0]))
        return self

    def transform(self, X):
        return X


def test_a_held_out_specimen_reaches_no_fit_of_a_trial():
    """Row i, row i + 15 and their copies i + 30 and i + 45 are one specimen."""
    x = np.random.default_rng(0).normal(size=(30, 5))
    x[:, 0] = np.arange(30)
    data = read_dataset({"X": x, "y": x[:, 1], "groups": np.arange(30) % 15})
    data.augment_samples(x + [30, 0, 0, 0, 0], "raw", "shifts")
    search = {"approach": "single", "sampler": "grid", "model_params": {"mean": [0.0, 1.0]}}
    Seen.fits.clear()
    Learned.fits.clear()
    nirs4all.run([GroupKFold(3), Seen(), {"model": Learned(), "finetune_params": search}], data, save_artifacts=False)
    assert Seen.fits == [sorted(int(number) for number in rows[:, 0]) for rows, _ in Learned.fits]
    # Two trials and the winner, in each of the three folds, then on all the rows.
    assert [len(rows) for rows in Seen.fits] == [32, 32, 40] * 3 + [48, 48, 60]
    for rows in Seen.fits:
        specimens = {number % 15 for number in rows}
        assert rows == [number for number in range(60) if number % 15 in specimens]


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
        stages + [KFold(3), Ridge()], dataset, workspace_path=project, save_charts=False, verbose=0, refit=refit,
    ) as result:
        validation = result.predictions.filter_predictions(partition="val")
        measured = [record for record in validation if record["fold_id"] not in ("avg", "w_avg", "final")]
        assert len(measured) == 3
        assert {str(record["fold_id"]) for record in measured} == {"fold0", "fold1", "fold2"}
        for record in measured:
            _, fold_ids = folds[int(record["fold_id"].removeprefix("fold"))]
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
        (final,) = [row for row in result.predictions.filter_predictions(partition="test") if row["fold_id"] == "final"]
        np.testing.assert_array_equal(np.sort(final["sample_indices"]), held_out)
        np.testing.assert_allclose(final["y_pred"].ravel(), expected[np.asarray(final["sample_indices"]) - 24], rtol=1e-5, atol=1e-6)
        archive = result.export(archive)
        selection = result.best

    permutation = [3, 0, 5, 1, 4, 2]
    raw = {"X": [source[held_out][permutation] for source in sources]}
    cold = nirs4all.predict(archive, raw)
    np.testing.assert_allclose(cold.y_pred.ravel(), expected[permutation], rtol=1e-5, atol=1e-6)
    replay = nirs4all.predict(model=selection, data=raw)
    np.testing.assert_allclose(replay.y_pred.ravel(), expected[permutation], rtol=1e-5, atol=1e-6)
    assert sorted(fit_calls) == sorted(expected_fits)


def test_source_concat_applies_a_non_idempotent_prefix_once(tmp_path):
    from scipy.signal import savgol_filter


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
        [roles.SavitzkyGolay(window_length=5, polyorder=2, mode="interp"), {"merge": {"sources": "concat"}}, KFold(3), Ridge()],
        dataset, workspace_path=tmp_path / "project", refit=True, save_charts=False, verbose=0,
    ) as result:
        archive = result.export(tmp_path / "non-idempotent-prefix.n4a")
    raw = {"X": [source[24:] for source in sources]}
    replay = nirs4all.predict(archive, raw)
    np.testing.assert_allclose(replay.y_pred.ravel(), expected, rtol=1e-5, atol=1e-6)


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
    with nirs4all.run(prefix + [KFold(3), Ridge()], dataset, workspace_path=tmp_path,
                      refit=False, verbose=0, save_charts=False) as result:
        seen = []
        for record in result.predictions.filter_predictions(partition="val"):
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
        prefix + [KFold(3), Ridge()], dataset, workspace_path=tmp_path / "retained",
        refit=True, verbose=0, save_charts=False,
    ) as result:
        archive = result.export(tmp_path / "augmentation-refit.n4a")
    replay = nirs4all.predict(archive, X[24:])
    np.testing.assert_allclose(replay.y_pred.ravel(), expected_refit, atol=1e-6)


@pytest.mark.parametrize("per_source", [False, True])
def test_supervised_source_branch_routing_fits_only_fold_training_rows(tmp_path, per_source):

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
        expected[f"fold{fold}", "val"] = (val, model.predict(features[val]))
        expected[f"fold{fold}", "test"] = (heldout, model.predict(features[heldout]))
    unsafe = np.hstack([SelectKBest(f_regression, k=3).fit_transform(source, y) for source in x])
    assert any(
        np.max(np.abs(Ridge().fit(unsafe[train], y[train]).predict(unsafe[val]) - expected[f"fold{fold}", "val"][1])) > 1e-3
        for fold, (train, val) in enumerate(splitter.split(y[:24]))
    ), "the witness must distinguish leakage through a globally fitted selector"

    with nirs4all.run(
        pipeline, dataset, workspace_path=tmp_path, refit=False, verbose=0, save_charts=False,
    ) as result:
        run_id = result.run_id
        attached = {(row["fold_id"], row["partition"]): row for row in result.predictions.filter_predictions() if (row["fold_id"], row["partition"]) in expected}
        assert attached.keys() == expected.keys()
        for key, (ids, values) in expected.items():
            row = attached[key]
            np.testing.assert_allclose(np.ravel(row["y_pred"])[np.argsort(row["sample_indices"])], values, rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(np.sort(row["sample_indices"]), ids)

    with open_workspace(tmp_path) as workspace:
        kept = {(row["fold_id"], row["partition"]): row for row in workspace.predictions(run_id).filter_predictions()}
    for key, row in attached.items():
        assert kept[key]["sample_ids"] == row["sample_ids"]
        np.testing.assert_array_equal(kept[key]["y_pred"], row["y_pred"])
    for actual, original in zip(dataset.x({}, concat_source=False), before.x({}, concat_source=False), strict=True):
        np.testing.assert_array_equal(actual, original)
    np.testing.assert_array_equal(dataset.y({}), before.y({}))
    assert dataset.index_column("sample") == before.index_column("sample")


def test_augmentation_before_preprocessing_keeps_fold_children_local(tmp_path):
    dataset, X, y = _dataset()
    stages = [{"sample_augmentation": {"transformers": [FunctionTransformer()], "count": 1, "selection": "all"}},
              StandardScaler(), SelectKBest(f_regression, k=3), KFold(3), Ridge()]
    expected_oof = np.zeros(24)
    for train, val in KFold(3).split(X[0][:24]):
        duplicated_x, duplicated_y = np.tile(X[0][train], (2, 1)), np.tile(y[train], 2)
        model = make_pipeline(StandardScaler(), SelectKBest(f_regression, k=3), Ridge()).fit(duplicated_x, duplicated_y)
        expected_oof[val] = model.predict(X[0][val])
    with nirs4all.run(stages, dataset, workspace_path=tmp_path, refit=False, verbose=0, save_charts=False) as result:
        seen = []
        for record in result.predictions.filter_predictions(partition="val"):
            if record["fold_id"] not in ("avg", "w_avg", "final"):
                seen.extend(record["sample_indices"])
                np.testing.assert_allclose(record["y_pred"].ravel(), expected_oof[record["sample_indices"]], rtol=1e-5, atol=1e-6)
    assert sorted(seen) == list(range(24))


def test_cv_fits_scaler_only_on_training_rows(tmp_path, monkeypatch):
    dataset, _, _ = _dataset()
    seen = []
    fit = StandardScaler.fit

    def capture(self, X, *args, **kwargs):
        seen.append(len(X))
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", capture)
    with nirs4all.run([StandardScaler(), KFold(3), Ridge()], dataset, workspace_path=tmp_path, refit=False, verbose=0, save_charts=False):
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
    with nirs4all.run(stages, data, workspace_path=tmp_path, refit=False, verbose=0, save_charts=False) as result:
        seen = []
        for record in result.predictions.filter_predictions(partition="val"):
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
    with nirs4all.run(stages, data, workspace_path=tmp_path, refit=refit, verbose=0, save_charts=False) as result:
        seen = []
        for record in result.predictions.filter_predictions(partition="val"):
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
        replay = nirs4all.predict(result.best, X[24:])
    np.testing.assert_allclose(nirs4all.predict(archive, X[24:]).y_pred.ravel(), expected_test, atol=1e-6)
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
    with nirs4all.run(stages, dataset, workspace_path=tmp_path, refit=False, verbose=0, save_charts=False) as result:
        assert seen == [16, 16, 16]
        folds = list(KFold(3).split(y[:24]))
        for row in result.predictions.filter_predictions(partition="val"):
            if row["fold_id"] not in ("avg", "w_avg"):
                train, _ = folds[int(row["fold_id"].removeprefix("fold"))]
                np.testing.assert_allclose(row["y_pred"], np.mean(y[train]), atol=1e-6)
        _assert_cv_test_mean(result, np.full(6, np.mean(y[:24])), tmp_path / "targets.n4a")

    seen.clear()
    with nirs4all.run(
        stages, dataset, workspace_path=tmp_path / "retained",
        refit=True, verbose=0, save_charts=False,
    ) as result:
        assert seen == [16, 16, 16, 24]
        archive = result.export(tmp_path / "target-refit.n4a")
    predicted = nirs4all.predict(archive, dataset.x({"partition": "test"}, layout="2d"))
    np.testing.assert_allclose(predicted.y_pred, np.mean(y[:24]), atol=1e-6)
