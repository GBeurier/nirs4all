"""The rows that a workspace gives after a run are those of the run in memory, and both are
the numbers of separate fits of scikit-learn."""

import os

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core import RunResult, SklearnHost, dataset, open_workspace, run_pipelines
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

RNG = np.random.default_rng(7)
#: Two scans of 15 leaves: 12 leaves in 3 folds, and 3 test leaves.
LEAVES = np.repeat([f"leaf{number}" for number in range(15)], 2)
NIR = RNG.normal(size=(30, 4)) + np.repeat(RNG.normal(size=(15, 4)), 2, axis=0)
MIR = RNG.normal(size=(30, 3))
Y = np.repeat(2 * NIR[::2, 0] - NIR[::2, 1], 2)
IDS = np.array([f"scan{number * 7 % 30}" for number in range(30)])
FOLD = np.array([leaf % 3 for leaf in range(12) for _ in range(2)])
TRAIN, TEST = np.arange(24), np.arange(24, 30)


def record(y=Y, name="leaves", sources=None, **options):
    rows = dataset(
        sources or {"nir": NIR}, y=y, sample_ids=IDS.tolist(), partitions=["train"] * 24 + ["test"] * 6,
        metadata={"leaf": LEAVES.tolist()}, name=name, **options,
    )
    return rows.to_dict() | {"fold_ids": [f"fold{number}" for number in FOLD] + [None] * 6}


def both(tmp_path, records, steps):
    """The results in memory and those of the reopened workspace, which must have the same rows."""
    runs = run_pipelines([{"dataset": one} for one in records], [steps], host=SklearnHost(), workspace=tmp_path / "project")
    live = RunResult(runs).predictions
    with open_workspace(tmp_path / "project") as workspace:
        stored = workspace.predictions()
    rows = live.filter_predictions()
    assert rows
    for own, row in zip(stored.filter_predictions(), rows, strict=True):
        np.testing.assert_equal(dict(own), dict(row))
    return live, stored


def rmse(row):
    return np.sqrt(np.mean((np.ravel(row["y_true"]) - np.ravel(row["y_pred"])) ** 2))


def places(row):
    """The numbers of the samples of a row, after a check of their names and targets."""
    at = np.asarray(row["sample_indices"])
    assert list(row["sample_ids"]) == IDS[at].tolist()
    return at


def test_the_leaves_of_a_reopened_run(tmp_path):
    for answer in both(tmp_path, [record()], [Ridge()]):
        for row in answer.filter_predictions(partition="val"):
            np.testing.assert_allclose(np.ravel(row["y_true"]), Y[places(row)])
        for fold in range(3):
            (row,) = answer.filter_predictions(partition="val", fold_id=f"fold{fold}")
            train, held = TRAIN[FOLD != fold], TRAIN[FOLD == fold]
            assert sorted(places(row)) == held.tolist()
            expected = Ridge().fit(NIR[train], Y[train]).predict(NIR)[places(row)]
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-8)
        (row,) = answer.top(1, rank_partition="test", score_scope="refit", by_repetition="leaf")
        final = Ridge().fit(NIR[:24], Y[:24]).predict(NIR[24:]).reshape(3, 2).mean(axis=1)
        assert len(np.ravel(row["y_pred"])) == 3
        np.testing.assert_allclose(sorted(np.ravel(row["y_pred"])), sorted(final), rtol=1e-8)
        np.testing.assert_allclose(sorted(np.ravel(row["y_true"])), sorted(Y[24::2]))
        assert row["scores"]["test"]["rmse"] == pytest.approx(np.sqrt(np.mean((final - Y[24::2]) ** 2)), rel=1e-8)


@pytest.mark.parametrize("step", ["rep_to_pp", "rep_to_sources"])
def test_the_joined_scans_keep_their_leaf(tmp_path, step):
    target = dict(zip(LEAVES.tolist(), Y.tolist(), strict=True))
    for answer in both(tmp_path, [record()], [{step: "leaf"}, StandardScaler(), Ridge()]):
        rows = answer.filter_predictions()
        assert {row["partition"] for row in rows} >= {"val", "test"}
        for row in rows:
            leaves = LEAVES[::2][np.asarray(row["sample_indices"])].tolist()
            assert list(row["sample_ids"]) == leaves
            np.testing.assert_allclose(np.ravel(row["y_true"]), [target[leaf] for leaf in leaves])
            assert row["scores"][row["partition"]]["rmse"] == pytest.approx(rmse(row))


def test_each_source_keeps_its_own_rows(tmp_path):
    steps = [{"branch": {"by_source": True, "steps": [StandardScaler(), Ridge()]}}]
    for answer in both(tmp_path, [record(sources={"nir": NIR, "mir": MIR})], steps):
        for name, x in (("nir", NIR), ("mir", MIR)):
            rows = [row for row in answer.filter_predictions() if row["branch_name"] == name]
            model = make_pipeline(StandardScaler(), Ridge())
            tests = []
            for fold in range(3):
                model.fit(x[TRAIN[FOLD != fold]], Y[TRAIN[FOLD != fold]])
                tests.append(model.predict(x))
                for row in rows:
                    if row["fold_id"] == f"fold{fold}":
                        np.testing.assert_allclose(np.ravel(row["y_pred"]), tests[-1][places(row)], rtol=1e-8)
            (mean,) = [row for row in rows if row["fold_id"] == "avg" and row["partition"] == "test"]
            np.testing.assert_allclose(np.ravel(mean["y_pred"]), np.mean(tests, axis=0)[places(mean)], rtol=1e-8)


def test_each_dataset_keeps_its_own_rows(tmp_path):
    targets = {"first": Y, "second": 10 * Y + NIR[:, 2], "third": -Y}
    for answer in both(tmp_path, [record(y, name) for name, y in targets.items()], [Ridge()]):
        for name, y in targets.items():
            (row,) = answer.filter_predictions(dataset=name, partition="test", fold_id="final")
            np.testing.assert_allclose(np.ravel(row["y_true"]), y[places(row)])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), Ridge().fit(NIR[:24], y[:24]).predict(NIR)[places(row)], rtol=1e-8)


def test_a_stack_of_classifiers_keeps_the_order_of_its_classes(tmp_path):
    kinds = np.array(["wheat", "barley", "oat"])[np.digitize(Y, np.quantile(Y, [0.33, 0.66]))]

    def model(strength):
        return LogisticRegression(C=strength, max_iter=2000, tol=1e-10)

    steps = [{"branch": [[model(0.5)], [StandardScaler(), model(2.0)]]}, {"merge": "predictions"}, model(1.0)]
    bases = [model(0.5), make_pipeline(StandardScaler(), model(2.0))]
    held = np.empty((24, 6))
    for fold in range(3):
        train, rest = TRAIN[FOLD != fold], TRAIN[FOLD == fold]
        held[rest] = np.hstack([base.fit(NIR[train], kinds[train]).predict_proba(NIR[rest]) for base in bases])
    stack = model(1.0).fit(held, kinds[:24])
    chance = stack.predict_proba(np.hstack([base.fit(NIR[:24], kinds[:24]).predict_proba(NIR) for base in bases]))
    for answer in both(tmp_path, [record(kinds.tolist(), task_type="classification")], steps):
        (row,) = answer.top(1, rank_partition="test", score_scope="refit")
        at = places(row)
        # A row holds the numbers of the classes, in the order of their names.
        assert set(at) == set(TEST) and stack.classes_[np.ravel(row["y_true"]).astype(int)].tolist() == kinds[at].tolist()
        np.testing.assert_allclose(row["y_proba"], chance[at], atol=1e-5)
        assert np.ravel(row["y_pred"]).tolist() == chance[at].argmax(axis=1).tolist()


def last(alpha=0.1):
    return {"model": Ridge(alpha=alpha), "name": "Last"}


#: For each stack: the steps, its base models, and the step whose columns the last model reads too.
#: Two models of "homonyms" have one name.
STACKS = {
    "original": ([StandardScaler(), {"branch": {"z": [MinMaxScaler(), Ridge(alpha=0.5)], "a": [Ridge(alpha=20.0)]}},
                  {"merge": {"predictions": [0, 1], "include_original": True}}, last()],
                 [make_pipeline(StandardScaler(), MinMaxScaler(), Ridge(alpha=0.5)), make_pipeline(StandardScaler(), Ridge(alpha=20.0))], StandardScaler),
    "homonyms": ([StandardScaler(), {"branch": {
        "z": [{"model": Ridge(alpha=0.5), "name": "Base"}],
        "a": [{"model": Ridge(alpha=2.0), "name": "Same"}, {"model": Ridge(alpha=200.0), "name": "Same"}]}}, {"merge": "predictions"}, last()],
                 [make_pipeline(StandardScaler(), Ridge(alpha=alpha)) for alpha in (0.5, 2.0, 200.0)], None),
    "scaled target": ([{"y_processing": StandardScaler()}, {"branch": [[Ridge(alpha=0.5)], [Ridge(alpha=20.0)]]}, {"merge": "predictions"}, last()],
                      [Ridge(alpha=0.5), Ridge(alpha=20.0)], None),
    "one after the other": ([MinMaxScaler(), {"model": PLSRegression(3), "name": "Base"}, {"merge": "predictions"}, last()],
                            [make_pipeline(MinMaxScaler(), PLSRegression(3))], None),
}


@pytest.mark.parametrize("name", STACKS)
def test_a_reopened_stack_predicts_without_a_fit(tmp_path, monkeypatch, name):
    steps, bases, beside = STACKS[name]
    x = NIR + 5.0 * (np.arange(30) >= 24)[:, None]  # A step that learned from the test rows would change every number.
    both(tmp_path, [record(sources={"nir": x})], steps)
    folds = PredefinedSplit(FOLD)
    learned = np.column_stack([cross_val_predict(base, x[:24], Y[:24], cv=folds) for base in bases])
    asked = np.column_stack([base.fit(x[:24], Y[:24]).predict(x[24:]) for base in bases])
    if beside:
        step = beside().fit(x[:24])
        learned, asked = np.hstack([step.transform(x[:24]), learned]), np.hstack([step.transform(x[24:]), asked])
    expected = Ridge(alpha=0.1).fit(learned, Y[:24]).predict(asked)
    for model in (Ridge, PLSRegression, StandardScaler, MinMaxScaler):
        monkeypatch.setattr(model, "fit", lambda *args, **options: pytest.fail("a stored model must not fit"))
    with open_workspace(tmp_path / "project") as workspace:
        (row,) = [row for row in workspace.predictions().filter_predictions(partition="test", fold_id="final") if row["model_name"] == "Last"]
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected[places(row) - 24], rtol=1e-8)
        with workspace.session(row["run_id"], host=SklearnHost()) as session:
            for batch in (slice(None, None, -1), slice(0, 1)):
                answer = session.predict(x[24:][batch], sample_ids=[f"new{number}" for number in range(6)][batch])
                assert np.ravel(answer["y_pred"]).tolist() == pytest.approx(expected[batch].tolist(), rel=1e-8)
