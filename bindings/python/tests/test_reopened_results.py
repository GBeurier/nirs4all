"""The rows that a workspace gives after a run are those of the run in memory, and both are
the numbers of separate fits of scikit-learn."""

import os

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core import NativePipeline, RunResult, SklearnHost, dataset, open_workspace, run_pipelines
from sklearn.compose import make_column_transformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, Normalizer, PowerTransformer, StandardScaler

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


def test_a_stack_on_three_sources_learns_from_nested_predictions(tmp_path):
    """Each branch transforms every source on its own. In each fold, the last model learns from predictions of rows that
    the base models of its inner folds did not read."""
    vis = np.abs(RNG.normal(size=(30, 2))) + 1
    x = np.hstack([NIR, MIR, vis])
    each = [slice(0, 4), slice(4, 7), slice(7, 9)]
    bases = [
        make_pipeline(make_column_transformer(*((Normalizer(), part) for part in each)), PLSRegression(3)),
        make_pipeline(MinMaxScaler(), PLSRegression(2)),
        make_pipeline(StandardScaler(), Ridge(alpha=5.0)),
    ]
    steps = [{"branch": [[Normalizer(), PLSRegression(3)], [MinMaxScaler(), PLSRegression(2)], [StandardScaler(), Ridge(alpha=5.0)]]}, {"merge": "predictions"}, last()]

    def table(train, inner, asked):
        """What the last model learns on `train` and reads on `asked`."""
        learned = np.empty((len(train), 3))
        for held in inner:
            fit = np.setdiff1d(train, held)
            learned[np.isin(train, held)] = np.column_stack([base.fit(x[fit], Y[fit]).predict(x[train[np.isin(train, held)]]) for base in bases])
        return learned, np.column_stack([base.fit(x[train], Y[train]).predict(x[asked]) for base in bases])

    for answer in both(tmp_path, [record(sources={"nir": NIR, "mir": MIR, "vis": vis})], steps):
        rows = [row for row in answer.filter_predictions() if row["model_name"] == "Last"]
        (average,) = [row for row in rows if (row["partition"], row["fold_id"]) == ("val", "avg")]
        held_out = np.empty(30)
        for fold in range(3):
            train, held = TRAIN[FOLD != fold], TRAIN[FOLD == fold]
            inner = {row["fold_id"]: places(row) for row in answer.filter_predictions(partition="val") if row["fold_id"].startswith(f"fold{fold}.inner")}
            assert sorted(np.concatenate(list(inner.values()))) == train.tolist()
            learned, asked = table(train, inner.values(), held)
            held_out[held] = Ridge(alpha=0.1).fit(learned, Y[train]).predict(asked)
        np.testing.assert_allclose(np.ravel(average["y_pred"]), held_out[places(average)], rtol=1e-8)
        assert average["val_score"] == pytest.approx(np.sqrt(np.mean((held_out[TRAIN] - Y[TRAIN]) ** 2)), rel=1e-8)
        (final,) = [row for row in rows if (row["partition"], row["fold_id"]) == ("test", "final")]
        learned, asked = table(TRAIN, [TRAIN[FOLD == fold] for fold in range(3)], TEST)
        np.testing.assert_allclose(np.ravel(final["y_pred"]), Ridge(alpha=0.1).fit(learned, Y[TRAIN]).predict(asked)[places(final) - 24], rtol=1e-8)


def test_each_candidate_of_a_sweep_keeps_its_folds(tmp_path):
    """The candidates that lost too: their predictions of the validation rows and of the test rows."""
    pairs = list(zip([1, 2, 3, 4], [True, False, True, False], strict=True))
    steps = [{"_zip_": {"n_components": [1, 2, 3, 4], "scale": [True, False, True, False]}, "model": PLSRegression()}]
    for answer in both(tmp_path, [record()], steps):
        rows = answer.filter_predictions()
        found = {}
        for row in rows:
            found.setdefault((row["params"]["n_components"], row["params"]["scale"]), []).append(row)
        assert sorted(found) == pairs
        scores = {}
        for pair in pairs:
            held_out = np.empty(24)
            for fold in range(3):
                train, held = TRAIN[FOLD != fold], TRAIN[FOLD == fold]
                expected = PLSRegression(pair[0], scale=pair[1]).fit(NIR[train], Y[train]).predict(NIR)
                held_out[held] = expected[held]
                for partition, asked in (("val", held), ("test", TEST)):
                    (row,) = [row for row in found[pair] if (row["partition"], row["fold_id"]) == (partition, f"fold{fold}")]
                    assert sorted(places(row)) == asked.tolist()
                    np.testing.assert_allclose(np.ravel(row["y_pred"]), expected[places(row)], rtol=1e-8)
            scores[pair] = np.sqrt(np.mean((held_out - Y[:24]) ** 2))
        best = min(scores, key=scores.get)
        (final,) = [row for row in rows if (row["partition"], row["fold_id"]) == ("test", "final")]
        assert (final["params"]["n_components"], final["params"]["scale"]) == best
        assert final["val_score"] == pytest.approx(scores[best], rel=1e-8)


def test_a_file_gives_the_unit_of_the_target_after_two_target_steps(tmp_path, monkeypatch):
    """The second step is not linear, so the inverses in the wrong order give other numbers."""
    y = np.exp(Y / 3)
    steps = [{"y_processing": StandardScaler()}, {"y_processing": PowerTransformer()}, Ridge()]
    (run,) = run_pipelines([{"dataset": record(y)}], [steps], host=SklearnHost())
    scale = StandardScaler().fit(y[:24, None])
    power = PowerTransformer().fit(scale.transform(y[:24, None]))
    learned = power.transform(scale.transform(y[:24, None]))
    new = NIR[24:][::-1]
    expected = scale.inverse_transform(power.inverse_transform(Ridge().fit(NIR[:24], learned).predict(new).reshape(-1, 1)))
    path = run.export(tmp_path / "model.n4a")
    for model in (Ridge, StandardScaler, PowerTransformer):
        monkeypatch.setattr(model, "fit", lambda *args, **options: pytest.fail("a stored model must not fit"))
    opened = NativePipeline.load(path, host=SklearnHost())
    values = opened.predict(new)["outputs"][0]["predictions"][0]["values"]
    np.testing.assert_allclose(np.ravel(values), expected.ravel(), rtol=1e-8)
