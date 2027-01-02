"""The predictions that a workspace gives after a run are those of the run in memory, and both are
the numbers of separate fits of scikit-learn."""

import os
import pickle

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core._dataset import dataset
from nirs4all_core._models import load_model
from nirs4all_core._native_pipeline import run_pipelines
from nirs4all_core._sdk import Sdk
from nirs4all_core._sklearn_host import SklearnHost
from nirs4all_core._workspace import open_workspace
from reads import everything
from sklearn.compose import make_column_transformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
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


def train(records, recipes, **options):
    return run_pipelines([{"dataset": one} for one in records], recipes, sdk=Sdk(SklearnHost()), **options)[0]


def both(tmp_path, records, steps):
    """The results in memory and those of the reopened workspace, which must have the same rows."""
    live = train(records, [steps], workspace=tmp_path / "project")
    with open_workspace(tmp_path / "project", sdk=Sdk(SklearnHost())) as workspace:
        stored = workspace.results()
    rows = everything(live)
    assert rows
    np.testing.assert_equal(everything(stored), rows)
    return live, stored


def rmse(rows):
    return np.sqrt(np.mean((rows.measured - rows.predicted) ** 2))


def places(rows):
    """The numbers of the samples of these predictions, after a check of their names."""
    assert rows.sample_ids.tolist() == IDS[rows.positions].tolist()
    return rows.positions


def test_the_leaves_of_a_reopened_run(tmp_path):
    for answer in both(tmp_path, [record()], [Ridge()]):
        rows = answer.best.predictions("cv")
        np.testing.assert_allclose(rows.measured, Y[places(rows)])
        for fold in range(3):
            rows = answer.best.predictions("cv", f"fold{fold}")
            learned, held = TRAIN[FOLD != fold], TRAIN[FOLD == fold]
            assert sorted(places(rows)) == held.tolist()
            model = Ridge().fit(NIR[learned], Y[learned])
            np.testing.assert_allclose(rows.predicted, model.predict(NIR)[places(rows)], rtol=1e-8)
            # The model of a fold has scores on the other partitions too.
            assert rows.score("r2") == pytest.approx(model.score(NIR[held], Y[held]), rel=1e-8)
            assert answer.best.predictions("test", f"fold{fold}").score("mae") == pytest.approx(np.abs(model.predict(NIR[TEST]) - Y[TEST]).mean(), rel=1e-8)
        (joined,) = answer.models.average_scans("leaf", method="mean")
        rows = joined.predictions("test")
        final = Ridge().fit(NIR[:24], Y[:24]).predict(NIR[24:]).reshape(3, 2).mean(axis=1)
        at = [LEAVES[24::2].tolist().index(leaf) for leaf in rows.sample_ids]
        assert sorted(at) == [0, 1, 2]
        np.testing.assert_allclose(rows.predicted, final[at], rtol=1e-8)
        np.testing.assert_allclose(rows.measured, Y[24::2][at])
        assert joined.score("test.rmse") == pytest.approx(np.sqrt(np.mean((final - Y[24::2]) ** 2)), rel=1e-8)


def test_the_rows_stay_when_the_workspace_changes(tmp_path, monkeypatch):
    folder, alphas = tmp_path / "project", (0.5, 20.0)
    recipes = [[StandardScaler(), Ridge(alpha=alpha)] for alpha in alphas]
    result = train([record()], recipes, workspace=folder)
    first, second = result.runs["run"]
    live = everything(result)
    with monkeypatch.context() as patch:  # No reading of rows loads an object of Python.
        patch.setattr(pickle, "loads", lambda *_: pytest.fail("a fitted model was loaded"))
        with open_workspace(folder) as workspace:
            stored = workspace.results()
            table = stored.models.predictions("cv").table()
            table["predicted"] = 0
            table["sample_ids"] = "none"
        np.testing.assert_equal(everything(stored), live)
        folder = folder.rename(tmp_path / "moved")
        with open_workspace(folder) as workspace:
            np.testing.assert_equal(everything(workspace.results()), live)
    with open_workspace(folder) as workspace:
        workspace.remove_run(first)
    with open_workspace(folder) as workspace:
        np.testing.assert_equal(everything(workspace.results()), everything(result.models.filter(run=second)))
    # The result still has the model of the removed run.
    (removed,) = result.models.filter(run=first)
    path = removed.export(tmp_path / "removed.n4a")
    expected = make_pipeline(StandardScaler(), Ridge(alpha=alphas[0])).fit(NIR[:24], Y[:24]).predict(NIR[24:])
    np.testing.assert_allclose(load_model(path, Sdk(SklearnHost())).predict(NIR[24:]).predicted, expected, rtol=1e-8)


class CountedNeighbors(KNeighborsClassifier):
    fits = []

    def fit(self, X, y):
        self.fits.append(len(X))
        return super().fit(X, y)


def test_the_probabilities_of_the_leaves_need_no_other_fit(tmp_path):
    CountedNeighbors.fits.clear()
    classes = (Y > np.median(Y)).astype(int)
    for answer in both(tmp_path, [record(classes)], [CountedNeighbors(n_neighbors=5)]):
        scans, leaves = (model.predictions("cv") for model in (answer.best, answer.best.average_scans("leaf", method="mean")))
        own = LEAVES[places(scans)]
        means = [scans.probabilities[own == leaf].mean(axis=0) for leaf in leaves.sample_ids]
        np.testing.assert_allclose(leaves.probabilities, means)
        answer.models.report()
    assert sorted(CountedNeighbors.fits) == [16, 16, 16, 24]


@pytest.mark.parametrize("each", [None, "name", ["name"]])
def test_the_best_models_of_each_name(each):
    alphas = {"a": 0.5, "b": 20.0}
    recipes = [[{"model": Ridge(alpha=alpha), "name": name}] for name in alphas for alpha in (alphas[name], 1000.0)]
    result = train([record()], recipes)
    errors = {}
    for name, alpha in [(one, alpha) for one in alphas for alpha in (alphas[one], 1000.0)]:
        held = [Ridge(alpha=alpha).fit(NIR[TRAIN[FOLD != fold]], Y[TRAIN[FOLD != fold]]).predict(NIR[TRAIN[FOLD == fold]]) - Y[TRAIN[FOLD == fold]] for fold in range(3)]
        errors[name, alpha] = np.sqrt(np.mean(np.concatenate(held) ** 2))
    if each is None:
        np.testing.assert_allclose([model.score() for model in result.models.top(4)], sorted(errors.values()), rtol=1e-8)
        return
    first = {model.name: model.score() for model in result.models.top(1, each=each)}
    assert first == pytest.approx({name: min(errors[name, alpha] for alpha in (alphas[name], 1000.0)) for name in alphas}, rel=1e-8)


@pytest.mark.parametrize("step", ["rep_to_pp", "rep_to_sources"])
def test_the_joined_scans_keep_their_leaf(tmp_path, step):
    target = dict(zip(LEAVES.tolist(), Y.tolist(), strict=True))
    for answer in both(tmp_path, [record()], [{step: "leaf"}, StandardScaler(), Ridge()]):
        for partition in ("cv", "test"):
            for predictor in (None, "fold0", "fold1", "fold2", "average"):
                rows = answer.best.predictions(partition, predictor)
                leaves = LEAVES[::2][rows.positions].tolist()
                assert rows.sample_ids.tolist() == leaves and leaves
                np.testing.assert_allclose(rows.measured, [target[leaf] for leaf in leaves])
                assert rows.score("rmse") == pytest.approx(rmse(rows))


def test_each_source_keeps_its_own_rows(tmp_path):
    steps = [{"branch": {"by_source": True, "steps": [StandardScaler(), Ridge()]}}]
    for answer in both(tmp_path, [record(sources={"nir": NIR, "mir": MIR})], steps):
        for name, x in (("nir", NIR), ("mir", MIR)):
            (own,) = [model for model in answer.models if model.branch == [name]]
            model = make_pipeline(StandardScaler(), Ridge())
            tests = []
            for fold in range(3):
                model.fit(x[TRAIN[FOLD != fold]], Y[TRAIN[FOLD != fold]])
                tests.append(model.predict(x))
                for partition in ("cv", "test"):
                    rows = own.predictions(partition, f"fold{fold}")
                    np.testing.assert_allclose(rows.predicted, tests[-1][places(rows)], rtol=1e-8)
            mean = own.predictions("test", "average")
            np.testing.assert_allclose(mean.predicted, np.mean(tests, axis=0)[places(mean)], rtol=1e-8)


def test_each_dataset_keeps_its_own_rows(tmp_path):
    targets = {"first": Y, "second": 10 * Y + NIR[:, 2], "third": -Y}
    for answer in both(tmp_path, [record(y, name) for name, y in targets.items()], [Ridge()]):
        for name, y in targets.items():
            (model,) = answer.models.filter(dataset=name)
            rows = model.predictions("test")
            np.testing.assert_allclose(rows.measured, y[places(rows)])
            np.testing.assert_allclose(rows.predicted, Ridge().fit(NIR[:24], y[:24]).predict(NIR)[places(rows)], rtol=1e-8)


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
        rows = answer.best.predictions("test")
        at = places(rows)
        assert set(at) == set(TEST) and rows.measured.tolist() == kinds[at].tolist()
        assert rows.classes == stack.classes_.tolist()
        np.testing.assert_allclose(rows.probabilities, chance[at], atol=1e-5)
        assert rows.predicted.tolist() == stack.classes_[chance[at].argmax(axis=1)].tolist()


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
    with open_workspace(tmp_path / "project", sdk=Sdk(SklearnHost())) as workspace:
        (model,) = workspace.results().models.filter(name="Last")
        rows = model.predictions("test")
        np.testing.assert_allclose(rows.predicted, expected[places(rows) - 24], rtol=1e-8)
        for batch in (slice(None, None, -1), slice(0, 1)):
            answer = model.predict(x[24:][batch], sample_ids=[f"new{number}" for number in range(6)][batch])
            assert answer.predicted.tolist() == pytest.approx(expected[batch].tolist(), rel=1e-8)


def test_a_stack_on_three_sources_learns_from_nested_predictions(tmp_path):
    """Each branch transforms every source on its own. The last model learns from predictions of rows that the base models
    did not read: those of two inner folds in each fold, and those of the folds of the recipe for the final model."""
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
        (model,) = answer.models.filter(name="Last")
        rows = model.predictions("cv")
        held_out = np.empty(30)
        for fold in range(3):
            outer, held = TRAIN[FOLD != fold], TRAIN[FOLD == fold]
            # The rows, in the order of their names, go to the two inner folds in turn.
            named = outer[np.argsort(IDS[outer])]
            learned, asked = table(outer, [named[::2], named[1::2]], held)
            held_out[held] = Ridge(alpha=0.1).fit(learned, Y[outer]).predict(asked)
        np.testing.assert_allclose(rows.predicted, held_out[places(rows)], rtol=1e-8)
        assert model.score() == pytest.approx(np.sqrt(np.mean((held_out[TRAIN] - Y[TRAIN]) ** 2)), rel=1e-8)
        final = model.predictions("test")
        learned, asked = table(TRAIN, [TRAIN[FOLD == fold] for fold in range(3)], TEST)
        np.testing.assert_allclose(final.predicted, Ridge(alpha=0.1).fit(learned, Y[TRAIN]).predict(asked)[places(final) - 24], rtol=1e-8)


def test_each_candidate_of_a_sweep_keeps_its_folds(tmp_path):
    """The candidates that lost too: their predictions of the validation rows and of the test rows."""
    pairs = list(zip([1, 2, 3, 4], [True, False, True, False], strict=True))
    steps = [{"_zip_": {"n_components": [1, 2, 3, 4], "scale": [True, False, True, False]}, "model": PLSRegression()}]
    for answer in both(tmp_path, [record()], steps):
        found = {(model.params["n_components"], model.params["scale"]): model for model in answer.models}
        assert len(answer.models) == 4 and sorted(found) == pairs
        scores = {}
        for pair in pairs:
            held_out = np.empty(24)
            for fold in range(3):
                learned, held = TRAIN[FOLD != fold], TRAIN[FOLD == fold]
                expected = PLSRegression(pair[0], scale=pair[1]).fit(NIR[learned], Y[learned]).predict(NIR)
                held_out[held] = expected[held]
                for partition, asked in (("cv", held), ("test", TEST)):
                    rows = found[pair].predictions(partition, f"fold{fold}")
                    assert sorted(places(rows)) == asked.tolist()
                    np.testing.assert_allclose(rows.predicted, expected[places(rows)], rtol=1e-8)
            scores[pair] = np.sqrt(np.mean((held_out - Y[:24]) ** 2))
        best = min(scores, key=scores.get)
        (final,) = answer.models.filter(refitted=True)
        assert final.id == found[best].id == answer.best.id
        assert final.score() == pytest.approx(scores[best], rel=1e-8)


def test_a_file_gives_the_unit_of_the_target_after_two_target_steps(tmp_path, monkeypatch):
    """The second step is not linear, so the inverses in the wrong order give other numbers."""
    y = np.exp(Y / 3)
    steps = [{"y_processing": StandardScaler()}, {"y_processing": PowerTransformer()}, Ridge()]
    result = train([record(y)], [steps])
    scale = StandardScaler().fit(y[:24, None])
    power = PowerTransformer().fit(scale.transform(y[:24, None]))
    learned = power.transform(scale.transform(y[:24, None]))
    new = NIR[24:][::-1]
    expected = scale.inverse_transform(power.inverse_transform(Ridge().fit(NIR[:24], learned).predict(new).reshape(-1, 1)))
    path = result.export(tmp_path / "model.n4a")
    for model in (Ridge, StandardScaler, PowerTransformer):
        monkeypatch.setattr(model, "fit", lambda *args, **options: pytest.fail("a stored model must not fit"))
    np.testing.assert_allclose(load_model(path, Sdk(SklearnHost())).predict(new).predicted, expected.ravel(), rtol=1e-8)
