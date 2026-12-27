"""Core runs a recipe and calls scikit-learn for its operators. The recipes of the
`host.sklearn.*` scenarios check the numbers of each form; these tests check the host itself."""

import copy
import json
import os
import pickle
import re
from enum import IntEnum
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
roles = pytest.importorskip("n4m.roles")
from nirs4all_core import NativePipeline, RunResult, SklearnHost, calibrate_pipeline, dataset, open_workspace, run_pipeline, run_pipelines, write_recipe
from scipy.sparse import csr_matrix
from sklearn import config_context
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, RandomForestClassifier, RandomForestRegressor, StackingClassifier, StackingRegressor
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_regression
from sklearn.linear_model import LogisticRegression, RANSACRegressor, Ridge
from sklearn.manifold import MDS
from sklearn.metrics import r2_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    LeaveOneOut,
    RepeatedKFold,
    ShuffleSplit,
    StratifiedKFold,
    TimeSeriesSplit,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, Normalizer, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeRegressor

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

DATA = Path(os.environ.get("NIRS4ALL_CONFORMANCE", Path(__file__).resolve().parents[3] / "conformance")) / "scenarios" / "data"
RECORD = json.loads((DATA / "native_composition_12x3.json").read_text())
CLASSES = json.loads((DATA / "native_composition_12x3.classes.json").read_text())
FOLDS = [([i for i in range(12) if i % 3 != k], [i for i in range(12) if i % 3 == k]) for k in range(3)]
X = np.asarray(RECORD["dataset"]["sources"][0]["array"]["values"])[:12]
Y = np.asarray(RECORD["dataset"]["y"]["values"])[:12]


def held_out(result):
    block = next(block["predictions"] for block in result.outcome["oof_averages"] if block["predictions"]["fold_id"] == "avg")
    rows = {unit["id"]: value[0] for unit, value in zip(block["unit_ids"], block["values"], strict=True)}
    return np.array([rows[f"r{i}"] for i in range(12)])


def predicted(result, x):
    return np.array(result.predict(x)["outputs"][0]["predictions"][0]["values"])[:, 0]


def by_hand(model, folds=FOLDS):
    out = np.empty(12)
    for train, held in folds:
        out[held] = np.ravel(model().fit(X[train], Y[train]).predict(X[held]))
    return out


def seeds(result):
    return [warning for warning in result.outcome["warnings"] if " received " in warning]


def received(result, operator):
    """The seeds that the fits of an operator received, and the parameters that took them."""
    fits = result._record["results"]["manifest"]["run"]["random_state"]["fits"]
    return [(fit["seed"], fit["received"]) for fit in fits if operator in json.dumps(fit)]


@pytest.mark.parametrize("steps, model", [
    ([StandardScaler(), PLSRegression(n_components=2)], lambda: make_pipeline(StandardScaler(), PLSRegression(n_components=2))),
    ([StandardScaler, {"model": Ridge(alpha=0.25)}], lambda: make_pipeline(StandardScaler(), Ridge(alpha=0.25))),
    # A whole pipeline, and a function that no JSON recipe can hold.
    ([make_pipeline(PCA(2), Ridge())], lambda: make_pipeline(PCA(2), Ridge())),
    ([FunctionTransformer(np.tanh), Ridge()], lambda: make_pipeline(FunctionTransformer(np.tanh), Ridge())),
    # A fixed seed is the one of the user, in each fold and in the refit.
    ([{"model": RandomForestRegressor(n_estimators=5, random_state=7)}], lambda: RandomForestRegressor(n_estimators=5, random_state=7)),
])
def test_a_recipe_gives_the_numbers_of_scikit_learn(steps, model):
    before, fitted = [repr(step) for step in steps], lambda: [name for step in steps for name in dir(step) if name.endswith("_") and name[0] != "_"]
    own = fitted()
    result = run_pipeline(RECORD, steps, host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(model), rtol=0, atol=1e-9)
    np.testing.assert_allclose(predicted(result, X), np.ravel(model().fit(X, Y).predict(X)), rtol=0, atol=1e-9)
    again = result.retrain(RECORD)
    np.testing.assert_allclose(predicted(again, X), predicted(result, X), rtol=0, atol=1e-9)
    # The objects of the caller stay unfitted.
    assert before == [repr(step) for step in steps] and own == fitted()


def test_a_retrain_on_other_rows_leaves_the_first_model_as_it_was():
    result = run_pipeline(RECORD, [StandardScaler(), Ridge(alpha=0.25)], host=SklearnHost())
    before, other = predicted(result, X), copy.deepcopy(RECORD)
    values = other["dataset"]["y"]["values"]
    values[:12] = [value * 2 + 1 for value in values[:12]]
    again = result.retrain(other)
    expected = make_pipeline(StandardScaler(), Ridge(alpha=0.25)).fit(X, 2 * Y + 1).predict(X)
    np.testing.assert_allclose(predicted(again, X), expected, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(predicted(result, X), before)


class PlainRidge:
    """A model that has no base class of scikit-learn."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, x, y):
        self.model_ = Ridge(self.alpha).fit(x, y)
        return self

    def predict(self, x):
        return self.model_.predict(x)


def spectra(**more):
    """24 spectra on six wavelengths without a constant step, beside the same samples on a master instrument."""
    nm, rng = np.array([1000.0, 1100, 1300, 1600, 2000, 2500]), np.random.default_rng(3)
    x = rng.uniform(1, 2, size=(24, 6))
    names = {"nir": x, **more}
    data = dataset(names, y=(x[:, 0] + x[:, 4]).tolist(), sample_ids=[f"s{row:02d}" for row in range(24)], representations=dict.fromkeys(names, "signal_1d"),
                   axis_units={name: {"wavelength": "nm"} for name in names}, axis_coordinates={name: {"wavelength": nm.tolist()} for name in names})
    return nm, x, data


def test_a_spectral_density_goes_to_wavenumbers_and_back():
    nm, x, data = spectra()
    there = roles.AxisUnitConversion(spectral_density=True)
    back = roles.AxisUnitConversion(source_unit="cm-1", target_unit="nm", spectral_density=True)
    for steps, values, unit, axis in (([there], x * nm**2 / 1e7, "cm-1", 1e7 / nm), ([there, back], x, "nm", nm)):
        result = run_pipeline(data, [KFold(3), *steps, Ridge()], host=SklearnHost())
        rows, = result.transform(dataset=data.to_dict())
        order = np.argsort(rows.sources[0]["coordinates"])
        assert rows.sources[0]["unit"] == unit
        np.testing.assert_allclose(np.array(rows.sources[0]["coordinates"])[order], np.sort(axis), rtol=1e-12)
        np.testing.assert_allclose(rows.values[:, order], values[:, np.argsort(axis)], rtol=1e-6)


@pytest.mark.parametrize("around", [lambda step: step, lambda step: {"feature_augmentation": [step, roles.SNV()]}])
def test_the_references_of_validation_rows_do_not_teach_their_model(around):
    """The rows 0 to 7 validate the first fold: other references for them change the other models only."""
    direct = {"class": "n4m:models.transfer.ds", "params": {"fit_inputs": {"target_source": 1}}}
    _, x, _ = spectra()
    master = x * 1.2 + np.random.default_rng(5).normal(size=x.shape) * 0.1
    moved = master.copy()
    moved[:8] += 50

    def folds(reference):
        result = RunResult(run_pipeline(spectra(master=reference)[2], [KFold(3), around(direct), Ridge()], host=SklearnHost()))
        return [result.filter(partition="val", fold_id=f"fold{fold}")[0]["y_pred"] for fold in range(3)]
    before, after = folds(master), folds(moved)
    np.testing.assert_array_equal(before[0], after[0])
    assert np.abs(before[1] - after[1]).max() > 0.01


def test_each_trial_of_a_sparse_group_pls_reads_the_groups_of_the_columns():
    _, _, data = spectra()

    def pls(groups, **more):
        inputs = {"fit_inputs": {"feature_groups": groups}} if groups else {}
        return {"model": {"class": "n4m:models.sparse.group_sparse_pls", "params": {"n_components": 1, **inputs, **more}}}
    search = {"sampler": "grid", "n_trials": 3, "model_params": {"keep_groups": [[0], [1], [2]]}}
    groups = [0, 0, 1, 1, 2, 2]
    result = RunResult(run_pipeline(data, [KFold(3), pls(groups) | {"finetune_params": search}], host=SklearnHost()))
    trials = result.searches[-1]["trials"]
    for kept, trial in enumerate(trials):
        alone = RunResult(run_pipeline(data, [KFold(3), pls(groups, keep_groups=[kept])], host=SklearnHost()))
        scores = [alone.filter(partition="val", fold_id=f"fold{fold}")[0]["val_score"] for fold in range(3)]
        assert trial["params"] == {"keep_groups": [kept]} and trial["score"] == pytest.approx(np.mean(scores), rel=1e-12)
    assert len({trial["score"] for trial in trials}) == 3
    with pytest.raises((RuntimeError, ValueError), match="requires fit input feature_groups"):
        run_pipeline(data, [KFold(3), pls(None) | {"finetune_params": search}], host=SklearnHost())


class Categories:
    """A sparse table that would fill the memory with its zeros."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        class Table(csr_matrix):
            def toarray(self, *_):
                raise AssertionError("the zeros were written")
        return Table((len(X), 10**9))


def test_a_sparse_table_that_fills_the_memory_is_refused():
    with pytest.raises((RuntimeError, ValueError), match="Categories gives a sparse table of [0-9]+ rows and 1000000000 columns, which needs [0-9]+ bytes"):
        run_pipeline(RECORD, [Categories(), Ridge()], host=SklearnHost())


def test_a_model_without_a_base_class_runs():
    result = run_pipeline(RECORD, [{"model": PlainRidge(0.25)}], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(lambda: Ridge(0.25)), atol=1e-12)



@pytest.mark.parametrize("steps", [
    [{"class": "n4m:preprocessing.scatter.snv"}, {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 2}}}],
    [StandardScaler(), Ridge(alpha=0.25)],
])
def test_a_matrix_of_numpy_predicts_as_its_rows_in_json(steps, monkeypatch):
    monkeypatch.delenv("NIRS4ALL_CORE_CLI", raising=False)
    model = run_pipeline(RECORD, steps, host=SklearnHost())
    expected = model.predict(X.tolist())["outputs"]
    # Another layout, a view with steps and other numbers are read as rows of float64.
    wide = np.repeat(X, 2, axis=0)
    for matrix in (X, np.asfortranarray(X), wide[::2]):
        assert model.predict(matrix)["outputs"] == expected
    whole = np.round(X * 100).astype("int32")
    assert model.predict(whole)["outputs"] == model.predict(whole.astype(float).tolist())["outputs"]
    hole = X.copy()
    hole[3, 1] = np.nan
    with pytest.raises((ValueError, RuntimeError), match="missing values|contains NaN"):
        model.predict(hole)
    with pytest.raises((ValueError, RuntimeError)):
        model.predict(X[:, :1])
    with pytest.raises((ValueError, RuntimeError), match="sample ids"):
        model.predict(X, sample_ids=["one"])


def test_each_generated_value_is_a_model():
    recipe = [{"_range_": [1, 3, 1], "param": "n_components", "model": PLSRegression}]
    result = run_pipeline(RECORD, recipe, host=SklearnHost())
    scores = [np.sqrt(np.mean((by_hand(lambda n=n: PLSRegression(n)) - Y) ** 2)) for n in (1, 2, 3)]
    selection, = result.outcome["execution_bundle"]["selections"].values()
    np.testing.assert_allclose([row["score"] for row in selection["ranked_candidates"]], sorted(scores), rtol=0, atol=1e-9)


@pytest.mark.parametrize("step", [RFE(Ridge(), n_features_to_select=2), make_pipeline(StandardScaler(), RFE(Ridge(), n_features_to_select=2)),
                                  make_pipeline(FunctionTransformer(np.tanh), RFE(Ridge(), n_features_to_select=2))], ids=["RFE", "pipeline", "function"])
def test_a_model_that_also_transforms_is_a_step_in_a_choice(step):
    """Beside a transformer, or when the recipe says so. It ran as one more final model."""
    result = run_pipeline(RECORD, [{"_or_": [step, MinMaxScaler()]}, Ridge()], host=SklearnHost())
    scores = [np.sqrt(np.mean((by_hand(lambda first=first: make_pipeline(first, Ridge())) - Y) ** 2)) for first in (step, MinMaxScaler())]
    selection, = result.outcome["execution_bundle"]["selections"].values()
    np.testing.assert_allclose([row["score"] for row in selection["ranked_candidates"]], sorted(scores), rtol=0, atol=1e-9)
    declared = run_pipeline(RECORD, [{"preprocessing": step}, Ridge()], host=SklearnHost())
    np.testing.assert_allclose(held_out(declared), by_hand(lambda: make_pipeline(step, Ridge())), rtol=0, atol=1e-9)


def test_a_splitter_of_scikit_learn_gives_the_folds():
    record = json.loads(json.dumps(RECORD))
    record["fold_ids"] = [None] * 14
    result = run_pipeline(record, [KFold(4, shuffle=True, random_state=3), Ridge()], host=SklearnHost())
    folds = KFold(4, shuffle=True, random_state=3).split(X)
    np.testing.assert_allclose(held_out(result), by_hand(Ridge, folds), rtol=0, atol=1e-9)
    # Its place among the steps does not matter, because it reads no spectra.
    scaled = [run_pipeline(record, steps, host=SklearnHost()) for steps in ([KFold(3), StandardScaler(), Ridge()], [StandardScaler(), KFold(3), Ridge()])]
    np.testing.assert_array_equal(held_out(scaled[0]), held_out(scaled[1]))
    # A splitter by distances reads the spectra after the steps before it.
    split = {"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}}
    after = held_out(run_pipeline(record, [StandardScaler(), split, Ridge()], host=SklearnHost()))
    folds = pytest.importorskip("n4m.roles").SPXYFold(n_splits=3).split(StandardScaler().fit_transform(X[:12]), Y[:12])
    np.testing.assert_allclose(after, by_hand(lambda: make_pipeline(StandardScaler(), Ridge()), folds), rtol=0, atol=1e-9)
    # The seed of the run reaches a splitter that has none.
    result = run_pipeline(record, [KFold(4, shuffle=True), Ridge(random_state=0)], host=SklearnHost())
    assert received(result, "KFold") == [(91, ["random_state"])]
    with pytest.raises(ValueError, match="GroupKFold.*group"):
        run_pipeline(record, [GroupKFold(3), Ridge()], host=SklearnHost())


class ByFirstBand:
    """A splitter of the user, without `get_n_splits` and without `groups`."""

    seen = []

    def split(self, X, y=None):
        self.seen.append(np.array(X))
        order = np.argsort(X[:, 0])
        for held in np.array_split(order, 3):
            yield np.setdiff1d(order, held), held


def test_a_splitter_needs_the_method_split_only():
    """It reads the steps before it, and not those after it."""
    record = json.loads(json.dumps(RECORD))
    record["fold_ids"] = [None] * 14
    ByFirstBand.seen.clear()
    result = run_pipeline(record, [StandardScaler(), ByFirstBand(), PCA(2), Ridge()], host=SklearnHost())
    scaled, = ByFirstBand.seen
    np.testing.assert_allclose(scaled, StandardScaler().fit_transform(X[:12]), atol=1e-12)
    folds = list(ByFirstBand().split(scaled))
    np.testing.assert_allclose(held_out(result), by_hand(lambda: make_pipeline(StandardScaler(), PCA(2), Ridge()), folds), rtol=0, atol=1e-9)
    assert not SklearnHost().owns("a text has a method split too")


def test_a_splitter_that_reads_no_feature_can_follow_the_scaler():
    data = json.loads(json.dumps(RECORD))
    data["fold_ids"] = [None] * len(data["fold_ids"])
    splitter = KFold(3, shuffle=True, random_state=4)
    result = run_pipeline(data, [StandardScaler(), splitter, Ridge(alpha=0.25)], host=SklearnHost())
    model = make_pipeline(StandardScaler(), Ridge(alpha=0.25))
    np.testing.assert_allclose(held_out(result), by_hand(lambda: model, splitter.split(X)), rtol=1e-10)


def test_a_class_of_n4m_is_written_by_its_name():
    from nirs4all_core.methods import UnsupportedRecipe

    def refuse(operator):
        raise AssertionError(operator)

    snv, sparse = "n4m:preprocessing.scatter.snv", roles.SavitzkyGolay(window_length=7)
    named = {"class": "n4m:preprocessing.derivatives.savitzky_golay", "params": {"window_length": 7}}
    assert write_recipe([roles.SNV, roles.SNV(), "n4m.roles.SNV", sparse], refuse) == [snv, snv, snv, named]
    kennard = roles.KennardStone(test_size=0.25)
    assert write_recipe([kennard], refuse) == [{"class": "n4m:splitters.kennard_stone", "params": {"test_size": 0.25}}]
    with pytest.raises(UnsupportedRecipe, match="n4m.roles"):
        write_recipe([type("Local", (), {"__module__": "n4m.somewhere"})], refuse)


SHORT_NAMES = {
    "SNV": "preprocessing.scatter.snv", "SavitzkyGolay": "preprocessing.derivatives.savitzky_golay", "PLS": "models.pls.pls_regression",
    "PLSRegression": "models.pls.pls_regression", "SimplePLS": "models.pls.pls_fit_simple", "LSNV": "preprocessing.scatter.local_snv",
    "CorrelationWeightedSNV": "preprocessing.scatter.correlation_weighted_snv", "RNV": "preprocessing.scatter.robust_snv",
    "AreaNormalization": "preprocessing.scatter.area_normalization", "Detrend": "preprocessing.baselines.detrend", "MSC": "preprocessing.scatter.msc",
    "EMSC": "preprocessing.scatter.emsc", "SPA": "selection.spa", "RidgePLS": "models.regularized.ridge_pls", "RobustPLS": "models.regularized.robust_pls",
    "CPPLS": "models.pls.cppls", "SparseSIMPLS": "models.sparse.sparse_simpls", "ECR": "models.specialized.ecr",
    "ContinuumRegression": "models.regularized.continuum_regression", "MIRPLS": "models.multiblock.mir_pls",
    "FusedSparsePLS": "models.sparse.fused_sparse_pls", "BaggingPLS": "models.ensembles.bagging_pls", "BoostingPLS": "models.ensembles.boosting_pls",
    "RandomSubspacePLS": "models.ensembles.random_subspace_pls", "NPLS": "models.specialized.tensor_pls", "MBPLS": "models.multiblock.mb_pls",
    "KennardStone": "splitters.kennard_stone", "SPXY": "splitters.spxy", "SparsePLSDA": "models.sparse.sparse_pls_da",
    "AomChainScores": "aom_pop.aom_chain_scores", "LinearRidgeGrid": "aom_pop.linear_ridge_grid",
    "ComponentwiseBoosting": "models.ensembles.componentwise_boosting", "MBPLSStandardizedSIMPLS": "models.multiblock.mb_pls_standardized_simpls",
    "KernelRosipalTrejo": "models.pls.kernel_rosipal_trejo", "AxisUnitConversion": "preprocessing.resampling.axis_unit_conversion",
    "FromKubelkaMunk": "preprocessing.signal_conversion.from_kubelka_munk", "EnplsFs": "selection.enpls_fs",
    "ReflectanceFromReferences": "preprocessing.signal_conversion.reflectance_from_references", "IntervalSelect": "selection.interval_select",
    "SpliceCorrection": "preprocessing.signal_conversion.splice_correction", "SwpaPLS": "selection.swpa_pls",
}


@pytest.mark.parametrize("name", SHORT_NAMES)
def test_a_short_name_of_n4m_stands_for_its_method(name):
    def outcome(operator):
        model = SHORT_NAMES[name].startswith("models.") or name == "LinearRidgeGrid"
        recipe = [{"model": operator}] if model else [operator, {"model": Ridge()}]
        try:
            result = run_pipeline(RECORD, recipe if name in ("KennardStone", "SPXY") else [{"split": KFold(3)}, *recipe], host=SklearnHost())
            return result.outcome["oof_averages"]
        except (RuntimeError, ValueError) as error:  # Some need another input, such as the reference spectra.
            return str(error)

    assert outcome(f"n4m.{name}") == outcome(f"n4m:{SHORT_NAMES[name]}")


def test_the_groups_of_bands_are_a_parameter_of_the_short_name():
    model = {"class": "n4m.GroupSparsePLS", "params": {"n_components": 1, "group_assignment": [0, 0, 1]}}
    written = {"model": {"class": "n4m:models.sparse.group_sparse_pls", "params": {"n_components": 1}}, "fit_inputs": {"feature_groups": [0, 0, 1]}}
    short, full = (run_pipeline(RECORD, [KFold(3), step], host=SklearnHost()) for step in ({"model": model}, written))
    np.testing.assert_array_equal(held_out(short), held_out(full))


def test_a_tuple_of_two_numbers_is_a_range_and_the_choices_of_a_search_are_values():
    def written(values):
        recipe = [{"model": "n4m:models.pls", "finetune_params": {"model_params": {"choices": values, "inner": {"k": values}}}}]
        params = write_recipe(recipe, None)[0]["finetune_params"]["model_params"]
        assert params["choices"] == params["inner"]["k"]
        return json.loads(json.dumps(params["choices"]))

    whole = {"type": "int", "low": 1, "high": 6}
    assert written((1, 6)) == written((np.int64(1), np.int64(6))) == whole
    assert written((np.float64(0.5), 2)) == {"type": "float", "low": 0.5, "high": 2}
    assert written(("int", 1, 6)) == ["int", 1, 6]
    assert written([1, 6]) == [1, 6]
    assert written((True, False)) == [True, False]
    assert written({"type": "categorical", "choices": (1, 6)}) == {"type": "categorical", "choices": [1, 6]}
    tuples = {"type": "sorted_tuple", "low": 0.0, "high": 1.0}
    assert written({**tuples, "length": (2, 4)}) == {**tuples, "length": {"type": "int", "low": 2, "high": 4}}


def test_a_tuple_inside_a_training_setting_is_a_value_beside_a_searched_one():
    recipe = [{"model": "n4m:models.pls", "finetune_params": {
        "model_params": {"n_components": [1, 2]}, "train_params": {"optimizer": {"betas": (0.9, 0.999)}, "rate": (0.1, 1.0)}}}]
    params = write_recipe(recipe, None)[0]["finetune_params"]["train_params"]
    assert params == {"optimizer": {"betas": {"tuple": [0.9, 0.999]}}, "rate": {"type": "float", "low": 0.1, "high": 1.0}}


def test_a_classifier_gives_its_probabilities():
    result = run_pipeline(CLASSES, [RandomForestClassifier(n_estimators=5, random_state=1)], host=SklearnHost())
    y = np.asarray(CLASSES["dataset"]["y"]["values"])[:12]
    model = RandomForestClassifier(n_estimators=5, random_state=1).fit(X, y)
    answer = result.predict(X)
    np.testing.assert_array_equal(np.array(answer["outputs"][0]["predictions"][0]["values"])[:, 0], model.predict(X))
    block, = answer["classification_probabilities"]
    np.testing.assert_allclose(block["values"], model.predict_proba(X), rtol=0, atol=1e-12)


def test_a_fold_model_gives_no_probability_to_a_class_that_it_never_saw():
    """The rows r0, r5 and r10 have the class 2, and one fold holds them all out."""
    record, held = copy.deepcopy(CLASSES), [0, 5, 10, 1]
    record["fold_ids"] = ["f0" if row in held else f"f{1 + row % 2}" for row in range(12)] + [None] * 2
    y = np.asarray(record["dataset"]["y"]["values"])[:12]
    result = run_pipeline(record, [LogisticRegression()], host=SklearnHost())
    row, = RunResult(result).predictions.filter_predictions(fold_id="fold0", partition="val")
    train = np.setdiff1d(np.arange(12), held)
    expected = LogisticRegression().fit(X[train], y[train]).predict_proba(X[sorted(held)])
    places = np.asarray(row["sample_indices"])
    np.testing.assert_allclose(np.asarray(row["y_proba"])[np.argsort(places)], np.column_stack([np.zeros(4), expected]), rtol=0, atol=1e-9)


@pytest.mark.parametrize("names", [["no", "yes"], ["b", "c", "a"], [0, 1, 2, 3]], ids=["two", "three", "four"])
def test_a_stack_of_classifiers_equals_that_of_scikit_learn(names):
    """The last model learns from every probability, and with two classes from that of the second one."""
    codes, rng = np.arange(90) % len(names), np.random.default_rng(0)
    x, y = np.eye(len(names), 6)[codes] * 1.7 + rng.normal(size=(90, 6)), np.array(names)[codes]
    folds = list(StratifiedKFold(3, shuffle=True, random_state=1).split(x, y))
    ids, label = [f"s{row:02d}" for row in range(90)], np.empty(90, dtype=object)
    for number, (_, held) in enumerate(folds):
        label[held] = f"f{number}"
    record = copy.deepcopy(CLASSES)
    record |= {"origin_ids": ids, "fold_ids": label.tolist()}
    inner = record["dataset"]
    kind = "int64" if y.dtype.kind == "i" else "<U3"
    inner |= {"sample_ids": ids, "y": {"dtype": kind, "shape": [90], "values": y.tolist()}, "partitions": {"dtype": "<U5", "shape": [90], "values": ["train"] * 90}}
    inner["sources"][0] |= {"sample_ids": ids, "array": {"dtype": "float64", "shape": [90, 6], "values": x.tolist()}}
    bases = [GaussianNB(), LogisticRegression(C=0.3, max_iter=2000)]
    last = LogisticRegression(C=0.7, max_iter=2000)
    result = run_pipeline(record, [{"branch": [[model] for model in bases]}, {"merge": "predictions"}, last], host=SklearnHost())
    new = rng.normal(size=(20, 6)) + 0.8
    block, = result.predict(new)["classification_probabilities"]
    named = [(str(place), model) for place, model in enumerate(bases)]
    expected = StackingClassifier(named, last, cv=folds, stack_method="predict_proba").fit(x, y).predict_proba(new)
    np.testing.assert_allclose(block["values"], expected, rtol=0, atol=1e-9)


def test_a_stored_stacking_classifier_keeps_its_probabilities(tmp_path):
    record = copy.deepcopy(CLASSES)
    inner = record["dataset"]
    x, y = np.array(inner["sources"][0]["array"]["values"]), np.array(inner["y"]["values"])
    test = np.array(inner["partitions"]["values"]) == "test"
    model = StackingClassifier([("a", GaussianNB()), ("b", LogisticRegression())], LogisticRegression(C=0.7), cv=2)
    run_pipeline(record, [model], host=SklearnHost(), run_id="run:stack", workspace=tmp_path / "workspace")
    with open_workspace(tmp_path / "workspace") as workspace:
        row, = workspace.predictions().filter_predictions(partition="test", fold_id="final")
    expected = clone(model).fit(x[~test], y[~test])
    np.testing.assert_allclose(row["y_proba"], expected.predict_proba(x[test]), rtol=0, atol=1e-12)
    assert row["sample_ids"] == [name for name, held in zip(inner["sample_ids"], test) if held]
    np.testing.assert_array_equal(row["sample_indices"], np.flatnonzero(test))
    np.testing.assert_array_equal(row["y_true"], y[test])
    np.testing.assert_array_equal(row["y_pred"], expected.predict(x[test]))


def test_a_stacking_estimator_without_a_final_model_is_a_model():
    stacking = StackingRegressor([("a", Ridge()), ("b", PLSRegression(2))])
    assert not hasattr(stacking, "predict") and hasattr(stacking, "transform")
    result = run_pipeline(RECORD, [stacking], host=SklearnHost())
    np.testing.assert_allclose(predicted(result, X), clone(stacking).fit(X, Y).predict(X), rtol=0, atol=1e-9)
    # A pipeline of transformers stays a transformer.
    run_pipeline(RECORD, [make_pipeline(StandardScaler()), Ridge()], host=SklearnHost())


def test_a_run_without_a_seed_is_repeated_and_says_the_seeds():
    recipe = [StandardScaler(), make_pipeline(PCA(2, svd_solver="randomized"), RandomForestRegressor(n_estimators=5))]
    first, second = (run_pipeline(RECORD, recipe, host=SklearnHost()) for _ in range(2))
    np.testing.assert_array_equal(held_out(first), held_out(second))
    np.testing.assert_array_equal(predicted(first, X), predicted(second, X))
    notice, = seeds(first)
    assert notice.startswith("no random_state given: seed 91 used for the run; each fit of `python:")
    fits = first._record["results"]["manifest"]["run"]["random_state"]["fits"]
    assert fits[0]["received"] == ["pca__random_state", "randomforestregressor__random_state"]
    seeded = {"pipeline": recipe, "root_seed": 5}
    other = run_pipeline(RECORD, {"schema": "dag-ml.pipeline-dsl.v1", "dsl": seeded}, host=SklearnHost())
    assert not np.array_equal(held_out(first), held_out(other))


class GlobalNoise(TransformerMixin, BaseEstimator):
    """Draws from the generator of NumPy, as code without `random_state` does."""

    def fit(self, X, y=None):
        self.weights_ = np.random.rand(X.shape[1])
        return self

    def transform(self, X):
        return X * self.weights_


def test_a_global_generator_is_seeded_then_put_back():
    np.random.seed(123)
    expected = np.random.RandomState(123).rand()
    first = run_pipeline(RECORD, [GlobalNoise(), Ridge(random_state=0)], host=SklearnHost())
    assert np.random.rand() == expected
    second = run_pipeline(RECORD, [GlobalNoise(), Ridge(random_state=0)], host=SklearnHost())
    np.testing.assert_array_equal(held_out(first), held_out(second))
    assert "GlobalNoise` received" in seeds(first)[0] and all("global NumPy generator" in names for _, names in received(first, "GlobalNoise"))


class Broken(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        raise KeyError("no such column")

    def predict(self, X):
        return X[:, 0]


class BrokenNoise(GlobalNoise):
    def transform(self, X):
        raise RuntimeError("no transform")


def test_a_run_that_fails_puts_the_global_generator_back():
    np.random.seed(123)
    with pytest.raises(ValueError, match="no transform"):
        run_pipeline(RECORD, [BrokenNoise(), Ridge()], host=SklearnHost())
    assert np.random.rand() == np.random.RandomState(123).rand()


def test_an_error_of_the_library_keeps_its_text():
    with pytest.raises(ValueError, match=r"PLSRegression` failed in Fit at step `model:compat.0`, fold `fold:declared:0`: ValueError: `n_components` upper bound"):
        run_pipeline(RECORD, [PLSRegression(n_components=50)], host=SklearnHost())
    with pytest.raises(ValueError, match="Broken` failed in Fit .*KeyError: 'no such column'"):
        run_pipeline(RECORD, [Broken()], host=SklearnHost())
    # A choice goes on without parameters that the data refuse, not without a broken model.
    result = run_pipeline(RECORD, [{"model": {"_or_": [PLSRegression(n_components=50), Ridge()]}}], host=SklearnHost())
    assert any("upper bound" in warning for warning in result.outcome["warnings"])


class FailsAtTheSecondFit(Ridge):
    """Keeps count in a list that its copies share."""

    fits: list = []
    error: Exception = RuntimeError()

    def fit(self, X, y, sample_weight=None):
        self.fits.append(len(X))
        if len(self.fits) == 2:
            raise self.error
        return super().fit(X, y, sample_weight=sample_weight)


@pytest.mark.parametrize("error", [RuntimeError("the input tensor has the wrong shape"), ValueError("too few rows")])
def test_the_models_that_ended_stay_when_another_one_fails(error, tmp_path, monkeypatch):
    monkeypatch.setattr(FailsAtTheSecondFit, "fits", [])
    monkeypatch.setattr(FailsAtTheSecondFit, "error", error)
    (run,) = run_pipelines([{"dataset": RECORD}], [[Ridge(), FailsAtTheSecondFit()]], host=SklearnHost(), workspace=tmp_path / "workspace")
    assert any(str(error) in warning for warning in run.outcome["warnings"])
    expected = Ridge().fit(X, Y).predict(X)
    np.testing.assert_allclose(predicted(run, X), expected, rtol=1e-9)
    with open_workspace(tmp_path / "workspace") as workspace:
        (row,) = workspace.predictions().filter_predictions(partition="val", fold_id="avg")
        assert row["model_name"] == "Ridge"
        path = workspace.export_model(row["run_id"], tmp_path / "model.n4a")
    np.testing.assert_allclose(predicted(NativePipeline.load(path, host=SklearnHost()), X), expected, rtol=1e-9)


@pytest.mark.parametrize("error", [RuntimeError("CUDA out of memory"), RuntimeError("DefaultCPUAllocator: can't allocate memory"), ValueError("Unable to allocate 3 GiB"), KeyError("no such column"), RecursionError("too deep")])
def test_an_error_that_is_not_about_the_rows_stops_the_run(error, monkeypatch):
    monkeypatch.setattr(FailsAtTheSecondFit, "fits", [])
    monkeypatch.setattr(FailsAtTheSecondFit, "error", error)
    with pytest.raises(ValueError, match=str(error.args[0])):
        run_pipelines([{"dataset": RECORD}], [[Ridge(), FailsAtTheSecondFit()]], host=SklearnHost())


@pytest.mark.parametrize(("steps", "message"), [
    ([MDS(n_components=2), Ridge()], "sklearn.manifold.*MDS"),
    ([{"y_processing": Normalizer()}, Ridge()], "Normalizer.*it has no inverse"),
])
def test_a_step_that_cannot_answer_for_new_rows_is_refused_before_any_fit(steps, message, monkeypatch):
    for operator, method in ((MDS, "fit_transform"), (MDS, "fit"), (Normalizer, "fit"), (Ridge, "fit")):
        monkeypatch.setattr(operator, method, lambda *args, **options: pytest.fail("nothing must fit"))
    with pytest.raises(ValueError, match=message):
        run_pipeline(RECORD, steps, host=SklearnHost())


def test_the_refusals_name_the_operator(tmp_path, monkeypatch):
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": ["sklearn.linear_model.Ridge"]}
    with pytest.raises((RuntimeError, ValueError), match="sklearn.linear_model.Ridge.* has no host for the operators of another library"):
        run_pipeline(RECORD, recipe)
    with pytest.raises(ValueError, match="the `python` host does not have it"):
        run_pipeline(RECORD, ["sklearn.linear_model.NoSuchModel"], host=SklearnHost())
    with pytest.raises(ValueError, match="windw_length.* it has: window_length, polyorder"):
        run_pipeline(RECORD, [{"class": "n4m:preprocessing.derivatives.savitzky_golay", "params": {"windw_length": 5}}, Ridge()], host=SklearnHost())
    # A module that needs an absent package names the package.
    (tmp_path / "own_models.py").write_text("import nowhere_package\nclass Model: pass\n")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ValueError, match="No module named 'nowhere_package'"):
        run_pipeline(RECORD, ["own_models.Model"], host=SklearnHost())


class Mapped(TransformerMixin, BaseEstimator):
    """Gives `change` of the rows that it receives."""

    def __init__(self, change=None):
        self.change = change

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.change(X)


class MappedModel(RegressorMixin, BaseEstimator):
    """Predicts `change` of the first column."""

    def __init__(self, change=None):
        self.change = change

    def fit(self, X, y):
        return self

    def predict(self, X):
        return self.change(X)[:, 0]


def without_the_last_row(X):
    return X[:-1]


def with_a_missing_value(X):
    return np.where(X == X.max(), np.nan, X)


@pytest.mark.parametrize(
    ("change", "step", "model"),
    [
        (without_the_last_row, r"Mapped` returned 7 rows for 8 in Transform", r"MappedModel` returned 3 rows for 4 in Predict"),
        (with_a_missing_value, r"Ridge` failed in Fit at step `model:compat.1`.*Input X contains NaN", r"`model:compat.0` emitted non-finite prediction values"),
    ],
)
def test_an_operator_that_loses_rows_or_values_is_refused_by_its_name(change, step, model):
    with pytest.raises(ValueError, match=step):
        run_pipeline(RECORD, [Mapped(change), Ridge()], host=SklearnHost())
    with pytest.raises(ValueError, match=model):
        run_pipeline(RECORD, [MappedModel(change)], host=SklearnHost())


def test_a_stored_model_needs_its_host(tmp_path):
    path = run_pipeline(RECORD, [Ridge()], host=SklearnHost()).export(tmp_path / "model.json")
    with pytest.raises((RuntimeError, ValueError), match="needs a `python` host that has it"):
        NativePipeline.load(path).predict(X)


def test_a_list_is_a_tuple_where_the_operator_has_one():
    """JSON has no tuple, and scikit-learn refuses a list as `feature_range`."""
    ranges = [(0, 2), (0, 5)]
    expected = [by_hand(lambda ends=ends: make_pipeline(MinMaxScaler(ends), Ridge())) for ends in ranges]
    for values in (ranges, [list(ends) for ends in ranges]):
        for ends, held in zip(values, expected, strict=True):
            step = {"class": "python:sklearn.preprocessing.MinMaxScaler", "params": {"feature_range": ends}}
            np.testing.assert_allclose(held_out(run_pipeline(RECORD, [step, Ridge()], host=SklearnHost())), held, rtol=1e-9)
        sweep = {"class": "python:sklearn.preprocessing.MinMaxScaler", "_grid_": {"feature_range": values}}
        warnings = run_pipeline(RECORD, [sweep, Ridge()], host=SklearnHost()).outcome["warnings"]
        assert not any("failed" in warning for warning in warnings)


def test_a_number_keeps_its_type():
    # For max_samples, 1.0 is all rows and 1 is one row.
    host = SklearnHost()
    recipe = host.recipe(RandomForestRegressor(max_samples=1.0))
    made = host._make(recipe["class"].removeprefix("python:"), json.loads(json.dumps(recipe["params"])))
    assert repr(made.max_samples) == "1.0"
    generated = run_pipeline(RECORD, pipeline=[{"_range_": [1, 3], "param": "max_depth", "model": DecisionTreeRegressor(random_state=1)}], host=host)
    assert len(generated.outcome["oof_averages"]) >= 1


class Bent(TransformerMixin, BaseEstimator):
    """Named arguments, and one that goes to the parent class."""

    def __init__(self, power=1.0):
        self.power = power

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X**self.power


class PassedOn(Bent):
    def __init__(self, label="a", **kwargs):
        super().__init__(**kwargs)
        self.label = label


class KeptTogether(Bent):
    def __init__(self, label="a", **kwargs):
        self.label, self.kwargs = label, kwargs

    def transform(self, X):
        return X ** self.kwargs["power"]


class OpenOptions(RegressorMixin, BaseEstimator):
    """Its parameters are all in ``**options``, as many of LightGBM are."""

    def __init__(self, **options):
        self.options = options

    def get_params(self, deep=True):
        return {"alpha": 1.0, **self.options}

    def fit(self, X, y):
        self.model_ = Ridge(**self.get_params()).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class Doubled(BaseEstimator):
    """A model that does not say what it learns."""

    def fit(self, X, y):
        self.model_ = LogisticRegression().fit(X, y) if set(np.unique(y)) <= {0, 1} else Ridge().fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class Power(IntEnum):
    CUBE = 3


class ByMember(Bent):
    def transform(self, X):
        return X**3 if self.power is Power.CUBE else X


@pytest.mark.parametrize("place", ["alone", "pipeline"])
@pytest.mark.parametrize("step", [PassedOn(power=3.0), KeptTogether(power=3.0), ByMember(Power.CUBE)], ids=lambda step: type(step).__name__)
def test_no_setting_of_an_object_is_lost(step, place):
    recipe = [step, Ridge(2.0)] if place == "alone" else [make_pipeline(step, Ridge(2.0))]
    result = run_pipeline(RECORD, recipe, host=SklearnHost())
    cubed = lambda: make_pipeline(FunctionTransformer(lambda x: x**3), Ridge(2.0))  # noqa: E731
    np.testing.assert_allclose(held_out(result), by_hand(cubed), rtol=1e-9)
    np.testing.assert_allclose(predicted(result, X), cubed().fit(X, Y).predict(X), rtol=1e-9)


def test_parameters_that_a_class_takes_through_kwargs_are_used():
    result = run_pipeline(RECORD, [OpenOptions(alpha=500.0)], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(lambda: Ridge(500.0)), rtol=1e-9)
    assert SklearnHost().reference(OpenOptions(alpha=500.0))["params"] == {"alpha": 500.0}


def test_an_argument_kept_under_another_name_is_refused():
    class Renamed(Bent):
        def __init__(self, power=1.0):
            self.p = power

    with pytest.raises(ValueError, match="Renamed does not keep its argument 'power'.*Write self.power = power"):
        SklearnHost().reference(Renamed(3.0))


def test_the_target_gives_the_task_of_a_model_that_declares_none():
    assert SklearnHost()._describe(f"{__name__}.Doubled")["roles"] == ["regressor", "classifier"]
    assert SklearnHost()._describe("sklearn.linear_model.Ridge")["roles"] == ["regressor"]
    assert "as_regressor." in SklearnHost().reference(GridSearchCV(Ridge(), {"alpha": [1.0]}))["class"]


def test_a_selector_with_predict_is_a_step_beside_a_transformer():
    selector = RFE(Ridge(), n_features_to_select=2)
    choices = run_pipeline(RECORD, [{"_or_": [selector, StandardScaler()]}, Ridge()], host=SklearnHost())
    written = run_pipeline(RECORD, [{"preprocessing": selector}, Ridge()], host=SklearnHost())
    np.testing.assert_allclose(held_out(written), by_hand(lambda: make_pipeline(RFE(Ridge(), n_features_to_select=2), Ridge())), rtol=0, atol=1e-9)
    kept = [by_hand(lambda step=step: make_pipeline(step, Ridge())) for step in (selector, StandardScaler())]
    assert any(np.allclose(held_out(choices), one, rtol=0, atol=1e-9) for one in kept)
    with pytest.warns(UserWarning, match="RFE has `predict`, so it runs as a model of its own"):
        SklearnHost().recipe([selector, Ridge()])


def test_a_dictionary_keeps_the_type_of_its_keys():
    host = SklearnHost()
    recipe = host.recipe([{"model": LogisticRegression(class_weight={0: 1.0, 1: 40.0})}])
    params = recipe[0]["model"]["params"]
    assert params == {"class_weight": {"dict": [[0, 1.0], [1, 40.0]]}}
    assert SklearnHost()._make("sklearn.linear_model.LogisticRegression", params).class_weight == {0: 1.0, 1: 40.0}
    # A recipe sorts the keys of an object. The written order can mean something, such as the place of a source.
    params = json.loads(json.dumps(host.reference(LogisticRegression(class_weight={"wet": 2.0, "dry": 1.0}))["params"], sort_keys=True))
    assert list(SklearnHost()._make("sklearn.linear_model.LogisticRegression", params).class_weight) == ["wet", "dry"]


def test_a_key_beside_the_class_of_an_object_is_refused():
    inner = {"class": "python:sklearn.linear_model.Ridge", "alpha": 5.0}
    with pytest.raises(ValueError, match="`alpha` has no effect beside `class: python:sklearn.linear_model.Ridge`"):
        SklearnHost()._make("sklearn.feature_selection.SelectFromModel", {"estimator": inner})


def test_an_infinite_parameter_is_written():
    selector = SelectFromModel(Ridge(), threshold=-np.inf, max_features=2)
    written = json.loads(json.dumps(SklearnHost().reference(selector), allow_nan=False))
    assert SklearnHost()._make(written["class"].removeprefix("python:"), written["params"]).threshold == -np.inf
    result = run_pipeline(RECORD, [selector, Ridge()], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(lambda: make_pipeline(clone(selector), Ridge())), rtol=0, atol=1e-9)


def test_a_search_replaces_a_parameter_without_default():
    space = {"engine": "n4m", "n_trials": 3, "seed": 3, "model_params": {"max_depth": {"type": "int", "low": 1, "high": 4}}}
    result = run_pipeline(RECORD, pipeline=[{"model": DecisionTreeRegressor(random_state=1), "finetune_params": space}], host=SklearnHost())
    assert np.isfinite(held_out(result)).all()


class Shift(TransformerMixin, BaseEstimator):
    """Adds one draw to each row."""

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X + np.random.RandomState(self.random_state).normal(size=(len(X), 1))


def test_a_transformer_makes_copies_of_the_training_rows():
    recipe = [{"sample_augmentation": {"transformers": [Shift()], "count": 2, "random_state": 3}}, Ridge()]
    first, second = (run_pipeline(RECORD, recipe, host=SklearnHost()) for _ in range(2))
    np.testing.assert_array_equal(held_out(first), held_out(second))
    assert not np.allclose(held_out(first), by_hand(Ridge))
    plain = [{"sample_augmentation": {"transformers": [FunctionTransformer(np.copy)], "count": 2}}, Ridge()]
    result = run_pipeline(RECORD, plain, host=SklearnHost())
    copies = by_hand(lambda: Ridge(alpha=1 / 3))
    # Three equal rows weigh as one row with a third of the penalty.
    np.testing.assert_allclose(held_out(result), copies, rtol=0, atol=1e-9)


class Largest(BaseEstimator):
    """Marks the rows whose target is above a share of the largest one."""

    def __init__(self, share=0.9):
        self.share = share

    def fit(self, X, y=None):
        self.limit_ = self.share * np.max(y)
        return self

    def get_mask(self, X, y=None):
        return np.ravel(y) <= self.limit_


def test_a_filter_written_in_python_removes_training_rows():
    result = run_pipeline(RECORD, [{"exclude": Largest()}, Ridge()], host=SklearnHost())
    folds = [([row for row in train if Y[row] <= 0.9 * Y[train].max()], held) for train, held in FOLDS]
    assert any(len(kept) < len(train) for (kept, _), (train, _) in zip(folds, FOLDS, strict=True))
    np.testing.assert_allclose(held_out(result), by_hand(Ridge, folds), rtol=0, atol=1e-9)
    several = run_pipeline(RECORD, [{"exclude": [Largest(), Largest(share=0.5)]}, Ridge()], host=SklearnHost())
    folds = [([row for row in train if Y[row] <= 0.5 * Y[train].max()], held) for train, held in FOLDS]
    np.testing.assert_allclose(held_out(several), by_hand(Ridge, folds), rtol=0, atol=1e-9)


class SeesTargets(BaseEstimator):
    """Keeps the shape of the targets of each fit, or fails."""

    shapes: list[tuple[int, ...]] = []

    def __init__(self, fails=False):
        self.fails = fails

    def fit(self, X, y=None):
        if self.fails:
            raise ValueError("insufficient data")
        self.shapes.append(np.shape(y))
        return self

    def get_mask(self, X, y=None):
        return np.ones(len(X), dtype=bool)


@pytest.mark.parametrize("keyword", ["exclude", "tag"])
def test_a_filter_reads_two_targets_as_a_matrix_and_its_error_names_it(keyword):
    record = copy.deepcopy(RECORD)
    values = np.column_stack([np.ravel(record["dataset"]["y"]["values"]), np.arange(14.0)])
    record["dataset"]["y"] |= {"values": values.tolist(), "shape": [14, 2]}
    record["dataset"]["target_names"] = ["a", "b"]
    SeesTargets.shapes.clear()
    run_pipeline(record, [{keyword: SeesTargets()}, Ridge()], host=SklearnHost())
    assert sorted(SeesTargets.shapes) == [(8, 2)] * 3 + [(12, 2)]
    with pytest.raises(ValueError, match="SeesTargets.*insufficient data"):
        run_pipeline(record, [{keyword: SeesTargets(fails=True)}, Ridge()], host=SklearnHost())


class Marked(BaseEstimator):
    """Leaves out the rows with these values of the first column."""

    def __init__(self, values=()):
        self.values = values

    def fit(self, X, y=None):
        return self

    def get_mask(self, X, y=None):
        return ~np.isin(X[:, 0], self.values)


@pytest.mark.parametrize("splitter", [KFold(2), GroupKFold(2)], ids=lambda splitter: type(splitter).__name__)
def test_the_scans_of_a_specimen_stay_together_when_a_filter_leaves_some_out(splitter):
    specimen = np.array([0, 1, 0, 2, 1, 3, 2, 0, 3, 1, 4, 4])
    record = without_folds()
    record["origin_ids"] = [f"leaf{number}" for number in [*specimen, 5, 6]]
    recipe = [
        {"exclude": Marked(X[[1, 3], 0].tolist())},
        {"sample_augmentation": {"transformers": [FunctionTransformer(np.copy)], "count": 1}},
        splitter, Ridge(),
    ]
    result = run_pipeline(record, recipe, host=SklearnHost())
    folds = [(np.array(train), np.array(held)) for train, held in folds_of(result)]
    assert sorted(np.concatenate([held for _, held in folds])) == list(range(12))
    expected = np.empty(12)
    left_out = np.isin(X[:, 0], X[[1, 3], 0])
    assert 2 <= left_out.sum() < 6
    for train, held in folds:
        assert not set(specimen[train]) & set(specimen[held])
        kept = train[~left_out[train]]
        expected[held] = np.ravel(Ridge(0.5).fit(X[kept], Y[kept]).predict(X[held]))  # Two equal rows weigh as one with half of the penalty.
    np.testing.assert_allclose(held_out(result), expected, rtol=0, atol=1e-9)


def test_the_folds_and_the_final_model_have_their_own_parameter_of_an_inner_model():
    inner = lambda alpha: TransformedTargetRegressor(regressor=Ridge(alpha), transformer=StandardScaler())
    step = {"model": inner(1.0), "train_params": {"regressor__alpha": 2.0}, "refit_params": {"regressor__alpha": 30.0}}
    result = run_pipeline(RECORD, [step], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(lambda: inner(2.0)), rtol=0, atol=1e-9)
    np.testing.assert_allclose(predicted(result, X), np.ravel(inner(30.0).fit(X, Y).predict(X)), rtol=0, atol=1e-9)


@pytest.mark.parametrize("splitter", [
    LeaveOneOut(),
    RepeatedKFold(n_splits=3, n_repeats=2, random_state=1),
    ShuffleSplit(n_splits=3, test_size=0.25, random_state=1),
    TimeSeriesSplit(n_splits=3),
    TimeSeriesSplit(n_splits=2, max_train_size=3, test_size=2),
])
def test_a_splitter_that_repeats_or_leaves_out_rows(splitter):
    record = json.loads(json.dumps(RECORD))
    record["fold_ids"] = [None] * 14
    result = run_pipeline(record, [splitter, Ridge()], host=SklearnHost())
    given = [(sorted(fold["train_sample_ids"]), sorted(fold["validation_sample_ids"])) for fold in result.outcome["effective_plan"]["fold_set"]["folds"]]
    names = [f"r{row}" for row in range(12)]
    expected = [(sorted(names[row] for row in train), sorted(names[row] for row in held)) for train, held in splitter.split(X, Y)]
    assert given == expected
    kept = sorted({row for rows in splitter.split(X, Y) for part in rows for row in part})
    said = [warning for warning in result.outcome["warnings"] if "in no fold" in warning]
    absent = 12 - len(kept)
    assert said == [f"{absent} of 12 training rows are in no fold, so the final model does not learn from them either"] * (absent > 0)
    np.testing.assert_allclose(predicted(result, X), Ridge().fit(X[kept], Y[kept]).predict(X), rtol=0, atol=1e-9)


def test_a_splitter_that_leaves_out_rows_tells_its_seed():
    record = json.loads(json.dumps(RECORD))
    record["fold_ids"] = [None] * 14
    result = run_pipeline(record, [ShuffleSplit(2, train_size=4, test_size=2), Ridge()], host=SklearnHost())
    assert any("rows are in no fold" in warning for warning in result.outcome["warnings"])
    assert received(result, "ShuffleSplit") == [(91, ["random_state"])]


def test_n4m_operators_are_written_for_core():
    host = SklearnHost()
    assert host.recipe(roles.SNV()) == "n4m:preprocessing.scatter.snv"
    result = run_pipeline(RECORD, [roles.SNV(), Ridge()], host=host)
    assert "n4m:" in json.dumps(host.recipe([roles.KennardStone(test_size=0.25)]))
    assert np.isfinite(held_out(result)).all()


def test_a_selector_by_the_id_of_its_method_selects_as_alone():
    selection = pytest.importorskip("n4m.feature_selection")
    selector = selection.Selector("selection.spa", 2)
    result = run_pipeline(RECORD, [selector, Ridge(alpha=0.25)], host=SklearnHost())
    expected = by_hand(lambda: make_pipeline(selection.Selector(**selector.get_params()), Ridge(alpha=0.25)))
    np.testing.assert_allclose(held_out(result), expected, rtol=1e-8)
    with pytest.raises(ValueError, match="n_components must be a positive integer"):
        write_recipe([selection.Selector("selection.spa", 0, {"n_components": 2})], str)


def test_a_splitter_of_methods_has_a_short_id():
    ids = [{"split": {"class": name, "params": {"test_size": 0.25}}} for name in ("splitters.spxy", "n4m:splitters.spxy")]
    short, full = (run_pipeline(without_folds(), [split, Ridge()], host=SklearnHost()) for split in ids)
    assert folds_of(short) == folds_of(full) and len(folds_of(short)[0][1]) == 3


@pytest.mark.parametrize("names", [("metadata", "params"), ("name", "metadata")])
def test_a_branch_can_have_any_name(names):
    chains = [[StandardScaler(), Ridge(alpha=0.25)], [MinMaxScaler(), Ridge()]]

    def scores(names):
        steps = [{"branch": dict(zip(names, chains, strict=True))}, {"merge": "predictions"}, Ridge()]
        return held_out(run_pipeline(RECORD, steps, host=SklearnHost()))

    np.testing.assert_array_equal(scores(names), scores(("nir", "mir")))
    groups = [names[row % 2] for row in range(12)]
    steps = [{"branch": {"by_metadata": "site", "steps": dict(zip(names, chains, strict=True))}}, {"merge": "concat"}]
    result = RunResult(run_pipeline(without_folds(site=groups) | {"fold_ids": RECORD["fold_ids"]}, steps, host=SklearnHost()))
    (row,) = [row for row in result.predictions.filter_predictions(partition="val", fold_id="avg") if row["branch_name"] is None]
    found = np.ravel(row["y_pred"])[np.argsort([int(name[1:]) for name in row["sample_ids"]])]
    expected = np.empty(12)
    for train, held in FOLDS:
        for name, chain in zip(names, chains, strict=True):
            own = [row for row in train if groups[row] == name]
            rows = [row for row in held if groups[row] == name]
            expected[rows] = np.ravel(make_pipeline(*map(clone, chain)).fit(X[own], Y[own]).predict(X[rows]))
    np.testing.assert_allclose(found, expected, rtol=1e-8)


def without_folds(**metadata):
    record = json.loads(json.dumps(RECORD))
    record["fold_ids"] = [None] * 14
    if metadata:
        record["dataset"]["metadata"] = {name: list(values) + list(values[:2]) for name, values in metadata.items()}
    return record


def folds_of(result):
    folds = result.outcome["effective_plan"]["fold_set"]["folds"]
    return [([int(name[1:]) for name in fold["train_sample_ids"]], [int(name[1:]) for name in fold["validation_sample_ids"]]) for fold in folds]


@pytest.mark.parametrize("splitter", [KFold(3), KFold(3, shuffle=True, random_state=2), GroupKFold(3), GroupShuffleSplit(3, test_size=0.3, random_state=2)])
def test_no_splitter_separates_the_groups_of_a_column(splitter):
    batch = np.array([row % 6 for row in range(12)])
    record = without_folds(batch=[f"lot {label}" for label in batch])
    result = run_pipeline(record, [{"split": splitter, "group_by": "batch"}, Ridge()], host=SklearnHost())
    folds = folds_of(result)
    assert len(folds) == 3
    for train, held in folds:
        assert not set(batch[train]) & set(batch[held])
    if isinstance(splitter, KFold):
        # The splitter of rows receives one row for each group.
        parts = [set(held) for _, held in splitter.split(np.zeros((6, 1)))]
        assert [set(batch[held]) for _, held in folds] == parts


def test_a_stratified_splitter_reads_the_classes():
    record = json.loads(json.dumps(CLASSES))
    record["fold_ids"] = [None] * 14
    y = np.asarray(CLASSES["dataset"]["y"]["values"])[:12]
    splitter = StratifiedKFold(2, shuffle=True, random_state=4)
    result = run_pipeline(record, [splitter, RandomForestClassifier(n_estimators=5, random_state=1)], host=SklearnHost())
    assert [(sorted(train), sorted(held)) for train, held in folds_of(result)] == [(list(train), list(held)) for train, held in splitter.split(X, y)]


def test_a_selector_learns_from_the_target_of_the_training_rows():
    result = run_pipeline(RECORD, [SelectKBest(f_regression, k=1), Ridge()], host=SklearnHost())
    expected = by_hand(lambda: make_pipeline(SelectKBest(f_regression, k=1), Ridge()))
    np.testing.assert_allclose(held_out(result), expected, rtol=0, atol=1e-9)


def test_host_transformers_join_their_columns():
    joined = lambda: make_pipeline(FeatureUnion([("scale", StandardScaler()), ("pca", PCA(2))]), Ridge())
    result = run_pipeline(RECORD, [{"concat_transform": [StandardScaler(), PCA(2)]}, Ridge()], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(joined), rtol=0, atol=1e-9)


def test_the_best_pipelines_are_refitted():
    recipe = [{"_range_": [1, 3, 1], "param": "n_components", "model": PLSRegression}]
    of = lambda refit: run_pipeline(RECORD, {"schema": "dag-ml.pipeline-dsl.v1", "dsl": recipe, "refit": refit}, host=SklearnHost())
    scores = {n: np.sqrt(np.mean((by_hand(lambda n=n: PLSRegression(n)) - Y) ** 2)) for n in (1, 2, 3)}
    best = sorted(scores, key=scores.get)[:2]
    found = of({"top_k": 2}).refits
    assert len(found) == 2
    for n, model in zip(best, found, strict=True):
        np.testing.assert_allclose(predicted(model, X), np.ravel(PLSRegression(n).fit(X, Y).predict(X)), rtol=0, atol=1e-9)
    assert of(False).refits == []


def test_a_target_cut_at_written_points_trains_a_classifier_of_python():
    record = json.loads(json.dumps(RECORD))
    edge = float(np.median(Y)) + 1e-6
    cut = {"y_processing": {"class": "n4m:preprocessing.resampling.range_discretizer", "params": {"edges": [edge]}}}
    result = run_pipeline(record, [cut, LogisticRegression()], host=SklearnHost())
    classes = (Y >= edge).astype(int)
    expected = np.empty(12)
    for train, held in FOLDS:
        expected[held] = LogisticRegression().fit(X[train], classes[train]).predict(X[held])
    np.testing.assert_array_equal(held_out(result), expected)


def test_a_model_of_scikit_learn_is_explained():
    """A line has exact values; another model is asked for the predictions of changed rows."""
    line = run_pipeline(RECORD, [StandardScaler(), Ridge(alpha=0.5)], host=SklearnHost())
    x = X.copy()
    record = line.explain(x)
    slopes = predicted(line, np.eye(3)) - predicted(line, np.zeros((3, 3)))
    assert (record["kind"], record["exactness"]) == ("linear_shap", "exact")
    np.testing.assert_allclose(np.array(record["attributions"])[:, :, 0], slopes * (x - x.mean(axis=0)), atol=1e-9)

    forest = run_pipeline(RECORD, [RandomForestRegressor(5, random_state=1)], host=SklearnHost())
    record = forest.explain(x, sample_indices=[3, 0], n_permutations=4)
    assert record["kind"] == "permutation_shap"
    moved = predicted(forest, x[[3, 0]]) - np.array(record["expected_value"])[:, 0]
    np.testing.assert_allclose(np.array(record["attributions"])[:, :, 0].sum(axis=1), moved, atol=1e-9)
    with pytest.raises(ValueError, match="affine"):
        forest.explain(x, method="linear")


class NamedRidge(Ridge):
    """A model whose fit and prediction ask for the names of the samples."""

    seen: list[tuple[str, list[str]]] = []

    def fit(self, x, y, sample_ids=None):
        self.seen.append(("fit", list(sample_ids)))
        return super().fit(x, y)

    def predict(self, x, sample_ids=None):
        self.seen.append(("predict", list(sample_ids)))
        return super().predict(x)


def test_a_model_that_asks_for_the_names_of_the_samples_gets_them():
    NamedRidge.seen.clear()
    result = run_pipeline(RECORD, [NamedRidge()], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(Ridge), rtol=0, atol=1e-12)
    for train, held in FOLDS:
        assert ("fit", [f"r{row}" for row in train]) in NamedRidge.seen
        assert ("predict", [f"r{row}" for row in held]) in NamedRidge.seen


def test_a_model_with_folds_of_its_own_keeps_the_groups_together():
    """`cv=GroupKFold` inside a model needs the groups of the training rows."""
    record = copy.deepcopy(RECORD)
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    record["dataset"]["groups"] = {"values": [f"g{group}" for group in [*groups, 6, 6]], "shape": [14], "dtype": "<U2"}
    record["fold_ids"] = [None] * 14
    model = GridSearchCV(Ridge(), {"alpha": [0.01, 1.0, 100.0]}, cv=GroupKFold(3))
    result = run_pipeline(record, [GroupKFold(2), model], host=SklearnHost())
    expected = np.empty(12)
    for train, held in GroupKFold(2).split(X, Y, groups):
        expected[held] = clone(model).fit(X[train], Y[train], groups=groups[train]).predict(X[held])
    np.testing.assert_allclose(held_out(result), expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(predicted(result, X), clone(model).fit(X, Y, groups=groups).predict(X), rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="no group of the training rows has two of them: give the groups"):
        run_pipeline({**RECORD, "dataset": {**RECORD["dataset"], "groups": None}}, [model], host=SklearnHost())


@pytest.mark.parametrize("declared", [False, True], ids=["group_by", "groups"])
def test_the_groups_that_share_a_sample_are_joined(declared):
    """Sample 1 was scanned at sites a and b, and sample 4 at b and c. Sites a, b and c are one group, d and e stay."""
    site = np.array(list("aabbccddeeee"))
    sample = [0, 1, 1, 4, 4, 5, 6, 7, 8, 9, 10, 11]
    joined = np.where(np.isin(site, list("abc")), "a", site)
    record = without_folds(site=site.tolist())
    record["origin_ids"] = [f"leaf{number}" for number in [*sample, 12, 13]]
    if declared:
        record["dataset"]["groups"] = {"values": [*site.tolist(), "e", "e"], "shape": [14], "dtype": "<U1"}
    split = GroupKFold(3) if declared else {"split": GroupKFold(3), "group_by": "site"}
    result = run_pipeline(record, [split, Ridge()], host=SklearnHost())
    expected = [(list(train), list(held)) for train, held in GroupKFold(3).split(X, Y, joined)]
    assert [(sorted(train), sorted(held)) for train, held in folds_of(result)] == expected
    told = [warning for warning in result.outcome["warnings"] if "share samples" in warning]
    name = "groups" if declared else "site"
    assert told == [
        f"3 of 5 groups of '{name}' share samples with another one, so they are joined into 1: "
        "the scans of one sample stay on one side of each fold. 3 groups remain"
    ]


class SelectorOfFeatures(TransformerMixin, BaseEstimator):
    """A transformer that learns from the target and does not call it ``y``."""

    def fit(self, features, labels):
        self.kept_ = SelectKBest(f_regression, k=1).fit(features, labels).get_support()
        return self

    def transform(self, features):
        return features[:, self.kept_]


def test_a_transformer_learns_from_the_target_under_any_name():
    result = run_pipeline(RECORD, [SelectorOfFeatures(), Ridge()], host=SklearnHost())
    model = lambda: make_pipeline(SelectKBest(f_regression, k=1), Ridge())
    np.testing.assert_allclose(held_out(result), by_hand(model), rtol=0, atol=1e-12)


class SinglePrecision(GaussianNB):
    """The sum of its probabilities is one within the rounding of float32."""

    def predict_proba(self, x):
        given = super().predict_proba(x)
        return given * (1 - 5e-6)


def test_probabilities_of_single_precision_are_kept_as_they_are():
    result = run_pipeline(CLASSES, [SinglePrecision()], host=SklearnHost())
    y = np.asarray(CLASSES["dataset"]["y"]["values"])[:12]
    block = result.predict(X)["classification_probabilities"][0]
    np.testing.assert_allclose(block["values"], SinglePrecision().fit(X, y).predict_proba(X), rtol=0, atol=1e-12)


class WithoutProbabilities(GaussianNB):
    """Its probabilities of the rows that it did not learn are not numbers."""

    def predict_proba(self, x):
        return np.full((len(x), 2), np.nan)


def test_probabilities_that_are_not_finite_are_left_out_with_a_warning():
    result = run_pipeline(CLASSES, [WithoutProbabilities()], host=SklearnHost())
    assert "classification_probabilities" not in result.predict(X) or not result.predict(X)["classification_probabilities"]
    assert "probabilities" in " ".join(result.outcome["warnings"])


class Exponent(IntEnum):
    ONE = 1
    THREE = 3


class PowerRidge(RegressorMixin, BaseEstimator):
    """A ridge on a power of the features, which only a member of `Exponent` names."""

    def __init__(self, power=Exponent.ONE):
        self.power = power

    def fit(self, x, y):
        if not isinstance(self.power, Exponent):
            raise TypeError(f"{self.power!r} is no member of Exponent")
        self.model_ = Ridge().fit(x ** int(self.power), y)
        return self

    def predict(self, x):
        return self.model_.predict(x ** int(self.power))


def test_a_choice_between_the_members_of_an_enum_gives_them_to_the_model():
    recipe = [{"model": {"class": PowerRidge, "params": {"power": {"_or_": [Exponent.ONE, Exponent.THREE]}}}}]
    text = json.dumps(write_recipe(recipe, SklearnHost().reference))
    assert "Exponent.THREE" in text
    result = run_pipeline(RECORD, recipe, host=SklearnHost())
    rmse = {power: np.sqrt(np.mean((by_hand(lambda power=power: PowerRidge(power)) - Y[:12].ravel()) ** 2)) for power in Exponent}
    np.testing.assert_allclose(held_out(result), by_hand(lambda: PowerRidge(min(rmse, key=rmse.get))), rtol=0, atol=1e-12)


def test_the_model_learns_from_the_fit_transform_of_the_training_rows():
    """`TargetEncoder` gives the training rows other values than `transform`: those of its own folds."""
    record = json.loads(json.dumps(RECORD))
    x = np.array([[row % 4, row % 3, value] for row, (value, *_) in enumerate(X)], dtype=float)
    record["dataset"]["sources"][0]["array"]["values"] = [*x.tolist(), *x[:2].tolist()]
    model = lambda: make_pipeline(TargetEncoder(cv=2, random_state=0), Ridge(alpha=0.1))
    expected = np.empty(12)
    for train, held in FOLDS:
        expected[held] = np.ravel(model().fit(x[train], Y[train].ravel()).predict(x[held]))
    result = run_pipeline(record, [TargetEncoder(cv=2, random_state=0), Ridge(alpha=0.1)], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), expected, rtol=0, atol=1e-9)
    twice = make_pipeline(TargetEncoder(cv=2, random_state=0).fit(x[FOLDS[0][0]], Y[FOLDS[0][0]].ravel()))
    assert not np.allclose(twice.transform(x[FOLDS[0][0]]), TargetEncoder(cv=2, random_state=0).fit_transform(x[FOLDS[0][0]], Y[FOLDS[0][0]].ravel()))


@pytest.mark.parametrize("model", [
    lambda: StackingRegressor([("a", Ridge()), ("b", DecisionTreeRegressor(max_depth=2, random_state=0))], cv=2),
    lambda: RANSACRegressor(Ridge(), min_samples=5, random_state=0),  # A default is infinite.
])
def test_a_bare_model_is_the_model_of_the_recipe(model):
    result = run_pipeline(RECORD, [StandardScaler(), model()], host=SklearnHost())
    expected = np.empty(12)
    for train, held in FOLDS:
        expected[held] = make_pipeline(StandardScaler(), model()).fit(X[train], Y[train].ravel()).predict(X[held])
    np.testing.assert_allclose(held_out(result), expected, rtol=0, atol=1e-9)


class Named(RegressorMixin, BaseEstimator):
    """A model whose methods name the identities of the rows."""

    seen: list[list[object]] = []

    def fit(self, X, y, sample_ids=None, groups=None, metadata=None):
        self.model_ = Ridge().fit(X, y)
        self.seen.append([list(sample_ids), None if groups is None else list(groups), metadata and {name: [row[name] for row in metadata] for name in metadata[0]}])
        return self

    def predict(self, X, sample_ids=None):
        assert len(sample_ids) == len(X)
        return self.model_.predict(X)


def in_pipelines(model):
    """The last step of a `Pipeline`, which is the last step of another one."""
    return make_pipeline(FunctionTransformer(), make_pipeline(FunctionTransformer(), model))


@pytest.mark.parametrize("place", [lambda model: model, in_pipelines], ids=["model", "pipeline"])
@pytest.mark.parametrize("folds", [True, False], ids=["folds", "alone"])
def test_a_model_receives_the_names_the_groups_and_the_metadata_of_its_rows(folds, place):
    record = copy.deepcopy(RECORD) if folds else without_folds()
    sites, lots = [f"site {row % 6}" for row in range(14)], [f"L{row % 4}" for row in range(14)]
    record["dataset"]["groups"] = {"dtype": "<U8", "shape": [14], "values": sites}
    record["dataset"]["metadata"] = {"lot": lots}
    if folds:
        record["fold_ids"] = [f"fold{row % 6 % 3}" for row in range(12)] + [None, None]
    Named.seen.clear()
    result = run_pipeline(record, [place(Named())], host=SklearnHost())
    fits = [[row for row in range(12) if row % 3 != fold] for fold in range(3)] if folds else []
    assert all(columns.keys() <= {"lot", "sample_id"} for _, _, columns in Named.seen)  # Core keeps its own columns.
    seen = [[names, groups, columns["lot"]] for names, groups, columns in Named.seen]
    for rows in [*fits, list(range(12))]:
        assert [[f"r{row}" for row in rows], [sites[row] for row in rows], [lots[row] for row in rows]] in seen
    np.testing.assert_allclose(predicted(result, X), np.ravel(Ridge().fit(X, Y).predict(X)), rtol=0, atol=1e-9)


@pytest.mark.parametrize("scans", [[1, 2, 3, 4, 2], [2] * 6], ids=["other numbers", "two each"])
def test_every_step_of_a_pipeline_weighs_each_unit_once(scans):
    """A unit of three scans counts as much in the mean of the scaler as a unit of one."""
    units = np.repeat(np.arange(len(scans)), scans)
    weights = 1 / np.asarray(scans)[units]
    record = without_folds()
    record["dataset"]["independent_unit_ids"] = [f"u{unit}" for unit in [*units, 8, 9]]
    y = np.ravel(Y)[np.searchsorted(units, units)]  # One target for each unit.
    record["dataset"]["y"]["values"] = [*y.tolist(), 1.0, 2.0]
    record["dataset"]["repetition_ids"] = [f"scan{scan}" for scan in range(14)]
    model = make_pipeline(make_pipeline(FunctionTransformer(np.tanh), StandardScaler()), Ridge(5.0))
    expected = clone(model).fit(X, y, pipeline__standardscaler__sample_weight=weights, ridge__sample_weight=weights).predict(X)
    result = run_pipeline(record, [model], host=SklearnHost())
    np.testing.assert_allclose(predicted(result, X), np.ravel(expected), rtol=0, atol=1e-9)
    without = make_pipeline(PCA(2), Ridge(5.0))
    if len(set(scans)) > 1:
        assert np.abs(np.ravel(expected) - np.ravel(clone(model).fit(X, y).predict(X))).max() > 1e-3
        with pytest.raises(ValueError, match="`PCA` takes no sample weights"):
            run_pipeline(record, [without], host=SklearnHost())
    else:  # The weights are all equal, so PCA needs none.
        expected = clone(without).fit(X, y, ridge__sample_weight=weights).predict(X)
        np.testing.assert_allclose(predicted(run_pipeline(record, [without], host=SklearnHost()), X), np.ravel(expected), rtol=0, atol=1e-9)


class ScalesByLot(TransformerMixin, BaseEstimator):
    """Divides by the lot of each row, and takes the weighted mean."""

    def fit(self, X, y=None, metadata=None, sample_weight=None):
        self.mean_ = np.average(np.asarray(X) / self._lots(metadata), axis=0, weights=sample_weight)
        return self

    def transform(self, X, metadata=None):
        return np.asarray(X) / self._lots(metadata) - self.mean_

    def fit_transform(self, X, y=None, metadata=None, sample_weight=None):
        return self.fit(X, y, metadata, sample_weight).transform(X, metadata)

    def _lots(self, metadata):
        return np.array([[1 + float(row["lot"])] for row in metadata])


def test_a_pipeline_has_the_weights_and_the_metadata_of_its_rows_together():
    units = np.repeat(np.arange(5), [1, 2, 3, 4, 2])
    weights = 1 / np.bincount(units)[units]
    record, lots = without_folds(lot=[row % 4 for row in range(12)]), 1.0 + np.arange(12)[:, None] % 4
    record["dataset"]["independent_unit_ids"] = [f"u{unit}" for unit in [*units, 8, 9]]
    record["dataset"]["repetition_ids"] = [f"scan{scan}" for scan in range(14)]
    y = np.ravel(Y)[np.searchsorted(units, units)]
    record["dataset"]["y"]["values"] = [*y.tolist(), 1.0, 2.0]
    result = run_pipeline(record, [make_pipeline(ScalesByLot(), StandardScaler(), Ridge(5.0))], host=SklearnHost())
    scaled = StandardScaler().fit(X / lots, sample_weight=weights).transform(X / lots)
    values = result.predict(dataset=json.loads(re.sub(r'"r(\d+)"', r'"n\1"', json.dumps(record))))["outputs"][0]["predictions"][0]["values"]
    np.testing.assert_allclose(np.ravel(values)[:12], Ridge(5.0).fit(scaled, y, sample_weight=weights).predict(scaled), rtol=0, atol=1e-9)


class Settings:
    """An object of the user, without `get_params`."""

    def __init__(self):
        self.alpha = 1.0


class Configured(RegressorMixin, BaseEstimator):
    def __init__(self, settings=None, limits=None):
        self.settings, self.limits = settings, limits

    def fit(self, X, y):
        self.model_ = Ridge(self.settings.alpha if self.limits is None else self.limits["ridge"]["alpha"]).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


def test_a_search_sets_an_attribute_of_an_object_and_a_whole_dictionary():
    settings = Settings()
    limits = [{"ridge": {"alpha": alpha}, "by class": {"a": 1}} for alpha in (0.5, 300.0)]
    for model, params, expected in (
        (Configured(settings=settings), {"settings__alpha": [300.0]}, 300.0),
        (Configured(limits=limits[1]), {"limits": limits[:1]}, 0.5),
    ):
        result = run_pipeline(RECORD, [{"model": model, "finetune_params": {"model_params": params}}], host=SklearnHost())
        np.testing.assert_allclose(predicted(result, X), np.ravel(Ridge(expected).fit(X, Y).predict(X)), rtol=0, atol=1e-9)
    assert settings.alpha == 1.0  # The object of the user keeps its value.


def test_a_parameter_that_is_not_a_number_is_written():
    step = {"class": "sklearn.impute.SimpleImputer", "params": {"missing_values": float("nan")}}
    (written,) = json.loads(json.dumps(write_recipe([step], SklearnHost().reference), allow_nan=False))
    assert np.isnan(SklearnHost()._make(written["class"], written["params"]).missing_values)
    result = run_pipeline(RECORD, [step, Ridge()], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(Ridge), rtol=0, atol=1e-9)


class Labelled(Named):
    """A model that reads the groups and the metadata of the rows that it predicts."""

    def predict(self, X, groups=None, metadata=None):
        assert [{"lot": name.removeprefix("lot ")} for name in groups] == [{"lot": str(row["lot"])} for row in metadata]
        assert not {"group_id", "origin_id"} & set(metadata[0])
        return self.model_.predict(X)


@pytest.mark.parametrize("place", [lambda model: model, in_pipelines], ids=["model", "pipeline"])
def test_a_prediction_receives_the_groups_and_the_metadata_of_its_rows(place):
    record = json.loads(json.dumps(RECORD))
    lots = [*(row % 3 for row in range(12)), 12, 13]
    record["dataset"]["groups"] = {"dtype": "<U8", "shape": [14], "values": [f"lot {lot}" for lot in lots]}
    record["dataset"]["metadata"] = {"lot": lots}
    result = run_pipeline(record, [place(Labelled())], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(Ridge), rtol=0, atol=1e-9)
    # New rows have their own names.
    later = json.loads(re.sub(r'"r(\d+)"', r'"n\1"', json.dumps(record)))
    lots = list(range(20, 34))
    later["dataset"]["groups"]["values"] = [f"lot {lot}" for lot in lots]
    later["dataset"]["metadata"] = {"lot": lots}
    values = result.predict(dataset=later)["outputs"][0]["predictions"][0]["values"]
    np.testing.assert_allclose(np.ravel(values)[:12], Ridge().fit(X, Y).predict(X).ravel(), rtol=0, atol=1e-9)


class MinusLot(TransformerMixin, BaseEstimator):
    """Takes the lot of each row from its numbers. Without the lots its answer is zero."""

    def fit(self, X, y=None, metadata=None):
        self.scale_ = 0 if metadata is None else 1
        return self

    def transform(self, X, metadata=None):
        return self.scale_ * X * 0 if metadata is None else self.scale_ * (np.asarray(X) - [[float(row["lot"])] for row in metadata])

    def fit_transform(self, X, y=None, metadata=None):
        return self.fit(X, y, metadata=metadata).transform(X, metadata=metadata)


class LotInFit(RegressorMixin, BaseEstimator):
    """Learns the target without ten times the lot of each row."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y, metadata=None, groups=None):
        assert [f"lot {row['lot']}" for row in metadata] == list(groups)
        self.model_ = Ridge(self.alpha).fit(X, np.ravel(y) - [10.0 * float(row["lot"]) for row in metadata])
        return self

    def predict(self, X):
        return self.model_.predict(X)


class Inherits(TransformerMixin, BaseEstimator):
    """The same without a `fit_transform` of its own, and with rows that can have no lot."""

    fit = MinusLot.fit

    def transform(self, X, metadata=None):
        return np.asarray(X) - [[float(row.get("lot", 0))] for row in metadata or [{}] * len(X)]


class Holder(Configured):
    """A model of the user around another one, which gives it the matrix only."""

    def fit(self, X, y):
        self.model_ = clone(self.settings).fit(X, y)
        return self


LOTS = np.array([row % 3 * 2 + row // 3 % 2 for row in range(14)])


def with_lots():
    record = json.loads(json.dumps(RECORD))
    record["dataset"]["groups"] = {"dtype": "<U8", "shape": [14], "values": [f"lot {lot}" for lot in LOTS]}
    record["dataset"]["metadata"] = {"lot": LOTS.tolist()}
    return record


@pytest.mark.parametrize("steps", [
    [MinusLot(), Ridge()], [make_pipeline(MinusLot(), Ridge())], [in_pipelines(make_pipeline(MinusLot(), Ridge()))], [make_pipeline(MinusLot(), StandardScaler(with_std=False)), Ridge()],
    [ColumnTransformer([("lot", MinusLot(), [0, 1, 2])]), Ridge()], [make_pipeline(ColumnTransformer([("lot", MinusLot(), [0, 1, 2])]), Ridge())], [FeatureUnion([("lot", MinusLot())]), Ridge()],
    [Inherits(), Ridge()], [TransformedTargetRegressor(make_pipeline(MinusLot(), Ridge()))],
], ids=["step", "pipeline", "nested", "pipeline of transforms", "columns", "columns in a pipeline", "union", "inherited", "target"])
def test_a_transform_receives_the_metadata_of_its_rows_wherever_it_is(steps):
    record, less = with_lots(), X - LOTS[:12, None]
    result = run_pipeline(record, steps, host=SklearnHost())
    expected = np.empty(12)
    for train, held in FOLDS:
        expected[held] = np.ravel(Ridge().fit(less[train], Y[train]).predict(less[held]))
    np.testing.assert_allclose(held_out(result), expected, rtol=0, atol=1e-9)
    later = json.loads(re.sub(r'"r(\d+)"', r'"n\1"', json.dumps(record)))
    later["dataset"]["metadata"]["lot"] = list(range(14))
    values = result.predict(dataset=later)["outputs"][0]["predictions"][0]["values"]
    np.testing.assert_allclose(np.ravel(values)[:12], np.ravel(Ridge().fit(less, Y).predict(X - np.arange(12)[:, None])), rtol=0, atol=1e-9)


@pytest.mark.parametrize("cv", [GroupKFold(2), KFold(2)], ids=["groups", "rows"])
def test_a_search_gives_each_fit_the_groups_and_the_metadata_of_its_rows(cv):
    grid = {"lotinfit__alpha": [0.01, 100.0]}
    result = run_pipeline(with_lots(), [GridSearchCV(make_pipeline(FunctionTransformer(), LotInFit()), grid, cv=cv)], host=SklearnHost())
    y, expected = np.ravel(Y), np.empty(12)
    learn = lambda alpha, rows: Ridge(alpha).fit(X[rows], y[rows] - 10.0 * LOTS[rows])
    for train, held in FOLDS:
        train = np.array(train)
        inner = [(train[a], train[b]) for a, b in cv.split(train, groups=LOTS[train])]
        scores = [np.mean([r2_score(y[b], learn(alpha, a).predict(X[b])) for a, b in inner]) for alpha in (0.01, 100.0)]
        expected[held] = learn((0.01, 100.0)[int(np.argmax(scores))], train).predict(X[held])
    np.testing.assert_allclose(held_out(result), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize(("model", "message"), [
    (GridSearchCV(make_pipeline(MinusLot(), Ridge()), {"ridge__alpha": [1.0]}, cv=GroupKFold(2)), "`MinusLot` reads `metadata` in its `transform`, and `GridSearchCV` does not give it there.*finetune_params"),
    (GridSearchCV(Labelled(), {}, cv=2), "`Labelled` reads `groups` in its `predict`, and `GridSearchCV` does not"),
    (StackingRegressor([("a", Labelled())], Ridge()), "`Labelled` reads `sample_ids` in its `fit`, and `StackingRegressor` does not"),
    (AdaBoostRegressor(LotInFit()), "`LotInFit` reads `groups` in its `fit`, and `AdaBoostRegressor` does not"),
    (Holder(LotInFit()), "`LotInFit` reads `groups` in its `fit`, and `Holder` does not"),
    (StackingRegressor([("a", LotInFit())], Ridge()), "`LotInFit` reads `groups` in its `fit`, and `StackingRegressor` does not.*as a step"),
    (make_pipeline(Inherits(), Ridge()), "`Inherits` reads `metadata` in its `transform`, and `Pipeline` does not.*define `fit_transform` with the argument `metadata`"),
], ids=["search", "search of a predictor", "stack of predictors", "boosting", "class of the user", "stack", "inherited"])
def test_an_argument_that_cannot_reach_its_operator_stops_the_fit(model, message):
    with pytest.raises(ValueError, match=message):
        run_pipeline(with_lots(), [model], host=SklearnHost())


def test_a_method_that_does_not_use_the_groups_is_not_refused_for_them():
    """Each `fit` of `n4m.roles` has an argument `groups`, and the manifest of Methods says which methods use it."""
    from n4m.roles import EPO, RidgePLS

    boosted = AdaBoostRegressor(RidgePLS(), n_estimators=2, random_state=0)
    np.testing.assert_allclose(held_out(run_pipeline(with_lots(), [boosted], host=SklearnHost())), by_hand(lambda: clone(boosted)), rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="`EPO` reads `groups` in its `fit`, and `Holder` does not"):
        run_pipeline(with_lots(), [Holder(make_pipeline(EPO(), Ridge()))], host=SklearnHost())


class MayRead(Ridge):
    """A model that takes no notice of the groups and the metadata, and can do without."""

    seen: list[object] = []

    def fit(self, X, y, groups=None, metadata=None):
        self.seen.extend([groups, metadata])
        return super().fit(X, y)


@pytest.mark.parametrize("model", [
    lambda model: make_pipeline(Inherits(), model), lambda model: StackingRegressor([("a", model), ("b", Ridge(10.0))], Ridge(), cv=2),
    lambda model: AdaBoostRegressor(model, n_estimators=2, random_state=0), Holder,
], ids=["pipeline", "stack", "boosting", "class of the user"])
def test_an_operator_that_could_read_groups_and_metadata_runs_without_them(model):
    MayRead.seen.clear()
    result = run_pipeline(RECORD, [model(MayRead())], host=SklearnHost())
    assert MayRead.seen and all(given is None for given in MayRead.seen)
    np.testing.assert_allclose(held_out(result), by_hand(lambda: model(Ridge())), rtol=0, atol=1e-9)


class NamedRows(Ridge):
    """A model that can do without the names of the rows."""

    seen: list[object] = []

    def fit(self, X, y, sample_ids=None):
        self.seen.append(sample_ids)
        return super().fit(X, y)

    def predict(self, X, sample_ids=None):
        self.seen.append(sample_ids)
        return super().predict(X)


@pytest.mark.parametrize("model", [
    lambda model: StackingRegressor([("a", model), ("b", Ridge(10.0))], Ridge(), cv=2), lambda model: AdaBoostRegressor(model, n_estimators=2, random_state=0), Holder,
], ids=["stack", "boosting", "class of the user"])
def test_a_composition_is_refused_for_the_names_that_a_user_gave_and_not_for_numbers(model):
    record = {**RECORD, "numbered_rows": True}
    NamedRows.seen.clear()
    result = run_pipeline(record, [model(NamedRows())], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(lambda: model(Ridge())), rtol=0, atol=1e-9)
    np.testing.assert_allclose(predicted(result, X), model(Ridge()).fit(X, Y.ravel()).predict(X), rtol=0, atol=1e-9)
    assert NamedRows.seen and all(names is None for names in NamedRows.seen)
    with pytest.raises(ValueError, match="`NamedRows` reads `sample_ids` in its `fit`"):
        run_pipeline(RECORD, [model(NamedRows())], host=SklearnHost())
    for place in (lambda model: model, in_pipelines):  # They bring the numbers.
        NamedRows.seen.clear()
        run_pipeline(record, [place(NamedRows())], host=SklearnHost())
        assert NamedRows.seen and all(names for names in NamedRows.seen)


def test_a_model_receives_the_groups_that_its_splitter_does_not_read():
    record = with_lots()
    del record["dataset"]["metadata"]
    record["fold_ids"] = [None] * 14
    MayRead.seen.clear()
    result, plain = (run_pipeline(record, [{"split": KFold(3)}, {"model": model}], host=SklearnHost()) for model in (MayRead(), Ridge()))
    np.testing.assert_array_equal(held_out(result), held_out(plain))
    lots = [f"lot {lot}" for lot in LOTS[:12]]
    folds = [[lots[row] for row in train] for train, _ in KFold(3).split(X)]
    given = [list(groups) for groups in MayRead.seen[::2]]
    assert sorted(given) == sorted([*folds, lots])


@pytest.mark.parametrize("column", ["sample_id", "batch"])
def test_a_column_with_the_names_of_the_rows_is_metadata_as_any_other(column):
    """An inherited `fit_transform` calls `transform` without the metadata, so the fit is refused."""
    record = copy.deepcopy(RECORD)
    record["dataset"]["metadata"] = {column: record["dataset"]["sample_ids"]}
    with pytest.raises(ValueError, match="`Inherits` reads `metadata` in its `transform`, and `Pipeline` does not"):
        run_pipeline(record, [make_pipeline(Inherits(), Ridge())], host=SklearnHost())


def test_a_model_of_the_user_keeps_its_requests():
    """`call_rows` renames the arguments for one call, also when the model stops on it."""
    rows = {"groups": [f"lot {lot}" for lot in LOTS[:12]], "metadata": {"lot": LOTS[:12].tolist()}}
    with config_context(enable_metadata_routing=True):
        plain = make_pipeline(FunctionTransformer(), Labelled())
        for model in (plain, make_pipeline(FunctionTransformer(), Labelled().set_predict_request(groups=True, metadata=True))):
            model[-1].model_ = Ridge().fit(X, Y)
            before = pickle.dumps(model)
            SklearnHost.call_rows(model, "predict", [X], rows)
            assert pickle.dumps(model) == before
            with pytest.raises(AssertionError):  # The groups differ from the lots of the metadata.
                SklearnHost.call_rows(model, "predict", [X], {**rows, "groups": ["lot 9"] * 12})
            assert pickle.dumps(model) == before


def test_a_search_receives_the_groups_and_its_folds_of_rows_have_a_warning():
    record = json.loads(json.dumps(RECORD))
    lots = np.array([row % 3 * 2 + row // 3 % 2 for row in range(12)])  # Two lots of two rows in each fold.
    names = [f"lot {lot}" for lot in lots]
    record["dataset"]["groups"] = {"dtype": "<U8", "shape": [14], "values": [*names, "lot 8", "lot 9"]}
    search = lambda cv: GridSearchCV(Ridge(), {"alpha": [0.01, 1.0, 100.0]}, cv=cv)
    result = run_pipeline(record, [search(GroupKFold(2))], host=SklearnHost())
    expected = np.empty(12)
    for train, held in FOLDS:
        expected[held] = search(GroupKFold(2)).fit(X[train], Y[train].ravel(), groups=lots[train]).predict(X[held])
    np.testing.assert_allclose(held_out(result), expected, rtol=0, atol=1e-9)
    inside = run_pipeline(record, [in_pipelines(search(GroupKFold(2)))], host=SklearnHost())
    np.testing.assert_allclose(held_out(inside), expected, rtol=0, atol=1e-9)
    told = lambda result: [text for text in result._record["results"]["manifest"]["run"]["warnings"] if "own `cv`" in text]
    assert not told(result)
    assert len(told(run_pipeline(record, [search(3)], host=SklearnHost()))) == 1


class TwiceItsArgument:
    """No `get_params`, and an attribute that is not the argument."""

    def __init__(self, alpha=1.0):
        self.alpha = 2 * alpha

    def fit(self, x, y):
        self.fitted_ = Ridge(self.alpha).fit(x, y)
        return self

    def predict(self, x):
        return self.fitted_.predict(x)


def test_an_attribute_that_is_not_the_argument_is_kept():
    result = run_pipeline(RECORD, [TwiceItsArgument()], host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(lambda: Ridge(2.0)), rtol=1e-9)


def test_a_calibration_reads_the_model_with_its_host():
    result = run_pipeline(RECORD, [Ridge()], host=SklearnHost())
    with pytest.warns(UserWarning, match="calibration samples were used to train or select this model"):
        calibration = calibrate_pipeline(result, RECORD, coverages=0.5)
    assert calibration["guarantee"] == "invalidated"
