"""The models of several sources."""

import io

import joblib
import numpy as np
import pandas as pd
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone, is_classifier, is_regressor
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils import get_tags

from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor, TensorPCA

X = {name: np.random.default_rng(seed).normal(size=(30, 4)) for seed, name in enumerate(("nir", "vis"))}
Y = X["nir"][:, 0] - X["vis"][:, 1]


def test_the_model_learns_from_the_columns_of_all_sources():
    model = MultimodalRegressor({"nir": StandardScaler(), "vis": "passthrough"}, Ridge(), source_weights={"vis": 0.5}).fit(X, Y)
    columns = np.hstack([StandardScaler().fit_transform(X["nir"]), 0.5 * X["vis"]])
    np.testing.assert_allclose(model.predict(X), Ridge().fit(columns, Y).predict(columns))
    classes = np.where(Y > 0, "high", "low")
    classifier = MultimodalClassifier({"nir": StandardScaler(), "vis": None}, LogisticRegression()).fit(X, classes)
    assert list(classifier.classes_) == ["high", "low"]
    np.testing.assert_array_equal(classifier.classes_[classifier.predict_proba(X).argmax(axis=1)], classifier.predict(X))


def test_a_transform_with_a_sparse_result_gives_its_values():
    rows = {"nir": X["nir"], "site": np.resize(["north", "south", "west"], (30, 1))}
    predictions = [MultimodalRegressor({"nir": None, "site": OneHotEncoder(sparse_output=sparse)}, Ridge()).fit(rows, Y).predict(rows) for sparse in (True, False)]
    np.testing.assert_array_equal(*predictions)


def test_a_search_sets_the_parameters_of_a_source():
    model = MultimodalRegressor({"nir": PCA(3), "vis": None}, Ridge())
    changed = clone(model).set_params(transformers__nir__n_components=2, source_weights__vis=0.0, model__alpha=2.0)
    assert changed.fit(X, Y).model_.coef_.shape == (6,) and changed.model_.alpha == 2.0
    assert not changed.model_.coef_[2:].any() and model.transformers["nir"].n_components == 3
    with pytest.raises(ValueError, match="there is no source `mir`"):
        model.set_params(transformers__mir=None)


def test_a_sample_without_a_source_has_zeros_and_an_indicator():
    masks = {"nir": np.arange(30) >= 5, "vis": np.ones(30, dtype=bool)}
    transformers = {"nir": StandardScaler(), "vis": None}
    with pytest.raises(ValueError, match="5 samples lack the source `nir`"):
        MultimodalRegressor(transformers, Ridge()).fit(X, Y, source_masks=masks)
    model = MultimodalRegressor(transformers, Ridge(), missing_source_policy="zero_with_indicator").fit(X, Y, source_masks=masks)
    nir = np.zeros((30, 5))
    nir[5:] = np.column_stack([StandardScaler().fit_transform(X["nir"][5:]), np.ones(25)])
    columns = np.hstack([nir, X["vis"], np.ones((30, 1))])
    np.testing.assert_allclose(model.predict(X, source_masks=masks), Ridge().fit(columns, Y).predict(columns))


def test_the_components_of_images_are_those_of_their_flat_rows():
    images = np.random.default_rng(4).normal(size=(20, 3, 4, 2))
    model = TensorPCA(3, whiten=True).fit(images[:15])
    expected = PCA(3, whiten=True).fit(images[:15].reshape(15, -1)).transform(images[15:].reshape(5, -1))
    np.testing.assert_allclose(model.transform(images[15:]), expected)
    with pytest.raises(ValueError, match=r"arrays of shape \(3, 4, 2\)"):
        model.transform(images[:, :2])


def test_a_list_has_the_sources_in_the_order_of_the_transforms():
    blocks, words = [X["vis"], np.resize(["A" * 32 + "x", "A" * 32 + "y", "b"], (30, 1))], {"vis": StandardScaler(), "site": OneHotEncoder(handle_unknown="ignore")}
    columns = np.hstack([StandardScaler().fit_transform(blocks[0]), OneHotEncoder().fit_transform(blocks[1]).toarray()])
    model = MultimodalRegressor(words, Ridge()).fit(blocks, Y)
    np.testing.assert_allclose(model.predict(blocks), Ridge().fit(columns, Y).predict(columns))
    columns[:, 4:] = 0  # Longer names that the training did not have.
    np.testing.assert_allclose(model.predict([blocks[0], np.full((30, 1), "A" * 40)]), model.model_.predict(columns))
    np.testing.assert_allclose(MultimodalRegressor({"vis": None}, Ridge()).fit([X["vis"]], Y).predict(X["vis"]), Ridge().fit(X["vis"], Y).predict(X["vis"]))
    classes = np.resize([0, 1, 2], 30)
    classifier = MultimodalClassifier({"nir": None, "vis": None}, LogisticRegression()).fit([X["nir"], X["vis"]], classes)
    both = np.hstack([X["nir"], X["vis"]])
    np.testing.assert_allclose(classifier.decision_function(X), LogisticRegression().fit(both, classes).decision_function(both))
    assert not hasattr(MultimodalClassifier({"nir": None}, GaussianNB()), "decision_function")


def test_a_second_fit_replaces_the_model_only_when_it_ends():
    model = MultimodalRegressor({"nir": StandardScaler(), "vis": StandardScaler()}, Ridge()).fit(X, Y)
    before = model.predict(X)
    with pytest.raises(ValueError, match="NaN"):  # The transform of `nir` learned its two columns.
        model.fit({"nir": X["nir"][:, :2], "vis": X["vis"]}, np.where(Y > 0, Y, np.nan))
    np.testing.assert_array_equal(model.predict(X), before)
    narrow = {"nir": X["nir"][:, :2], "vis": np.hstack([X["vis"], X["nir"]])}
    fresh = clone(model).fit(narrow, Y).predict(narrow)
    np.testing.assert_array_equal(model.fit(narrow, Y).predict(narrow), fresh)


N = 36
MASKS = {name: (np.arange(N) + index) % 4 != 0 for index, name in enumerate(("nir", "image", "table"))}


def _cohort(hidden=None):
    """Spectra, images and a table with words. `hidden` replaces the cells of the rows that a source lacks."""
    rng = np.random.default_rng(42)
    table = pd.DataFrame({"temperature": rng.normal(size=N), "site": np.tile(["a", "b", "c"], 12)}, index=[f"s{row}" for row in range(N)])
    blocks = {"nir": rng.normal(size=(N, 8)), "image": rng.normal(size=(N, 3, 4, 2)), "table": table}
    y = 2 * blocks["nir"][:, 0] + blocks["image"][:, 0, 0, 0] + table["temperature"].to_numpy()
    if hidden is not None:
        blocks["nir"][~MASKS["nir"]] = blocks["image"][~MASKS["image"]] = hidden
        table.loc[~MASKS["table"]] = [hidden, "never seen"]
    return blocks, y


def _parts():
    table = ColumnTransformer([("numbers", StandardScaler(), ["temperature"]), ("words", OneHotEncoder(sparse_output=False), ["site"])])
    return {"nir": StandardScaler(), "image": TensorPCA(3, random_state=0), "table": table}


def _by_hand(blocks, y, masks=None):
    """The columns of each source from transforms that learn the present rows, with the weight 0.5 of the images."""
    nir, image, table = blocks.values()
    rows = masks or dict.fromkeys(blocks, np.ones(N, dtype=bool))
    seen = table[rows["table"]]
    made = [
        StandardScaler().fit_transform(nir[rows["nir"]]),
        0.5 * PCA(3, random_state=0).fit_transform(image[rows["image"]].reshape(-1, 24)),
        np.column_stack([StandardScaler().fit_transform(seen[["temperature"]]), *[(seen["site"] == site).to_numpy(float) for site in "abc"]]),
    ]
    if masks is None:
        return made
    full = [np.zeros((N, block.shape[1] + 1)) for block in made]
    for block, found, present, weight in zip(full, made, rows.values(), (1, 0.5, 1), strict=True):
        block[present, :-1], block[:, -1] = found, weight * present
    return full


class _Blocks(ClassifierMixin, BaseEstimator):
    """A classifier of a list of blocks, with its classes in reverse order."""

    def fit(self, X, y):
        self.model_ = LogisticRegression().fit(np.hstack(X), y)
        self.classes_ = self.model_.classes_[::-1]
        return self

    def predict(self, X):
        return self.model_.predict(np.hstack(X))

    def predict_proba(self, X):
        return self.model_.predict_proba(np.hstack(X))[:, ::-1]


class _BlockRidge(RegressorMixin, BaseEstimator):
    """A Ridge of a list of blocks."""

    def fit(self, X, y):
        self.model_ = Ridge().fit(np.hstack(X), y)
        return self

    def predict(self, X):
        return self.model_.predict(np.hstack(X))


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("targets", [1, 2])
@pytest.mark.parametrize("model", [Ridge(0.7), roles.MBPLS(n_components=2)], ids=["early", "intermediate"])
def test_each_transform_learns_the_present_rows_of_its_source(model, targets, partial):
    """The cells of a hidden row are read by no transform, and images keep their shape."""
    blocks, y = _cohort(np.nan if partial else None)
    y = y if targets == 1 else np.column_stack([y, blocks["table"]["site"].map({"a": 1.0, "b": 5.0, "c": -2.0, "never seen": 0.0})])
    masks = MASKS if partial else None
    parts, options = _parts(), {"missing_source_policy": "zero_with_indicator"} if partial else {}
    options["fusion"] = "early" if isinstance(model, Ridge) else "intermediate"
    fitted = MultimodalRegressor(parts, model, source_weights={"image": 0.5}, **options).fit(blocks, y, source_masks=masks)
    columns = _by_hand(blocks, y, masks)
    widths = {} if isinstance(model, Ridge) else {"blocks": [block.shape[1] for block in columns]}
    alone = clone(model).fit(np.hstack(columns), y, **widths)
    np.testing.assert_allclose(fitted.predict(blocks, source_masks=masks), alone.predict(np.hstack(columns)), rtol=1e-9)
    assert fitted.source_names_ == ("nir", "image", "table") and fitted.input_shapes_ == {"nir": (8,), "image": (3, 4, 2), "table": (2,)}
    assert fitted.output_widths_ == dict(zip(blocks, [8 + partial, 3 + partial, 4 + partial], strict=True))
    assert fitted.source_weights_ == {"nir": 1.0, "image": 0.5, "table": 1.0}
    assert not hasattr(parts["image"], "pca_") and not hasattr(model, "coef_")


@pytest.mark.parametrize("model", [LogisticRegression(), _Blocks()], ids=["early", "intermediate"])
def test_a_classifier_learns_the_classes_of_its_rows_and_predicts_without_learning(model, monkeypatch):
    blocks, y = _cohort()
    classes = np.array(["zebra", "apple", "pear"])[np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))]
    fusion = "early" if isinstance(model, LogisticRegression) else "intermediate"
    fitted = MultimodalClassifier(_parts(), model, fusion=fusion, source_weights={"image": 0.5}).fit(blocks, classes)
    columns = np.hstack(_by_hand(blocks, classes))
    alone = LogisticRegression().fit(columns, classes)
    order = [0, 1, 2] if fusion == "early" else [2, 1, 0]
    assert fitted.classes_.tolist() == [["apple", "pear", "zebra"][index] for index in order]
    train = {name: block[:24] for name, block in blocks.items()}
    two = clone(fitted).fit(train, np.where(classes[:24] == "zebra", "zebra", "other"))
    assert sorted(two.classes_) == ["other", "zebra"]  # A fold does not know the class of its held-out rows.
    np.testing.assert_allclose(two.transformers_["nir"].mean_, blocks["nir"][:24].mean(axis=0))
    saved = io.BytesIO()
    joblib.dump(fitted, saved)
    for part in (TensorPCA, PCA, StandardScaler, ColumnTransformer, LogisticRegression, _Blocks, MultimodalClassifier):
        monkeypatch.setattr(part, "fit", lambda *given, **options: pytest.fail("a prediction learned"))
    again = joblib.load(io.BytesIO(saved.getvalue()))
    np.testing.assert_allclose(again.predict_proba(blocks), alone.predict_proba(columns)[:, order], rtol=1e-6)
    assert again.predict(blocks).tolist() == alone.predict(columns).tolist()
    marker = blocks["image"][7, 0, 0].tobytes()
    assert marker not in saved.getvalue()  # The file has no training row.


def test_a_transform_that_reads_the_targets_has_those_of_its_rows():
    fitted = MultimodalRegressor({"nir": SelectKBest(f_regression, k=2), "vis": None}, Ridge(), missing_source_policy="zero_with_indicator")
    present = np.arange(30) % 3 != 0
    fitted.fit(X, Y, source_masks={"nir": present, "vis": np.ones(30, dtype=bool)})
    np.testing.assert_allclose(fitted.transformers_["nir"].scores_, f_regression(X["nir"][present], Y[present])[0])


def test_rows_without_any_source_have_the_prediction_of_zeros(monkeypatch):
    blocks, y = _cohort()
    options = {"missing_source_policy": "zero_with_indicator"}
    models = [MultimodalRegressor(_parts(), Ridge(), **options).fit(blocks, y), MultimodalClassifier(_parts(), LogisticRegression(), **options).fit(blocks, y > 0)]
    nothing = {name: np.zeros(N, dtype=bool) for name in blocks}
    for part in (TensorPCA, StandardScaler, ColumnTransformer):
        monkeypatch.setattr(part, "transform", lambda *given: pytest.fail("a transform read hidden rows"))
    hidden, _ = _cohort(np.nan)
    regressor, classifier = models
    np.testing.assert_allclose(regressor.predict(hidden, source_masks=nothing), np.full(N, regressor.model_.intercept_))
    np.testing.assert_allclose(classifier.predict_proba(hidden, source_masks=nothing)[:, 1], 1 / (1 + np.exp(-classifier.model_.intercept_[0])))


def test_the_indicator_adds_one_column_even_when_every_row_is_present():
    masks = {name: np.ones(30, dtype=bool) for name in X}
    plain = MultimodalRegressor({"nir": None, "vis": None}, Ridge())
    np.testing.assert_array_equal(clone(plain).fit(X, Y, source_masks=masks).predict(X, source_masks=masks), plain.fit(X, Y).predict(X))
    marked = clone(clone(plain).set_params(missing_source_policy="zero_with_indicator")).fit(X, Y)
    assert plain.output_widths_ == {"nir": 4, "vis": 4} and marked.output_widths_ == {"nir": 5, "vis": 5}


@pytest.fixture
def no_fit(monkeypatch):
    for part in (TensorPCA, StandardScaler, ColumnTransformer):
        monkeypatch.setattr(part, "fit", lambda *given, **options: pytest.fail("a transform learned"))


@pytest.mark.parametrize("change", [
    lambda masks: masks.pop("table"),
    lambda masks: masks.update(other=masks["nir"]),
    lambda masks: masks.update(table=np.ones(N, dtype=int)),
    lambda masks: masks.update(table=np.flatnonzero(masks["table"])),
    lambda masks: masks.update(table=np.ones((N, 1), dtype=bool)),
    lambda masks: masks.update(table=np.ones(N - 1, dtype=bool)),
    lambda masks: masks.update(table=np.ma.array(masks["table"], mask=~masks["table"])),
], ids=["missing", "unknown", "numbers", "positions", "columns", "short", "masked"])
def test_masks_have_one_answer_for_each_row_of_each_source(change, no_fit):
    """Hidden rows whose mask is left out would teach the model."""
    blocks, y = _cohort()
    masks = dict(MASKS)
    change(masks)
    with pytest.raises(ValueError, match="`source_masks`.*table"):
        MultimodalRegressor(_parts(), Ridge(), missing_source_policy="zero_with_indicator").fit(blocks, y, source_masks=masks)


@pytest.mark.parametrize(("options", "masks", "message"), [
    ({"source_weights": {"nir": -1.0}}, None, "`source_weights` gives -1.0 for `nir`"),
    ({"source_weights": {"table": np.inf}}, None, "`source_weights` gives inf for `table`"),
    ({"source_weights": {"table": np.nan}}, None, "`source_weights` gives nan for `table`"),
    ({"source_weights": {"other": 1.0}}, None, "`source_weights` names `other`"),
    ({"missing_source_policy": "impute"}, None, "'impute'"),
    ({"missing_source_policy": "zero_with_indicator"}, {**MASKS, "table": np.zeros(N, dtype=bool)}, "No training sample has the source `table`"),
])
def test_wrong_settings_stop_before_a_transform_learns(options, masks, message, no_fit):
    blocks, y = _cohort()
    with pytest.raises(ValueError, match=message):
        MultimodalRegressor(_parts(), Ridge(), **options).fit(blocks, y, source_masks=masks)


@pytest.mark.parametrize("y", [None, np.arange(N) + 0.5, np.ones((N, 2)), np.tile([0, 1], 17), np.array([0, 1, np.nan] * 12)], ids=["none", "numbers", "columns", "short", "nan"])
def test_a_classifier_needs_one_class_for_each_row(y, no_fit):
    with pytest.raises(ValueError):
        MultimodalClassifier(_parts(), LogisticRegression()).fit(_cohort()[0], y)
    with pytest.raises(ValueError, match="`Ridge` is none"):
        MultimodalClassifier(_parts(), Ridge()).fit(_cohort()[0], np.arange(N) % 2)


def test_new_rows_have_the_shape_that_the_model_learned():
    """The two sources have eight columns together before and after."""
    fitted = MultimodalRegressor({"nir": None, "vis": None}, Ridge()).fit(X, Y)
    both = np.hstack([X["nir"], X["vis"]])
    with pytest.raises(ValueError, match=r"shape \(4,\) from the source `nir`, and these have \(3,\)"):
        fitted.predict({"nir": both[:, :3], "vis": both[:, 3:]})
    with pytest.raises(ValueError, match=r"source `image` gives \(3, 4, 2\)"):
        MultimodalRegressor({"image": None}, DummyRegressor()).fit({"image": _cohort()[0]["image"]}, _cohort()[1])
    for unfitted in (MultimodalRegressor(_parts(), Ridge()).predict, MultimodalClassifier(_parts(), LogisticRegression()).predict_proba, TensorPCA().transform):
        with pytest.raises(NotFittedError):
            unfitted(_cohort()[0])


def test_the_weights_go_to_the_steps_that_learn():
    weights = np.resize([1.0, 0.5, 0.25], 30)
    model = MultimodalRegressor({"nir": make_pipeline(FunctionTransformer(np.tanh), StandardScaler()), "vis": None}, Ridge()).fit(X, Y, sample_weight=weights)
    nir = np.tanh(X["nir"])
    columns = np.hstack([StandardScaler().fit(nir, sample_weight=weights).transform(nir), X["vis"]])
    np.testing.assert_allclose(model.predict(X), Ridge().fit(columns, Y, sample_weight=weights).predict(columns))
    with pytest.raises(ValueError, match="`PCA` takes no sample weights"):
        MultimodalRegressor({"nir": PCA(2), "vis": None}, Ridge()).fit(X, Y, sample_weight=weights)
    with pytest.raises(ValueError, match="`MBPLS` takes no sample weights beside its blocks"):
        MultimodalRegressor({"nir": None, "vis": None}, roles.MBPLS(n_components=2), fusion="intermediate").fit(X, Y, sample_weight=weights)


class _Changed(TransformerMixin, BaseEstimator):
    """A transform that gives something else once its rows are not those of its fit."""

    def __init__(self, change=None):
        self.change = change

    def fit(self, X, y=None):
        self.learned_ = len(X)
        return self

    def transform(self, X):
        return X if len(X) == self.learned_ else self.change(X)


@pytest.mark.parametrize("policy", ["error", "zero_with_indicator"])
@pytest.mark.parametrize("fusion", ["early", "intermediate"])
def test_a_transform_gives_new_samples_the_shape_of_the_fit(policy, fusion):
    """One row would stand for every sample, and two sources could exchange a column."""
    model = Ridge() if fusion == "early" else _BlockRidge()
    new = {name: block[:3] for name, block in X.items()}
    for changes, message in [
        ((lambda rows: rows[:1], lambda rows: rows), r"source `nir` gives an array of shape \(1, 4\) for 3 samples"),
        ((lambda rows: rows[:, :3], lambda rows: np.hstack([rows, rows[:, :1]])), r"source `nir` gives an array of shape \(3, 3\) for 3 samples, and the model needs \(4,\)"),
    ]:
        parts = {name: _Changed(change) for name, change in zip(X, changes, strict=True)}
        fitted = MultimodalRegressor(parts, model, fusion=fusion, missing_source_policy=policy).fit(X, Y)
        with pytest.raises(ValueError, match=message):
            fitted.predict(new)


def test_the_estimators_say_what_they_are():
    from nirs4all.operators.models import MultimodalClassifier as Public

    assert Public is MultimodalClassifier
    regressor, classifier = MultimodalRegressor({"nir": None}, Ridge()), MultimodalClassifier({"nir": None}, LogisticRegression())
    assert is_regressor(regressor) and get_tags(regressor).target_tags.multi_output
    assert is_classifier(classifier) and not get_tags(classifier).target_tags.multi_output
    margins = MultimodalClassifier({"nir": None}, LinearSVC())
    assert hasattr(classifier, "predict_proba") and not hasattr(margins, "predict_proba")
    assert not hasattr(margins.fit({"nir": X["nir"]}, Y > 0), "predict_proba")
    changed = regressor.set_params(transformers__nir__n_components=2, model__alpha=3.0, transformers__nir=TensorPCA(1), model=Ridge())
    assert (changed.transformers["nir"].n_components, changed.model.alpha) == (2, 3.0)
    with pytest.raises(ValueError, match="source_weights__nir"):
        changed.set_params(source_weights__nir__scale=0.5)
    assert changed.source_weights is None
