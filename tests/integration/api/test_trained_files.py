"""Trained operators of other programs: in `predict`, and as steps of a recipe."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import lines, numbers

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 6))
Y = X @ np.array([1.0, -2.0, 0.5, 0.0, 1.0, 3.0]) + RNG.normal(scale=0.1, size=60)
NEW = RNG.normal(size=(7, 6))
LABELS = np.array(["wheat", "barley", "rice"])[np.digitize(Y, [-1.5, 1.5])]
FOLDS = KFold(3)


def run(recipe, y=Y):
    with pytest.warns(UserWarning, match="was trained before this run"):
        return nirs4all.run(recipe, (X, y), random_state=1, save_artifacts=False)


@pytest.fixture
def opposite(tmp_path):
    """A model of `-y`: a run that trains it again would predict `y`."""
    model = Ridge().fit(X, -Y)
    joblib.dump(model, tmp_path / "opposite.joblib")
    return model, tmp_path / "opposite.joblib"


def test_predict_reads_the_file_of_a_model(opposite):
    model, path = opposite
    answer = nirs4all.predict(path, NEW, sample_ids=list("abcdefg"))
    np.testing.assert_array_equal(numbers(answer.predicted), model.predict(NEW))
    assert nirs4all.load_model(path).name == "opposite.joblib"
    assert list(answer.sample_ids) == list("abcdefg")
    np.testing.assert_array_equal(numbers(nirs4all.predict(model, NEW).predicted), model.predict(NEW))
    np.testing.assert_array_equal(numbers(nirs4all.predict(str(path), {"X": NEW}).predicted), model.predict(NEW))


def test_predict_gives_the_classes_of_a_classifier(tmp_path):
    model = RandomForestClassifier(20, random_state=0).fit(X, LABELS)
    joblib.dump(model, tmp_path / "forest.pkl")
    answer = nirs4all.predict(tmp_path / "forest.pkl", NEW)
    assert answer.predicted.tolist() == model.predict(NEW).tolist()
    assert answer.classes == ["barley", "rice", "wheat"]
    np.testing.assert_array_equal(answer.probabilities, model.predict_proba(NEW))


@pytest.mark.parametrize("form", ["path", "text", "file", "object", "frozen", "alone"])
def test_a_recipe_does_not_train_a_trained_model(opposite, tmp_path, form):
    model, path = opposite
    step = {
        "path": {"model": path}, "text": {"model": str(path)}, "file": {"model": {"file": str(path)}},
        "object": {"model": nirs4all.trained(model)}, "frozen": {"model": FrozenEstimator(model)}, "alone": str(path),
    }[form]
    result = run([FOLDS, step])
    np.testing.assert_allclose(nirs4all.predict(result, NEW).predicted, model.predict(NEW), rtol=1e-12)
    path.unlink()
    exported = result.export(tmp_path / "run.n4a")
    np.testing.assert_allclose(nirs4all.predict(exported, NEW).predicted, model.predict(NEW), rtol=1e-12)
    # The stored operator, and not its file, serves a training on other rows.
    with pytest.warns(UserWarning, match="was trained before this run"):
        again = nirs4all.retrain(exported, (X[:40], Y[:40]))
    np.testing.assert_allclose(nirs4all.predict(again, NEW).predicted, model.predict(NEW), rtol=1e-12)


def test_an_object_of_the_recipe_is_still_trained(opposite):
    result = nirs4all.run([FOLDS, {"model": opposite[0]}], (X, Y), random_state=1, save_artifacts=False)
    assert np.corrcoef(numbers(nirs4all.predict(result, NEW).predicted), -opposite[0].predict(NEW))[0, 1] > 0.99


def test_a_trained_transformer_prepares_the_data(tmp_path):
    scaler = StandardScaler().fit(X * 100 + 5)
    joblib.dump(scaler, tmp_path / "scaler.joblib")
    direct = PLSRegression(3, scale=False).fit(scaler.transform(X), Y)
    for step in ("scaler.joblib", {"preprocessing": "scaler.joblib"}):
        step = {key: str(tmp_path / value) for key, value in step.items()} if isinstance(step, dict) else str(tmp_path / step)
        result = run([step, FOLDS, PLSRegression(3, scale=False)])
        np.testing.assert_allclose(numbers(nirs4all.predict(result, NEW).predicted), direct.predict(scaler.transform(NEW)).ravel(), rtol=1e-9)


def test_a_trained_pca_and_a_trained_model_give_columns(tmp_path, opposite):
    pca = PCA(2).fit(X[:30])
    for fitted, columns in ((pca, pca.transform), (opposite[0], lambda rows: opposite[0].predict(rows).reshape(-1, 1))):
        result = run([{"preprocessing": nirs4all.trained(fitted)}, FOLDS, Ridge()])
        direct = Ridge().fit(columns(X), Y)
        np.testing.assert_allclose(numbers(nirs4all.predict(result, NEW).predicted), direct.predict(columns(NEW)), rtol=1e-9)


def test_a_trained_step_on_the_target(tmp_path):
    scaler = StandardScaler().fit((Y * 10 + 3).reshape(-1, 1))
    joblib.dump(scaler, tmp_path / "target.joblib")
    result = run([{"y_processing": str(tmp_path / "target.joblib")}, FOLDS, Ridge()])
    direct = Ridge().fit(X, scaler.transform(Y.reshape(-1, 1)).ravel())
    expected = scaler.inverse_transform(direct.predict(NEW).reshape(-1, 1)).ravel()
    np.testing.assert_allclose(numbers(nirs4all.predict(result, NEW).predicted), expected, rtol=1e-9)


def test_a_trained_classifier_keeps_its_classes(tmp_path):
    model = LogisticRegression().fit(X, LABELS)
    joblib.dump(model, tmp_path / "classes.joblib")
    result = run([FOLDS, {"model": str(tmp_path / "classes.joblib")}], LABELS)
    answer = nirs4all.predict(result.export(tmp_path / "run.n4a"), NEW)
    assert numbers(answer.predicted).tolist() == model.predict(NEW).tolist()
    np.testing.assert_allclose(answer.probabilities, model.predict_proba(NEW), rtol=1e-9)
    assert result.best.score() > 0.85


def test_a_classifier_of_other_classes_is_refused(tmp_path):
    joblib.dump(LogisticRegression().fit(X, np.where(Y > 0, "maize", "rice")), tmp_path / "other.joblib")
    with pytest.raises(Exception, match="knows the class `maize`, which this dataset does not have"):
        nirs4all.run([FOLDS, {"model": str(tmp_path / "other.joblib")}], (X, LABELS), save_artifacts=False)


def test_trained_models_in_a_comparison_and_in_a_stack(opposite):
    good = nirs4all.trained(make_pipeline(StandardScaler(), Ridge()).fit(X, Y))
    result = run([FOLDS, {"model": {"_or_": [str(opposite[1]), good, PLSRegression(1)]}}])
    assert len(result.models) >= 3
    assert result.best.name == "Pipeline"
    assert {row["name"] for row in lines(result)} >= {"opposite.joblib", "Pipeline", "PLSRegression"}
    stacked = run([FOLDS, {"branch": [[{"model": str(opposite[1])}], [PLSRegression(2)]]}, {"merge": "predictions"}, {"model": Ridge()}])
    assert np.corrcoef(numbers(nirs4all.predict(stacked, X).predicted), Y)[0, 1] > 0.99


def test_other_columns_a_changed_file_and_an_unknown_file(opposite, tmp_path):
    with pytest.raises(ValueError, match="was trained on 6 columns, and receives 4"):
        nirs4all.predict(opposite[1], NEW[:, :4])
    with pytest.raises(Exception, match="was trained on 6 columns, and receives 4"):
        nirs4all.run([FOLDS, {"model": str(opposite[1])}], (X[:, :4], Y), save_artifacts=False)
    with pytest.raises(FileNotFoundError, match="There is no model file"):
        nirs4all.run([FOLDS, {"model": "absent.joblib"}], (X, Y), save_artifacts=False)
    joblib.dump({"weights": 3}, tmp_path / "no_model.joblib")
    with pytest.raises(ValueError, match="no `predict` and no `transform`"):
        nirs4all.predict(tmp_path / "no_model.joblib", NEW)


class TestNetworks:
    """Networks of PyTorch and Keras, whole and as weights alone."""

    @pytest.fixture
    def network(self):
        torch = pytest.importorskip("torch")
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Linear(6, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))

    def expected(self, network, rows=NEW):
        import torch

        with torch.no_grad():
            return network(torch.tensor(rows, dtype=torch.float32)).numpy().ravel()

    @pytest.mark.torch
    @pytest.mark.parametrize("suffix", [".pt", ".pth", ".ckpt"])
    def test_a_whole_network(self, network, tmp_path, suffix):
        import torch

        path = tmp_path / f"network{suffix}"
        torch.save({"model": network, "epoch": 3} if suffix == ".ckpt" else network, path)
        np.testing.assert_allclose(nirs4all.predict(path, NEW).predicted, self.expected(network), rtol=1e-6)
        result = run([FOLDS, {"model": str(path)}])
        exported = result.export(tmp_path / "run.n4a")
        np.testing.assert_allclose(numbers(nirs4all.predict(exported, NEW).predicted), self.expected(network), rtol=1e-6)

    @pytest.mark.torch
    def test_weights_alone_need_their_network(self, tmp_path):
        torch = pytest.importorskip("torch")
        network = torch.nn.Linear(6, 1)
        path = tmp_path / "weights.pt"
        torch.save({"state_dict": network.state_dict()}, path)
        with pytest.raises(ValueError, match="holds the weights of a network without its layers"):
            nirs4all.predict(path, NEW)
        spec = {"file": str(path), "class": "torch.nn.Linear", "params": {"in_features": 6, "out_features": 1}}
        result = run([FOLDS, {"model": spec}])
        np.testing.assert_allclose(numbers(nirs4all.predict(result, NEW).predicted), self.expected(network), rtol=1e-6)
        made = nirs4all.trained(path, network=torch.nn.Linear, params=spec["params"])
        np.testing.assert_allclose(nirs4all.predict(made, NEW).predicted, self.expected(network), rtol=1e-6)

    @pytest.mark.torch
    def test_a_network_gives_columns_to_another_model(self, network):
        import torch

        features = network[:2]
        result = run([{"preprocessing": nirs4all.trained(features)}, FOLDS, Ridge()])

        def columns(rows):
            with torch.no_grad():
                return features(torch.tensor(rows, dtype=torch.float32)).numpy().astype(float)

        np.testing.assert_allclose(numbers(nirs4all.predict(result, NEW).predicted), Ridge().fit(columns(X), Y).predict(columns(NEW)), rtol=1e-6)

    @pytest.mark.tensorflow
    @pytest.mark.parametrize("suffix", [".keras", ".h5", ".hdf5"])
    def test_a_keras_network(self, tmp_path, suffix):
        keras = pytest.importorskip("tensorflow").keras
        keras.utils.set_random_seed(0)
        network = keras.Sequential([keras.Input((6,)), keras.layers.Dense(4, "tanh"), keras.layers.Dense(1)])
        path = tmp_path / f"network{suffix}"
        network.save(path)
        expected = network.predict(NEW.astype(np.float32), verbose=0).ravel()
        np.testing.assert_allclose(nirs4all.predict(path, NEW).predicted, expected, rtol=1e-5)
        exported = run([FOLDS, {"model": str(path)}]).export(tmp_path / "run.n4a")
        np.testing.assert_allclose(numbers(nirs4all.predict(exported, NEW).predicted), expected, rtol=1e-5)

    @pytest.mark.tensorflow
    def test_a_classifier_and_a_saved_model(self, tmp_path):
        keras = pytest.importorskip("tensorflow").keras
        keras.utils.set_random_seed(0)
        network = keras.Sequential([keras.Input((6,)), keras.layers.Dense(3, "softmax")])
        network.export(tmp_path / "saved", verbose=False)
        scores = network.predict(NEW.astype(np.float32), verbose=0)
        np.testing.assert_allclose(nirs4all.predict(tmp_path / "saved", NEW).predicted, scores, rtol=1e-5)
        network.save(tmp_path / "classes.keras")
        result = run([FOLDS, {"model": str(tmp_path / "classes.keras")}], LABELS)
        answer = nirs4all.predict(result.export(tmp_path / "run.n4a"), NEW)
        np.testing.assert_allclose(answer.probabilities, scores, rtol=1e-5)
        assert numbers(answer.predicted).tolist() == np.array(["barley", "rice", "wheat"])[scores.argmax(axis=1)].tolist()


class TestCoreFiles:
    """`.onnx` and `.n4a`, which Core reads for every language."""

    @pytest.fixture
    def onnx(self, tmp_path):
        pytest.importorskip("onnxruntime")
        convert = pytest.importorskip("skl2onnx").to_onnx

        def write(model, name="model.onnx", **options):
            path = tmp_path / name
            path.write_bytes(convert(model, X[:1].astype(np.float32), **options).SerializeToString())
            return path

        return write

    def test_predict_reads_an_onnx(self, onnx):
        model = make_pipeline(StandardScaler(), Ridge()).fit(X, -Y)
        answer = nirs4all.predict(onnx(model), NEW, sample_ids=list("abcdefg"))
        np.testing.assert_allclose(answer.predicted, model.predict(NEW), rtol=1e-4)
        assert list(answer.sample_ids) == list("abcdefg")
        with pytest.raises(Exception, match="columns, and receives 4"):
            nirs4all.predict(onnx(model), NEW[:, :4])

    @pytest.mark.parametrize("options", [{}, {"options": {"zipmap": False}}])
    def test_an_onnx_classifier(self, onnx, tmp_path, options):
        model = LogisticRegression().fit(X, LABELS)
        path = onnx(model, **options)
        answer = nirs4all.predict(path, NEW)
        assert numbers(answer.predicted).tolist() == model.predict(NEW).tolist()
        np.testing.assert_allclose(answer.probabilities, model.predict_proba(NEW), atol=1e-5)
        exported = run([FOLDS, {"model": str(path)}], LABELS).export(tmp_path / "run.n4a")
        path.unlink()
        answer = nirs4all.predict(exported, NEW)
        assert numbers(answer.predicted).tolist() == model.predict(NEW).tolist()
        np.testing.assert_allclose(answer.probabilities, model.predict_proba(NEW), atol=1e-5)

    def test_an_onnx_in_each_place(self, onnx, tmp_path):
        model, scaler = Ridge().fit(X, -Y), StandardScaler().fit(X * 100 + 5)
        for step in (onnx(model), str(onnx(model)), {"model": onnx(model)}, {"model": {"file": str(onnx(model))}}):
            result = run([FOLDS, step])
            assert result.best.name == "model.onnx"
            np.testing.assert_allclose(numbers(nirs4all.predict(result, NEW).predicted), model.predict(NEW), rtol=1e-4)
        result = run([{"preprocessing": str(onnx(scaler, "scaler.onnx"))}, FOLDS, Ridge()])
        direct = Ridge().fit(scaler.transform(X), Y).predict(scaler.transform(NEW))
        np.testing.assert_allclose(numbers(nirs4all.predict(result, NEW).predicted), direct, rtol=1e-4)
        again = nirs4all.retrain(result.export(tmp_path / "run.n4a"), (X[:40], Y[:40]))
        direct = Ridge().fit(scaler.transform(X[:40]), Y[:40]).predict(scaler.transform(NEW))
        np.testing.assert_allclose(numbers(nirs4all.predict(again, NEW).predicted), direct, rtol=1e-4)

    def test_a_network_in_onnx(self, tmp_path):
        torch = pytest.importorskip("torch")
        pytest.importorskip("onnxruntime")
        torch.manual_seed(0)
        network = torch.nn.Sequential(torch.nn.Conv1d(1, 2, 3), torch.nn.Flatten(), torch.nn.Linear(8, 3))
        path = tmp_path / "network.onnx"
        torch.onnx.export(network, torch.zeros(1, 1, 6), path, input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, dynamo=False)
        with torch.no_grad():
            scores = network(torch.tensor(NEW[:, None], dtype=torch.float32)).softmax(dim=1).numpy()
        result = run([FOLDS, {"model": str(path)}], LABELS)
        answer = nirs4all.predict(result.export(tmp_path / "run.n4a"), NEW)
        np.testing.assert_allclose(answer.probabilities, scores, atol=1e-5)
        assert numbers(answer.predicted).tolist() == np.array(["barley", "rice", "wheat"])[scores.argmax(axis=1)].tolist()

    def test_a_n4a_is_a_step(self, tmp_path):
        first = nirs4all.run([StandardScaler(), FOLDS, {"model": PLSRegression(2)}], (X, -Y), random_state=1, save_artifacts=False)
        path = first.export(tmp_path / "first.n4a")
        expected = numbers(nirs4all.predict(first, NEW).predicted)
        result = run([FOLDS, {"model": str(path)}])
        exported = result.export(tmp_path / "second.n4a")
        columns = run([{"preprocessing": str(path)}, FOLDS, Ridge()])
        path.unlink()
        np.testing.assert_allclose(numbers(nirs4all.predict(exported, NEW).predicted), expected, rtol=1e-9)
        direct = Ridge().fit(nirs4all.predict(first, X).predicted.reshape(-1, 1), Y).predict(expected.reshape(-1, 1))
        np.testing.assert_allclose(numbers(nirs4all.predict(columns, NEW).predicted), direct, rtol=1e-9)

    def test_a_n4a_classifier_is_a_step(self, tmp_path):
        first = nirs4all.run([FOLDS, {"model": LogisticRegression()}], (X, LABELS), random_state=1, save_artifacts=False)
        path = first.export(tmp_path / "first.n4a")
        answer, expected = (nirs4all.predict(model, NEW) for model in (run([FOLDS, {"model": str(path)}], LABELS), first))
        assert numbers(answer.predicted).tolist() == numbers(expected.predicted).tolist()
        np.testing.assert_allclose(answer.probabilities, expected.probabilities, rtol=1e-9)


def test_calibration_and_robustness_take_a_file(tmp_path):
    model = Ridge().fit(X[:40], Y[:40])
    joblib.dump(model, tmp_path / "ridge.joblib")
    rows = (X[40:], Y[40:])
    from_file, from_object = (nirs4all.calibrate(source, rows, coverages=[0.8]) for source in (tmp_path / "ridge.joblib", model))
    assert from_file["guarantee"] == from_object["guarantee"]
    reports = [nirs4all.robustness(source, rows, [{"kind": "spectral_noise", "severity": 0.1}], random_state=0) for source in (str(tmp_path / "ridge.joblib"), model)]
    assert reports[0]["reference"]["metrics"] == reports[1]["reference"]["metrics"]
