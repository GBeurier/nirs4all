"""Methods feasibility must precede both native loading and host fitting."""
import ctypes as ct
import os
from pathlib import Path
from unittest.mock import Mock, patch

import dag_ml
import numpy as np
import pytest
from nirs4all_core import methods
from nirs4all_core.methods.classification import (
    METHOD,
    SOURCE_ORDER,
    MethodsMultimodalClassifierController,
)
from nirs4all_core.methods.multimodal import MethodsMultimodalController


def _dense_regression_controller(x: np.ndarray, y: np.ndarray):
    ids = ["id-c", "id-a", "id-d", "id-b"]
    values = {"nir": x, "image": x, "series": x, "metadata": np.array([[1.0, "red"]] * 4, dtype=object)}
    schemas = {
        name: {"representation_id": representation, "input_shape": [2], "dtype": str(values[name].dtype), "identity": "{}"}
        for name, representation in zip(SOURCE_ORDER, ("signal_1d", "rgb_image", "series_mv", "tabular_mixed"), strict=True)
    }
    operator = {
        "type": "N4mMultimodalPipeline",
        "source_schemas": schemas,
        "recipe": {
            "schema_version": 1, "fusion": "early", "source_order": ["nir"],
            "encoders": {"nir": {"kind": "standard_scaler", "with_mean": True, "with_std": True}},
            "source_weights": {"nir": 1.0},
            "model": {"method_id": "models.regularized.ridge",
                      "params": {"alpha": 0.1, "center_x": True, "center_y": True, "scale_x": False}},
        },
    }
    controller = MethodsMultimodalController(
        operators={"model": operator},
        sources={name: {"sample_ids": ids, "values": values[name], "descriptor": schema} for name, schema in schemas.items()},
        targets={"sample_ids": ids, "values": y},
    )
    task = {
        "phase": "REFIT", "run_id": "dense-borrow", "seed": 1,
        "node_plan": {"kind": "model", "node_id": "model", "controller_id": controller.controller_id,
                      "controller_version": "1.0.0", "params_fingerprint": "fold-params"},
        "data_views": {"x": {"partition": "full_train", "sample_ids": ids, "source_ids": list(SOURCE_ORDER)}},
    }
    return controller, task


@pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="explicit native Methods runtime required")
def test_full_immutable_rows_reach_native_methods_with_original_pointers():
    from n4m.roles import _multimodal

    x = np.frombuffer(np.array([[0, 4], [1, 0], [3, 5], [2, 1]], dtype=np.float64).tobytes()).reshape(4, 2)
    y = np.frombuffer(np.array([1.0, 6.0, -2.0, 4.0]).tobytes())
    _multimodal._api()
    native_fit = _multimodal.lib.n4m_multimodal_pipeline_fit
    observed = []

    def observe(context, model, count, sources, target):
        assert count == 1
        view = sources[0]
        assert view.name == b"nir" and view.numeric_dtype == 1
        assert tuple(view.shape[i] for i in range(view.rank)) == (4, 2)
        assert tuple(view.strides[i] for i in range(view.rank)) == (2, 1)
        target_view = ct.cast(target, ct.POINTER(_multimodal.MatrixView)).contents
        assert (target_view.rows, target_view.cols, target_view.row_stride, target_view.dtype) == (4, 1, 1, 1)
        observed.append((view.numeric_data, target_view.data))
        return native_fit(context, model, count, sources, target)

    controller, task = _dense_regression_controller(x, y)
    with controller, patch.object(_multimodal.lib, "n4m_multimodal_pipeline_fit", observe):
        result = controller.operator(task)
        view = task["data_views"]["x"]
        view["sample_ids"] = ["id-d", "id-c"]
        ids, blocks = controller._features(task, "full_train")
        targets = controller._targets(ids)
        assert not np.shares_memory(blocks["nir"], x)
        assert not np.shares_memory(targets, y)
        np.testing.assert_array_equal(blocks["nir"], x[[2, 0]])
        np.testing.assert_array_equal(targets[:, 0], y[[2, 0]])
    assert observed == [(x.ctypes.data, y.ctypes.data)]
    assert result["predictions"][0]["sample_ids"] == ["id-c", "id-a", "id-d", "id-b"]
    np.testing.assert_array_equal(np.ravel(result["regression_targets"][0]["values"]), y)
    assert np.isfinite(result["predictions"][0]["values"]).all()


@pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="explicit native Methods runtime required")
def test_replay_permutation_only_moves_predictions_and_keeps_native_source_pointer():
    from n4m.roles import _multimodal

    x = np.frombuffer(np.array([[0, 4], [1, 0], [3, 5], [2, 1]], dtype=np.float64).tobytes()).reshape(4, 2)
    training, task = _dense_regression_controller(x, np.array([1.0, 6.0, -2.0, 4.0]))
    with training:
        fitted = training.operator(task)
        artifact, = fitted["artifacts"]
        payload = training.artifact({"operation": "export", "artifact_id": artifact["id"]})
    replay = MethodsMultimodalController(operators=training.operators, sources=training.sources, allow_fit=False)
    request = {**task["node_plan"], "artifact": artifact}
    native_predict = _multimodal.lib.n4m_multimodal_pipeline_predict
    observed = []

    def observe(context, model, count, sources, target):
        assert count == 1
        observed.append(sources[0].numeric_data)
        return native_predict(context, model, count, sources, target)

    with replay, patch.object(_multimodal.lib, "n4m_multimodal_pipeline_predict", observe):
        handle = replay.artifact({"operation": "hydrate", "request": request, "payload": payload})
        task.update(phase="PREDICT", input_handles={"x": handle}, artifact_inputs={"x": request})
        view = task["data_views"]["x"]
        ids = view["sample_ids"]
        view.update(partition="predict", sample_ids=sorted(ids))
        predicted, = replay.operator(task, borrowed_source="nir")["predictions"]
        assert predicted["sample_ids"] == sorted(ids)
        expected = dict(zip(ids, fitted["predictions"][0]["values"], strict=True))
        assert len({row[0] for row in expected.values()}) == len(ids)
        assert predicted["values"] == [expected[sample] for sample in sorted(ids)]
        for invalid in (ids[:-1], [*ids[:-1], ids[0]], [*ids[:-1], "unknown"]):
            view["sample_ids"] = invalid
            with pytest.raises(ValueError, match="complete"):
                replay.operator(task, borrowed_source="nir")
        view.update(sample_ids=ids, columns=["nir"])
        with pytest.raises(ValueError, match="unprojected"):
            replay.operator(task, borrowed_source="nir")
        assert observed == [x.ctypes.data]


@pytest.mark.parametrize("readonly", ["none", "alias", "owner"])
def test_mutable_backing_is_isolated_and_nonidentical_scopes_gather(readonly):
    original_x = np.arange(8, dtype=float).reshape(4, 2).copy()
    original_y = np.array([3.0, 1.0, 7.0, 8.0])
    x, y = original_x.view(), original_y.view()
    if readonly != "none":
        x.setflags(write=False)
        y.setflags(write=False)
    if readonly == "owner":
        original_x.setflags(write=False)
        original_y.setflags(write=False)
    controller, task = _dense_regression_controller(x, y)
    with controller:
        view = task["data_views"]["x"]
        ids, features = controller._features(task, "full_train")
        targets = controller._targets(ids)
        assert not np.shares_memory(features["nir"], original_x)
        assert not np.shares_memory(targets, original_y)
        np.testing.assert_array_equal(features["nir"], [[0, 1], [2, 3], [4, 5], [6, 7]])
        np.testing.assert_array_equal(targets[:, 0], [3, 1, 7, 8])
        original_x.setflags(write=True)
        original_y.setflags(write=True)
        original_x[:] = -1
        original_y[:] = -2
        np.testing.assert_array_equal(features["nir"], [[0, 1], [2, 3], [4, 5], [6, 7]])
        np.testing.assert_array_equal(targets[:, 0], [3, 1, 7, 8])
        for order in ([2, 0, 3, 1], [2, 0]):
            view["sample_ids"] = [ids[i] for i in order]
            original_x[:] = np.arange(8).reshape(4, 2)
            original_y[:] = [3, 1, 7, 8]
            selected, blocks = controller._features(task, "full_train")
            assert selected == [ids[i] for i in order]
            np.testing.assert_array_equal(blocks["nir"], original_x[order])
            np.testing.assert_array_equal(controller._targets(selected)[:, 0], original_y[order])
        view["include_excluded"] = True
        with pytest.raises(ValueError, match="excluded fitting"):
            controller._features(task, "full_train")
        view["include_excluded"] = False
        view["sample_ids"] = ["unknown"]
        with pytest.raises(ValueError, match="Unknown source sample IDs"):
            controller._features(task, "full_train")
        with pytest.raises(ValueError, match="Unknown target sample IDs"):
            controller._targets(view["sample_ids"])


def _check_fit_refusal(components: int, pca: int, refusal: str, *, regression: bool = False, proposal: int | None = None) -> None:
    ids = ["a", "b", "c", "d", "e", "f"]
    schemas = {
        name: {
            "representation_id": representation,
            "input_shape": [6 if name == "image" else 2],
            "dtype": "float64",
            "identity": "{}",
        }
        for name, representation in zip(
            SOURCE_ORDER, ("signal_1d", "rgb_image", "series_mv", "tabular_mixed"), strict=True
        )
    }
    sources = {
        name: {
            "sample_ids": ids,
            "values": [[1.0, "x"]] * len(ids) if name == "metadata"
            else np.ones((len(ids), *schema["input_shape"])),
            "descriptor": schema,
        }
        for name, schema in schemas.items()
    }
    operator = {
        "type": "N4mMultimodalClassifierPipeline",
        "classification": {"schema_version": 1, "class_labels": [0, 1], "label_names": ["a", "b"]},
        "source_schemas": schemas,
        "recipe": {
            "schema_version": 1,
            "fusion": "early",
            "source_order": ["image"],
            "encoders": {"image": {"kind": "tensor_pca", "n_components": pca, "whiten": False, "random_state": 1}},
            "source_weights": {"image": 1.0},
            "model": {"method_id": METHOD, "params": {"n_components": components, "max_iter": 40}},
        },
    }
    controller_type = MethodsMultimodalClassifierController
    if regression:
        del operator["classification"]
        operator["type"] = "N4mMultimodalPipeline"
        operator["recipe"]["model"] = {
            "method_id": "models.regularized.ridge",
            "params": {"alpha": 1.0, "center_x": True, "center_y": True, "scale_x": False},
        }
        controller_type = MethodsMultimodalController
    controller = controller_type(
        operators={"model": operator}, sources=sources,
        targets={"sample_ids": ids, "values": [0, 1, 0, 1, 0, 1]},
    )
    task = {
        "node_plan": {
            "kind": "model", "node_id": "model", "controller_id": controller.controller_id,
            "controller_version": "1.0.0",
        },
        "phase": "FIT_CV",
        "data_views": {
            partition: {"partition": partition, "sample_ids": rows, "source_ids": list(SOURCE_ORDER)}
            for partition, rows in (("fold_train", ids[:4]), ("fold_validation", ids[4:]))
        },
    }
    if proposal is not None:
        key = "transformers__image__n_components" if regression else "model__n_components"
        task["node_plan"]["params"] = {key: proposal}
    constructor = Mock()
    with (
        patch.dict("sys.modules", {"n4m": Mock(MultimodalClassifierPipeline=constructor, MultimodalPipeline=constructor)}),
        pytest.raises(ValueError, match=refusal),
    ):
        controller.operator(task)
    constructor.assert_not_called()
    assert not controller.audit


def test_classifier_rejects_oversized_proposal_before_fit() -> None:
    _check_fit_refusal(1, 2, "PLS-logistic working set", proposal=4096)


def test_pca_is_bounded_by_inner_fit_rows_even_when_outer_width_and_rows_suffice() -> None:
    # Six available rows and six features, but only four training IDs in this invocation.
    _check_fit_refusal(1, 2, "PCA components exceed raw width or native training scope", regression=True, proposal=5)


def test_classifier_fit_refuses_components_exceeding_scope() -> None:
    _check_fit_refusal(4, 4, "PLS-logistic components exceed a native training scope")


def test_classifier_fit_refuses_components_exceeding_width() -> None:
    _check_fit_refusal(3, 2, "components exceed the declared guaranteed encoded feature width")


@pytest.mark.parametrize("pca", [5, 6])
def test_classifier_fit_refuses_encoder_pca_exceeding_scope(pca: int) -> None:
    _check_fit_refusal(1, pca, "classifier encoder PCA count exceeds a native training scope")


def test_execute_methods_training_refuses_infeasible_plan_before_fit(tmp_path: Path) -> None:
    # Synthetic grouped classification request, re-signed by TrainingRequest::compute_fingerprint
    # after setting model__n_components to the smallest training fold size (24).
    request = (Path(__file__).parent / "fixtures" / "infeasible_classifier.json").read_text()
    # The callback-free lane cannot construct a controller without the runtime.
    # No provider or library is available, so either attempted access would fail differently.
    with pytest.raises(dag_ml.DagMlError, match="PLS-logistic components exceed a native training scope"):
        methods.execute_methods_training_json(
            request, "{}", "{}", "{}", "{}", tmp_path / "absent.so",
            "outcome:test", "run:test", "bundle:test",
        )
