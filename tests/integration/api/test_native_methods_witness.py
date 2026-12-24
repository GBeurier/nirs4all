"""Installed-wheel lifecycle proof for the strict native Methods witness."""

from __future__ import annotations

import json
import os
from importlib.metadata import requires, version
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from packaging.requirements import Requirement
from packaging.version import Version
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from nirs4all.api.native_archive_training import NativeMethodsArchiveRunResult
from nirs4all.pipeline.dagml.host_container import HostContainer, open_n4a_source
from nirs4all.pipeline.dagml.native_archive_replay import (
    predict_methods_archive_v2_raw_result,
    validate_methods_archive_v2,
)
from nirs4all.pipeline.dagml.native_client import DagMLNativeCoverageError
from tests._runner_guard import forbid_pipeline_runner

_REQUIRE_N4M = os.environ.get("NIRS4ALL_REQUIRE_N4M") == "1"

pytestmark = pytest.mark.methods


def _facet_member(container: HostContainer, kind: str, content_type: str) -> str:
    """The embedded root member of the one artifact Core declares for a DAG-ML facet."""

    (artifact,) = [
        artifact
        for artifact in container.manifest["artifacts"]
        if artifact["kind"] == kind and artifact["content_type"]["id"] == content_type and artifact["storage"]["kind"] == "embedded"
    ]
    return str(artifact["storage"]["root_member"])


def _require_installed_runtime() -> tuple[Any, Any]:
    """Import the published runtime only after the test removes library overrides."""

    try:
        import dag_ml
        import n4m
        from nirs4all_core import methods
    except Exception as error:  # pragma: no cover - exact loader failures depend on the host wheel
        message = f"installed Methods witness runtime is unavailable: {error}"
        if _REQUIRE_N4M:
            pytest.fail(message, pytrace=True)
        pytest.skip(message)
    if not callable(getattr(methods, "execute_methods_training", None)) or not isinstance(
        getattr(dag_ml, "TrainingResult", None), type
    ):
        message = "installed Core wheel does not expose the strict Methods TrainingResult surface"
        if _REQUIRE_N4M:
            pytest.fail(message, pytrace=True)
        pytest.skip(message)
    try:
        methods.configure_methods_runtime(n4m.library_path())
    except Exception as error:
        message = f"installed Core binding lacks usable Methods runtime support: {error}"
        if _REQUIRE_N4M:
            pytest.fail(message, pytrace=True)
        pytest.skip(message)
    return dag_ml, n4m


def test_installed_methods_archive_closes_through_the_public_dagml_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The portable native route retains archive bytes while closing its facade."""

    monkeypatch.delenv("N4M_LIB_PATH", raising=False)
    assert "N4M_LIB_PATH" not in os.environ
    dag_ml, n4m = _require_installed_runtime()
    assert callable(n4m.library_path)

    import nirs4all

    features = np.asarray(
        [[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0], [5.0, 0.0]],
        dtype=float,
    )
    targets = np.arange(6.0, dtype=float)
    result = nirs4all.run(
        [KFold(n_splits=3), {"model": PLSRegression(n_components=1)}],
        {"X": features, "y": targets, "sample_ids": [f"fit-{index}" for index in range(len(features))]},
        engine="native",
        save_charts=False,
    )

    assert type(result) is NativeMethodsArchiveRunResult
    training_result = result._native_training_result  # noqa: SLF001 - verify the installed facade exactly.
    assert type(training_result) is dag_ml.TrainingResult
    assert training_result.is_attached is True
    assert result.native_execution_is_live is True

    archive_path = result.export(tmp_path / "native-methods-witness.n4a")
    assert archive_path.is_file()
    reference = result.native_archive_reference
    assert reference is not None
    assert reference["archive_id"].startswith("archive:")
    assert len(reference["archive_sha256"]) == 64
    validate_methods_archive_v2(archive_path)

    result.close()

    assert training_result.is_attached is False
    assert result.native_execution_is_live is False


def test_installed_terminal_predict_is_callback_free_and_archives_without_a_receipt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise the published CV→REFIT→terminal-PREDICT facade end to end."""

    monkeypatch.delenv("N4M_LIB_PATH", raising=False)
    dag_ml, n4m = _require_installed_runtime()
    # Exercise supported installed wheels; exact patch pins would prevent the
    # lifecycle assertions below from validating a compatible runtime update.
    requirements = {requirement.name: requirement for item in requires("nirs4all") or [] if (requirement := Requirement(item)).name in {"dag-ml", "nirs4all-methods"}}
    assert set(requirements) == {"dag-ml", "nirs4all-methods"}
    for name, requirement in requirements.items():
        assert version(name) in requirement.specifier
    assert Version(dag_ml.version()) == Version(version("dag-ml"))
    from nirs4all_core import methods

    backend_abi = tuple(n4m.abi_version())
    assert backend_abi[0] == 2
    assert backend_abi >= (2, 6, 0)
    assert callable(getattr(methods, "execute_methods_cv_refit_terminal_predict", None))
    assert isinstance(getattr(methods, "MethodsTerminalPredictionResult", None), type)
    assert isinstance(getattr(methods, "MethodsTerminalPredictionReceipt", None), type)

    import nirs4all
    from nirs4all.api import native_training

    features = np.asarray(
        [[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0], [5.0, 0.0]],
        dtype=float,
    )
    targets = np.arange(6.0, dtype=float)
    training = {"X": features, "y": targets, "sample_ids": ["fit-z", "fit-a", "fit-y", "fit-b", "fit-x", "fit-c"]}
    pipeline = [KFold(n_splits=3, shuffle=False), {"model": PLSRegression(n_components=1)}]

    def runtime_reached(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("invalid strict terminal request reached the native runtime")

    with monkeypatch.context() as preflight:
        preflight.setattr(native_training, "resolve_methods_library_path", runtime_reached)
        preflight.setattr(
            native_training.DagMLNativeClient,
            "execute_methods_cv_refit_terminal_predict",
            runtime_reached,
        )
        with pytest.raises(ValueError, match="feature widths"):
            nirs4all.run(
                pipeline,
                training,
                engine="native",
                save_charts=False,
                terminal_predict={"X": np.ones((2, 3)), "sample_ids": ["bad-a", "bad-b"]},
            )
        with pytest.raises(ValueError, match="target-free"):
            nirs4all.run(
                pipeline,
                training,
                engine="native",
                save_charts=False,
                terminal_predict={
                    "X": np.ones((2, 2)),
                    "sample_ids": ["bad-a", "bad-b"],
                    "external_oof": {"cache": "forbidden"},
                },
            )

    def generic_methods_training_reached(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("strict terminal prediction selected generic Methods training")

    terminal_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    native_terminal_predict = methods.execute_methods_cv_refit_terminal_predict

    def observe_terminal_predict(*args: object, **kwargs: object) -> object:
        terminal_calls.append((args, kwargs))
        assert len(args) == 7
        assert "op_callback" not in kwargs
        return native_terminal_predict(*args, **kwargs)

    forbid_pipeline_runner(monkeypatch)
    monkeypatch.setattr(
        native_training.DagMLNativeClient,
        "execute_methods_training",
        generic_methods_training_reached,
    )
    monkeypatch.setattr(methods, "execute_methods_training", generic_methods_training_reached)
    monkeypatch.setattr(methods, "execute_methods_cv_refit_terminal_predict", observe_terminal_predict)
    result = nirs4all.run(
        pipeline,
        training,
        engine="native",
        save_charts=False,
        terminal_predict={
            "X": np.asarray([[8.0, 0.0], [-1.0, 4.0]], dtype=float),
            "sample_ids": ["predict-z", "predict-a"],
        },
    )
    try:
        assert type(result) is nirs4all.NativeMethodsRunResult
        assert len(terminal_calls) == 1
        execution = result.native_estimator.native_training_execution_
        assert not hasattr(execution, "op_callback")
        assert execution.run_id.startswith("run:nirs4all.strict_terminal.")

        witness = result._live_witness  # noqa: SLF001 - assert the opaque native authority remains exact.
        raw_terminal_result = witness._terminal_result  # noqa: SLF001 - public result intentionally keeps it private.
        receipt = result.terminal_receipt
        assert type(raw_terminal_result) is methods.MethodsTerminalPredictionResult
        assert type(receipt) is methods.MethodsTerminalPredictionReceipt
        assert raw_terminal_result.terminal_receipt is receipt
        for native_type in (methods.MethodsTerminalPredictionResult, methods.MethodsTerminalPredictionReceipt):
            with pytest.raises(TypeError):
                native_type()
            with pytest.raises(TypeError):
                object.__new__(native_type)
        with pytest.raises((AttributeError, TypeError)):
            object.__setattr__(receipt, "terminal_run_id", "forged:terminal")

        terminal_prediction = result.terminal_prediction
        assert terminal_prediction["sample_ids"] == ["predict-a", "predict-z"]
        values_by_sample_id = dict(zip(terminal_prediction["sample_ids"], terminal_prediction["values"], strict=True))
        assert values_by_sample_id["predict-a"][0] < values_by_sample_id["predict-z"][0]
        claim = result.native_execution_claim
        assert claim.execution_entrypoint == "nirs4all_core.methods.execute_methods_cv_refit_terminal_predict"
        assert claim.terminal_run_id == f"{execution.run_id}:methods-terminal-predict"
        assert claim.receipt_fingerprint == receipt.receipt_fingerprint

        result.close()
        result.close()
        assert result.terminal_receipt is receipt
        assert result.native_execution_is_live is False
        with pytest.raises(DagMLNativeCoverageError, match="no longer attached"):
            _ = result.native_execution_claim

        archive_path = result.export(tmp_path / "native-terminal.n4a")
        assert archive_path.is_file()
        validate_methods_archive_v2(archive_path)
        with open_n4a_source(archive_path) as source:
            assert source.kind == "native"
            archive = source.container
            names = archive.namelist()
            declared = {(artifact["kind"], artifact["content_type"]["id"]) for artifact in archive.manifest["artifacts"]}
            outcome_payload = archive.read_json(_facet_member(archive, "result", "dagml.training_outcome"))
            package_bytes = archive.read(_facet_member(archive, "model", "dagml.portable_predictor_package"))
            archive_json = "\n".join(
                [json.dumps(archive.manifest), *(archive.read(name).decode("utf-8") for name in names if name.endswith(".json"))]
            )
        # A terminal run retains no prediction cache: the container declares no cache facet
        # and the archived outcome and execution bundle carry none.
        assert not any(kind == "prediction" or content_type == "dagml.prediction_cache_payload_set" for kind, content_type in declared)
        assert outcome_payload["execution_bundle"]["prediction_caches"] == []
        assert outcome_payload["portable_prediction_caches"] is None
        assert all("receipt" not in name.lower() for name in names)
        assert "terminal_run_id" not in archive_json
        assert "receipt_fingerprint" not in archive_json
        assert receipt.terminal_run_id not in archive_json
        assert receipt.receipt_fingerprint not in archive_json

        from nirs4all_core import read_portable_predictor_package_v2

        assert read_portable_predictor_package_v2(str(archive_path)) == package_bytes
        package = dag_ml.PortablePredictorPackage(package_bytes.decode("utf-8"))
        assert package.to_dict()["schema_version"] == 2
        replay = predict_methods_archive_v2_raw_result(
            archive_path,
            np.asarray([[4.0, 3.0], [8.0, 0.0]], dtype=float),
            sample_ids=["fresh-z", "fresh-a"],
        )
        assert replay.sample_ids == ("fresh-z", "fresh-a")
        assert replay.values.shape == (2, 1)
    finally:
        result.close()


def test_installed_native_stacking_fits_the_final_ridge_like_scikit_learn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("N4M_LIB_PATH", raising=False)
    _require_installed_runtime()

    import nirs4all

    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 12)) @ rng.normal(size=(12, 12))
    y = 10 + X[:, 0] * 0.3 + rng.normal(size=60) * 0.2
    fit, new = slice(48), slice(48, None)
    oof = np.empty((48, 2))
    for train, test in KFold(4).split(X[fit]):
        for column, k in enumerate((2, 4)):
            oof[test, column] = PLSRegression(k).fit(X[train], y[train]).predict(X[test]).ravel()
    bases = np.column_stack([PLSRegression(k).fit(X[fit], y[fit]).predict(X[new]).ravel() for k in (2, 4)])
    ids = [f"s{index}" for index in range(60)]
    result = nirs4all.run(
        [
            KFold(4),
            {"branch": [[{"model": PLSRegression(2)}], [{"model": PLSRegression(4)}]]},
            {"merge": "predictions"},
            {"model": Ridge()},
        ],
        {"X": X[fit], "y": y[fit], "sample_ids": ids[fit]},
        engine="native",
        save_charts=False,
    )
    try:
        predicted = nirs4all.predict(result, {"X": X[new], "sample_ids": ids[new]}, engine="native")
        np.testing.assert_allclose(np.ravel(predicted.y_pred), Ridge().fit(oof, y[fit]).predict(bases), rtol=1e-9)
    finally:
        result.close()


def test_installed_native_stacking_refuses_pls_options_that_it_does_not_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("N4M_LIB_PATH", raising=False)
    _require_installed_runtime()

    import nirs4all

    X = np.random.default_rng(3).normal(size=(24, 4))
    data = {"X": X, "y": X[:, 0], "sample_ids": [f"s{index}" for index in range(24)]}
    branches = [[{"model": PLSRegression(2, scale=False)}], [{"model": PLSRegression(1)}]]
    with pytest.raises(ValueError, match="reads only n_components of PLSRegression"):
        nirs4all.run([KFold(3), {"branch": branches}, {"merge": "predictions"}, {"model": Ridge()}], data, engine="native", save_charts=False)


def test_installed_native_stacking_keeps_normal_oof_cache_payloads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The terminal discard exception must not replace normal retained OOF caches."""

    monkeypatch.delenv("N4M_LIB_PATH", raising=False)
    _require_installed_runtime()

    import nirs4all

    result = nirs4all.run(
        [
            KFold(n_splits=2, shuffle=False),
            {"branch": [[{"model": PLSRegression(n_components=1)}], [{"model": PLSRegression(n_components=1)}]]},
            {"merge": "predictions"},
            {"model": Ridge(alpha=0.25)},
        ],
        {
            "X": np.asarray(
                [[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0], [5.0, 0.0], [6.0, 1.0], [7.0, 0.0]],
                dtype=float,
            ),
            "y": np.arange(8.0, dtype=float),
            "sample_ids": [f"fit-{index}" for index in range(8)],
        },
        engine="native",
        save_charts=False,
    )
    try:
        outcome = result.native_estimator.training_outcome_.to_dict()
        retained_caches = outcome["portable_prediction_caches"]
        assert isinstance(retained_caches, dict)
        assert retained_caches["schema_version"] == 2
        assert len(retained_caches["caches"]) == 2
        assert all(cache["format"] == "dag-ml-json-prediction-blocks-v2" for cache in retained_caches["caches"])
        assert all(cache["block_count"] == 2 for cache in retained_caches["caches"])

        archive_path = result.export(tmp_path / "native-stacking-oof.n4a")
        with open_n4a_source(archive_path) as source:
            assert source.kind == "native"
            archived_caches = source.container.read_json(_facet_member(source.container, "prediction", "dagml.prediction_cache_payload_set"))
        assert archived_caches == retained_caches
    finally:
        result.close()
