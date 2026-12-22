"""AutoGluon report-only and archive adapter contracts using a protocol double."""

from __future__ import annotations

import importlib
import io
import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.model_selection import KFold, StratifiedKFold

from nirs4all.pipeline.dagml.host_container import (
    BUNDLE_CONTENT_TYPE,
    BUNDLE_MANIFEST_MEMBER,
    JOBLIB_CONTENT_TYPE,
    HostMember,
    open_n4a_source,
    write_host_container,
)
from tests.unit.pipeline.dagml.host_container_helpers import reseal_host_member

pytest.importorskip("dag_ml")


@pytest.fixture
def regression_double(tmp_path, monkeypatch):
    package = tmp_path / "autogluon"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "tabular.py").write_text(
        """from pathlib import Path
import pickle
import numpy as np

class TabularPredictor:
    fit_calls = []

    def __init__(self, label, path, problem_type=None, verbosity=0, eval_metric=None):
        self.label = label
        self.path = path
        self.problem_type = problem_type
        self.verbosity = verbosity
        self.eval_metric = eval_metric

    def fit(self, train_data, **kwargs):
        type(self).fit_calls.append((len(train_data), len(kwargs['tuning_data']) if 'tuning_data' in kwargs else None))
        self.fit_options = kwargs
        x = train_data.drop(columns=[self.label]).to_numpy(dtype=float)
        y = train_data[self.label].to_numpy(dtype=float)
        self.weights = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
        self.save()
        return self

    def predict(self, data):
        x = data.to_numpy(dtype=float)
        return np.column_stack([np.ones(len(x)), x]) @ self.weights

    def save(self, path=None):
        if path is not None:
            self.path = path
        directory = Path(self.path)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'predictor.pkl').open('wb') as handle:
            pickle.dump({k: v for k, v in self.__dict__.items() if k != 'path'}, handle)
        (directory / 'large_model.bin').write_bytes(b'x' * 65536)

    @classmethod
    def load(cls, path):
        with (Path(path) / 'predictor.pkl').open('rb') as handle:
            state = pickle.load(handle)
        predictor = cls.__new__(cls)
        predictor.__dict__.update(state)
        predictor.path = path
        return predictor
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    sys.modules.pop("autogluon.tabular", None)
    sys.modules.pop("autogluon", None)
    importlib.invalidate_caches()

    from nirs4all.controllers.models import autogluon_model
    from nirs4all.utils.backend import clear_availability_cache

    clear_availability_cache()
    autogluon_model._ag_modules.clear()  # noqa: SLF001 - isolate optional fake package between mechanisms
    monkeypatch.setattr(autogluon_model, "AUTOGLUON_AVAILABLE", True)
    from autogluon.tabular import TabularPredictor

    yield TabularPredictor
    autogluon_model._ag_modules.clear()
    sys.modules.pop("autogluon.tabular", None)
    sys.modules.pop("autogluon", None)
    clear_availability_cache()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("syntax", ["model", "framework"])
@pytest.mark.parity
def test_autogluon_config_trains_refits_and_replays_archive(tmp_path, monkeypatch, mechanism: str, syntax: str, regression_double) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    import nirs4all

    rng = np.random.default_rng(13)
    x = rng.normal(size=(12, 4)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 1] + 0.5).astype(np.float32)
    model_step: dict[str, Any] = {"params": {"random_state": 9},
                                  "train_params": {"time_limit": 3, "presets": "medium_quality"}}
    if syntax == "model":
        model_step["model"] = {"framework": "autogluon"}
    else:
        model_step["framework"] = "autogluon"
    pipeline = [KFold(n_splits=2, shuffle=True, random_state=4), model_step]
    result = nirs4all.run(
        pipeline, (x, y), engine="dag-ml", workspace_path=tmp_path / "report-only",
        save_artifacts=False, save_charts=False,
    )
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score)
    if mechanism == "in_process":
        # Two folds, then the final fit. The held-out rows of a fold never reach the predictor.
        assert regression_double.fit_calls == [(6, None), (6, None), (12, None)]
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - verify native refit identity
    assert fitted.predictor_.fit_options["time_limit"] == 3
    assert fitted.predictor_.fit_options["ag_args_fit"]["random_seed"] == 9
    expected = np.asarray(fitted.predict(x[:3])).reshape(-1)
    # Keep a small joblib reference while the larger predictor files stay independent.
    archive = result.export(tmp_path / "autogluon.n4a")
    from nirs4all.pipeline.dagml.general_archive import load_general_archive

    with open_n4a_source(archive) as source_archive:
        bundle = source_archive.require_host()
        manifest = bundle.bundle_manifest
        sidecar = manifest["host_artifacts"][0]["files"]
        assert {entry["uri"].split("/")[-1] for entry in sidecar} == {"predictor.pkl", "large_model.bin"}
        model_member = next(name for name in bundle.namelist() if name.endswith(".joblib"))
        assert bundle.size(model_member) < 8192
        assert bundle.size(next(entry["uri"] for entry in sidecar if entry["uri"].endswith("large_model.bin"))) == 65536

    if mechanism == "in_process":
        # Replay the inlined predictor-directory payload in a current host envelope.
        import joblib

        payload = io.BytesIO()
        joblib.dump(fitted, payload)
        inline_member = "artifacts/step_1_foldfinal_old.joblib"
        inline_archive = tmp_path / "old_inline.n4a"
        write_host_container(inline_archive, [
            HostMember(BUNDLE_MANIFEST_MEMBER, json.dumps({
                "source_type": "dagml_native",
                "artifact_integrity": {inline_member: "sha256:" + sha256(payload.getvalue()).hexdigest()},
            }).encode(), "provenance", BUNDLE_CONTENT_TYPE),
            HostMember(inline_member, payload.getvalue(), "model", JOBLIB_CONTENT_TYPE),
        ])
    source = Path(fitted.predictor_.path)
    shutil.rmtree(source)
    assert not source.exists()
    monkeypatch.setattr(regression_double, "fit", lambda *args, **kwargs: pytest.fail("cold replay refitted the provider"))
    restored = load_general_archive(archive)["artifact"]["estimator"]
    np.testing.assert_allclose(np.asarray(restored.predict(x[:3])).reshape(-1), expected, rtol=1e-6, atol=1e-6)
    from nirs4all.pipeline.bundle import BundleLoader

    np.testing.assert_allclose(np.asarray(BundleLoader(archive).predict(x[:3])).reshape(-1), expected, rtol=1e-6, atol=1e-6)
    import dag_ml._dag_ml as dag_ml_ext

    if callable(getattr(dag_ml_ext, "execute_phase_in_process", None)):
        actual = np.asarray(nirs4all.predict(archive, x[:3]).y_pred).reshape(-1)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    if mechanism == "in_process":
        inline_model = load_general_archive(inline_archive)["artifact"]["estimator"]
        np.testing.assert_allclose(np.asarray(inline_model.predict(x[:3])).reshape(-1), expected)

        # Tampering a sidecar is detected before pickle opcodes execute.
        corrupt = tmp_path / "corrupt.n4a"
        sidecar_member = next(entry["uri"] for entry in sidecar if entry["uri"].endswith("large_model.bin"))
        reseal_host_member(archive, corrupt, sidecar_member, b"changed")
        monkeypatch.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("unverified model deserialized"))
        with pytest.raises(ValueError, match="sidecar integrity mismatch"):
            load_general_archive(corrupt)
        from nirs4all.pipeline.dagml.native_results import read_native_results

        run_dir = result._dagml_results_dir  # noqa: SLF001 - inspect the actual native persistence contract
        assert run_dir is not None
        native_ref = json.loads((run_dir / "manifest.json").read_text())["artifacts"][0]
        native_uri = next(file_ref["uri"] for item in native_ref["host_artifacts"]
                          for file_ref in item["files"] if file_ref["uri"].endswith("large_model.bin"))
        (run_dir / native_uri).write_bytes(b"changed")
        with pytest.raises(ValueError, match="sidecar integrity mismatch"):
            read_native_results(run_dir)
    result.close()
    data_path = tmp_path / "request.npy"
    np.save(data_path, x[:3])
    program = """import json, sys
import numpy as np
from autogluon.tabular import TabularPredictor
import nirs4all

def forbid_fit(*args, **kwargs):
    raise AssertionError("cold replay called fit")

TabularPredictor.fit = forbid_fit
prediction = nirs4all.predict(sys.argv[1], np.load(sys.argv[2]))
print(json.dumps(np.asarray(prediction.y_pred).ravel().tolist()))
"""
    replay = subprocess.run(
        [sys.executable, "-P", "-c", program, str(archive), str(data_path)],
        capture_output=True, text=True, check=False,
    )
    assert replay.returncode == 0, replay.stdout + replay.stderr
    np.testing.assert_allclose(json.loads(replay.stdout.splitlines()[-1]), expected, rtol=1e-6, atol=1e-6)



@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parity
def test_autogluon_classifier_exposes_classes_and_replays_archive(tmp_path, monkeypatch, mechanism: str) -> None:
    """The DAG host adapter preserves AutoGluon's class labels for CV and replay."""
    package = tmp_path / "autogluon"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "tabular.py").write_text(
        """from pathlib import Path
import pickle
import numpy as np
import pandas as pd

class TabularPredictor:
    can_predict_proba = True

    def __init__(self, label, path, problem_type=None, verbosity=0, eval_metric=None):
        self.label = label
        self.path = path
        self.problem_type = problem_type

    def fit(self, train_data, **kwargs):
        x = train_data.drop(columns=[self.label]).to_numpy(dtype=float)
        y = train_data[self.label].to_numpy()
        self.class_labels = np.unique(y)
        self.centers = np.stack([x[y == label].mean(axis=0) for label in self.class_labels])
        self.save()
        return self

    def predict_proba(self, data):
        x = data.to_numpy(dtype=float)
        scores = -np.square(x[:, None, :] - self.centers[None, :, :]).sum(axis=2)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        return pd.DataFrame(weights / weights.sum(axis=1, keepdims=True), columns=self.class_labels)

    def predict(self, data):
        probabilities = self.predict_proba(data).to_numpy()
        return self.class_labels[probabilities.argmax(axis=1)]

    def save(self, path=None):
        if path is not None:
            self.path = path
        directory = Path(self.path)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'predictor.pkl').open('wb') as handle:
            pickle.dump({key: value for key, value in self.__dict__.items() if key != 'path'}, handle)

    @classmethod
    def load(cls, path):
        with (Path(path) / 'predictor.pkl').open('rb') as handle:
            state = pickle.load(handle)
        predictor = cls.__new__(cls)
        predictor.__dict__.update(state)
        predictor.path = path
        return predictor
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    sys.modules.pop("autogluon.tabular", None)
    sys.modules.pop("autogluon", None)
    importlib.invalidate_caches()
    from nirs4all.controllers.models import autogluon_model
    from nirs4all.utils.backend import clear_availability_cache

    clear_availability_cache()
    autogluon_model._ag_modules.clear()  # noqa: SLF001 - isolate fake optional package
    monkeypatch.setattr(autogluon_model, "AUTOGLUON_AVAILABLE", True)
    import nirs4all

    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 4)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    pipeline = [
        StratifiedKFold(n_splits=2, shuffle=True, random_state=4),
        {"model": {"framework": "autogluon"}},
    ]
    native = nirs4all.run(
        pipeline, (x, y), engine="dag-ml", allow_fallback=False,
        workspace_path=tmp_path / mechanism, save_charts=False, save_artifacts=False, verbose=0,
    )
    try:
        assert native.execution_engine == "dag-ml"
        assert np.isfinite(native.cv_best_score)
        fitted = native._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - check native artifact
        np.testing.assert_array_equal(fitted.classes_, [0, 1])
        probabilities = fitted.predict_proba(x[:5])
        assert probabilities.shape == (5, 2)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)
        archive = native.export(tmp_path / f"classifier_{mechanism}.n4a")
        replay = np.asarray(nirs4all.predict(archive, x[:5]).y_pred).ravel()
        np.testing.assert_array_equal(replay, np.asarray(fitted.predict(x[:5])).ravel())
    finally:
        native.close()



def test_autogluon_controller_supplies_exact_holdout_to_tuning_data(tmp_path, regression_double):
    """Observe the callback separately from the retired Runner and current DAG."""
    from nirs4all.controllers.models.autogluon_model import AutoGluonModelController

    rng = np.random.default_rng(13)
    x = rng.normal(size=(12, 4)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 1] + 0.5).astype(np.float32)
    controller = AutoGluonModelController()
    splits = list(KFold(2, shuffle=True, random_state=4).split(x))
    for fold, (train, val) in enumerate([*splits, (np.arange(len(x)), None)]):
        options = {
            "predictor_params": {"path": str(tmp_path / f"fold-{fold}"), "problem_type": "regression"},
            "fit_params": {"time_limit": 3, "presets": "medium_quality"},
            "random_state": 9,
        }
        holdout = (None, None) if val is None else (x[val], y[val])
        fitted = controller._train_model(options, x[train], y[train], *holdout)
        if val is None:
            assert "tuning_data" not in fitted.fit_options
        else:
            held_out = fitted.fit_options["tuning_data"]
            np.testing.assert_array_equal(held_out.drop(columns=["__target__"]).to_numpy(), x[val])
            np.testing.assert_array_equal(held_out["__target__"].to_numpy(), y[val])
        assert fitted.fit_options["time_limit"] == 3
        assert fitted.fit_options["ag_args_fit"]["random_seed"] == 9
    assert regression_double.fit_calls == [(6, 6), (6, 6), (12, None)]


def test_unknown_autogluon_build_trains_and_is_recorded(tmp_path, regression_double):
    """An AutoGluon package outside the supported build still trains; the workspace names its module."""
    from nirs4all_core import native_workspace

    import nirs4all

    rng = np.random.default_rng(12)
    x = rng.normal(size=(12, 4)).astype(np.float32)
    y = x @ np.array([0.5, -1.5, 2.0, 0.25]) + 0.3  # the fake predictor is ordinary least squares
    pipeline = [KFold(2), {"framework": "autogluon", "train_params": {
        "hyperparameters": {"GBM": {"num_boost_round": 3}},
        "presets": "medium_quality", "num_cpus": 1, "num_gpus": 0, "time_limit": 30,
    }}]
    with nirs4all.run(pipeline, (x, y), engine="dag-ml", workspace_path=tmp_path / "unknown", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(0.0, abs=1e-5)
        metadata, = result.per_dataset.values()
    assert [rows for rows, _ in regression_double.fit_calls] == [6, 6, 12]
    record = native_workspace(tmp_path / "unknown", "read_record", read_only=True, profile="nirs4all.python.run.v1", record_id=metadata["run_id"])
    provenance = json.loads(record["result"]["payload_json"])["provenance"]
    assert provenance["python_providers"] == ["python-module:autogluon.tabular"]
