"""One installed Python closure per task, including cold REFIT replay."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any
from venv import EnvBuilder

import dag_ml
import numpy as np
import pytest
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.pipeline.dagml.cli_runner import assemble_cv_refit_dsl, run_cv_refit_bundle, run_refit_phase_cli
from nirs4all.pipeline.dagml.in_process_runner import _refit_artifact_path
from nirs4all.pipeline.dagml.worker_environment import controlled_environment, controlled_python
from nirs4all.pipeline.dagml_bridge import controller_manifests

from ._dagml_cli import dagml_cli_path
from ._datasets import dataset_path
from .test_dagml_cli_runner import _setup

_DAGML_CLI = dagml_cli_path()
pytestmark = [pytest.mark.parity, pytest.mark.skipif(os.name != "posix", reason="POSIX adapter launcher")]

_OPERATOR = """
import json
import os
from pathlib import Path
import sys

import nirs4all
import sklearn
from sklearn.linear_model import Ridge


class AuditedRidge(Ridge):
    def fit(self, X, y, **kwargs):
        assert sys.flags.isolated and sys.flags.no_site
        assert 'PYTHONPATH' not in os.environ and 'N4A_PARENT_ONLY' not in os.environ
        assert Path.cwd() == Path.home() == Path(os.environ["TMPDIR"])
        record = [os.getpid(), len(X), nirs4all.__file__, sklearn.__file__]
        with Path(__file__).with_name("fits.jsonl").open("a") as out:
            print(json.dumps(record), file=out)
        return super().fit(X, y, **kwargs)
"""


_REPLAY = """
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.linear_model import Ridge

from n4a_test_operator import AuditedRidge
from nirs4all.pipeline.dagml.dataset import _materialize_dataset
from nirs4all.pipeline.dagml.general_replay import predict_captured_artifact
from nirs4all.pipeline.dagml.in_process_runner import _load_subprocess_refit_artifacts, _refit_artifact_path

artifact_id, digest = sys.argv[1:]
frames = [{"artifacts": [{"id": artifact_id}]}]
state = _refit_artifact_path(Path.cwd(), artifact_id)
with patch.object(Ridge, "fit", side_effect=AssertionError("fit on replay")) as fit:
    artifact, = _load_subprocess_refit_artifacts(frames, Path.cwd(), trusted_sha256={artifact_id: digest})
    cohort = _materialize_dataset(np.load("new.npy"))
    values, evidence = predict_captured_artifact(artifact, cohort, pipeline=[{"model": AuditedRidge(alpha=2.0)}])
    assert evidence["phase"] == "PREDICT" and evidence["training_performed"] is False
    assert evidence["source_artifact_id"] == artifact_id
    fit.assert_not_called()
    np.save("values.npy", values)
state.write_bytes(state.read_bytes() + b"changed")
with patch.object(joblib, "load", side_effect=AssertionError("decoded a changed artifact")) as load:
    try:
        _load_subprocess_refit_artifacts(frames, Path.cwd(), trusted_sha256={artifact_id: digest})
    except ValueError as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("accepted changed REFIT bytes")
    load.assert_not_called()
"""


@pytest.mark.skipif(not _DAGML_CLI.exists(), reason=f"dag-ml-cli binary not built at {_DAGML_CLI}")
def test_controlled_cv_and_cold_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A competing parent package and startup files cannot influence the worker."""
    root = tmp_path / "approved environment"
    EnvBuilder(symlinks=True).create(root)
    python = root / "bin/python"
    site = next(root.glob("lib/python*/site-packages"))
    for package in Path(sysconfig.get_path("purelib")).iterdir():
        if package.name not in {"nirs4all", "sitecustomize.py", "__pycache__"} and not package.name.endswith(".pth"):
            (site / package.name).symlink_to(package)
    (site / "nirs4all").symlink_to(Path(nirs4all.__file__).parent)
    (site / "n4a_test_operator.py").write_text(_OPERATOR)
    (site / "cold_replay.py").write_text(_REPLAY)
    # Load just the training declaration into the host, then restore its paths.
    with monkeypatch.context() as local:
        local.syspath_prepend(str(site))
        operator = importlib.import_module("n4a_test_operator")
        pipeline = [{"model": operator.AuditedRidge(alpha=2.0)}]
        dataset, identity, train, folds, envelope, _ = _setup(pipeline)
        dsl = assemble_cv_refit_dsl(pipeline, identity, envelope, folds, n_splits=len(folds))
        graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests()).graph.to_dict()
    sys.modules.pop("n4a_test_operator")

    marker = tmp_path / "unexpected_startup"
    sentinel = f"import pathlib; pathlib.Path({str(marker)!r}).touch()\n"
    (site / "startup.pth").write_text(sentinel)
    (site / "sitecustomize.py").write_text(sentinel)
    shadow = tmp_path / "ambient"
    shadow.mkdir()
    (shadow / "n4a_test_operator.py").write_text(sentinel + 'raise ImportError("wrong operator")\n')
    monkeypatch.setenv("PYTHONPATH", str(shadow))
    monkeypatch.setenv("N4A_PARENT_ONLY", "parent")
    monkeypatch.chdir(shadow)
    workdir = tmp_path / "run"
    monkeypatch.setenv("DAGML_ADAPTER_ALLOWLIST", os.pathsep.join(str(tmp_path / name / "n4a_adapter") for name in ("run", "standalone")))
    outcome = run_cv_refit_bundle(
        dsl=dsl, envelope=envelope, graph=graph, dataset_path=dataset_path("regression"),
        workdir=workdir, dagml_cli=str(dagml_cli_path()), venv_python=str(python), worker_site=site,
    )
    assert outcome["returncode"] == 0, outcome["stdout"][-2000:]
    assert not marker.exists()
    assert os.environ["PYTHONPATH"] == str(shadow)
    fits = [json.loads(line) for line in (site / "fits.jsonl").read_text().splitlines()]
    assert len({pid for pid, *_ in fits}) == len(fits) == len(folds) + 1
    assert sorted(row[1] for row in fits) == sorted([len(t) for t, _ in folds] + [len(train)])
    assert all(Path(path).is_relative_to(site) for row in fits for path in row[2:])

    expected: dict[int, float] = {}
    for training, validation in folds:
        model = Ridge(alpha=2.0).fit(dataset.x({"sample": training}, layout="2d"), dataset.y({"sample": training}))
        expected.update(zip(validation, model.predict(dataset.x({"sample": validation}, layout="2d")).ravel(), strict=True))
    observed = {}
    for result in outcome["results"]:
        for block in result.get("predictions", []):
            if block["partition"] == "validation":
                for sid, value in zip(block["sample_ids"], block["values"], strict=True):
                    sample = identity.to_int(sid)
                    assert sample not in observed
                    observed[sample] = value[0]
    assert observed.keys() == expected.keys() == set(train)
    np.testing.assert_allclose([observed[i] for i in train], [expected[i] for i in train], rtol=2e-5, atol=2e-5)

    # Only the trusted REFIT state and a target-free new cohort enter the cold worker.
    cold = tmp_path / "cold"
    cold.mkdir()
    artifact_id, = [item["id"] for result in outcome["results"] for item in result.get("artifacts", [])]
    state = _refit_artifact_path(workdir / "refit_artifacts", artifact_id).read_bytes()
    _refit_artifact_path(cold, artifact_id).write_bytes(state)
    features = dataset.x({"sample": train}, layout="2d")
    new = np.random.default_rng(42).normal(size=(7, features.shape[1]))
    np.save(cold / "new.npy", new)
    replay = subprocess.run(
        [*controlled_python(str(python), site), "cold_replay", artifact_id, hashlib.sha256(state).hexdigest()],
        cwd=cold, env=controlled_environment(cold, 1), capture_output=True, text=True, timeout=90,
    )
    assert replay.returncode == 0, replay.stderr
    # SpectroDataset materializes this cohort at the source's float32 precision.
    oracle = Ridge(alpha=2.0).fit(features, dataset.y({"sample": train})).predict(new.astype(features.dtype))
    np.testing.assert_allclose(np.load(cold / "values.npy"), oracle.ravel(), rtol=1e-6, atol=1e-6)
    assert len((site / "fits.jsonl").read_text().splitlines()) == len(fits)

    full = run_refit_phase_cli(
        dsl={k: v for k, v in dsl.items() if k != "split_invocation"}, envelope=envelope, graph=graph,
        training_sample_ids=[identity.to_wire(i) for i in train], dataset_path=dataset_path("regression"),
        workdir=tmp_path / "standalone", dagml_cli=str(dagml_cli_path()), venv_python=str(python), worker_site=site,
    )
    assert full["returncode"] == 0, full["stdout"][-2000:]
    assert json.loads(full["phase_output"].read_text())["phase"] == "REFIT"
    assert len((site / "fits.jsonl").read_text().splitlines()) == len(fits) + 1
    assert not marker.exists()


def test_controlled_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse an unapproved launch before opening the run directory."""
    workdir = tmp_path / "run"
    request: dict[str, Any] = {
        "dsl": {}, "envelope": {}, "graph": {"nodes": [{"kind": "model"}]}, "dataset_path": dataset_path("regression"),
        "dagml_cli": str(tmp_path / "unused"), "venv_python": sys.executable, "worker_site": Path(nirs4all.__file__).parent.parent, "workdir": workdir,
    }
    monkeypatch.setenv("DAGML_ADAPTER_ALLOWLIST", "")
    with pytest.raises(PermissionError, match="ALLOWLIST"):
        run_cv_refit_bundle(**request)
    with pytest.raises(NotImplementedError, match="path-based"):
        run_cv_refit_bundle(**request, dataset_pickle="unused")
    with pytest.raises(ValueError, match="absolute"):
        run_cv_refit_bundle(**{**request, "venv_python": "python"})
    with pytest.raises(ValueError, match="installed"):
        run_cv_refit_bundle(**{**request, "worker_site": tmp_path})
    assert not workdir.exists()
