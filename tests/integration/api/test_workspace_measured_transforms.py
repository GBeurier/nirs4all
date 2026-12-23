"""A reloaded SDK transform must still belong to the measured installation."""

import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.transforms import StandardNormalVariate
from nirs4all.pipeline.dagml import host_dependencies


def test_native_replay_measures_the_transform_adapters_used_in_concat(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    x = np.random.default_rng(431).normal(size=(30, 7)).astype(np.float32)
    y = (2 * x[:, 1] + x[:, 2]).astype(np.float32)
    project = tmp_path / "source"
    transforms = {"concat_transform": [StandardNormalVariate(), StandardScaler()]}
    with nirs4all.run(
        [KFold(3), transforms, Ridge()], (x, y, {"train": 24}), engine="dag-ml",
        workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        selected = result.best
        expected = np.asarray(selected["y_pred"]).ravel()
    restored = nirs4all.predict(selected, x[24:], trust_host_state=True)
    np.testing.assert_allclose(restored.y_pred.ravel(), expected, rtol=2e-6, atol=2e-6)

    original = host_dependencies.provider_files
    changed = tmp_path / "scalers.py"

    def replace_adapter(names):
        files = original(names)
        assert set(files) == {"nirs4all.operators.transforms.concat", StandardNormalVariate.__module__}
        changed.write_bytes(Path(files[StandardNormalVariate.__module__]).read_bytes() + b"\n# altered controller\n")
        files[StandardNormalVariate.__module__] = str(changed)
        return files

    # Another build of the SDK opens the model and says so. Without the measured adapter there would be no warning.
    with patch.object(host_dependencies, "provider_files", replace_adapter):
        with pytest.warns(UserWarning, match=rf"other package versions: nirs4all {re.escape(nirs4all.__version__)} \(other files\)"):
            changed_build = nirs4all.predict(selected, x[24:], trust_host_state=True)
    np.testing.assert_array_equal(changed_build.y_pred, restored.y_pred)


def test_transform_inventory_never_imports_a_module_requested_by_a_project():
    with pytest.raises(ValueError, match="Invalid SDK transform"):
        host_dependencies.provider_files(["nirs4all.operators.transforms...not_a_module"])
    with pytest.raises(ValueError, match="Unmeasured installed file"):
        host_dependencies.provider_files(["nirs4all.operators.transforms.not_a_module"])
