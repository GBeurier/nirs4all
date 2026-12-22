"""Python model replay works on both DAG mechanisms without claiming portable Raw."""

from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.api.portable_archive import read_portable_predictor_archive_v2
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.bundle.generator import write_single_model_bundle
from nirs4all.pipeline.bundle.loader import BundleLoader
from nirs4all.pipeline.dagml.host_container import open_n4a_source
from nirs4all.pipeline.dagml.rt import RtError

from ._dagml_cli import dagml_cli_path


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_sklearn_host_archive_replays_on_python_but_does_not_claim_raw_portability(tmp_path, monkeypatch, mechanism: str) -> None:
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")

    rng = np.random.default_rng(21)
    features = rng.normal(size=(20, 5))
    targets = 2 * features[:, 0] - features[:, 1] + 0.1 * rng.normal(size=20)

    def dataset() -> SpectroDataset:
        result = SpectroDataset("python_host_archive")
        result.add_samples(features[:16], {"partition": "train"}, headers=[str(index) for index in range(5)])
        result.add_samples(features[16:], {"partition": "test"})
        result.add_targets(targets.reshape(-1, 1))
        return result

    trained = Ridge(alpha=1).fit(features[:16], targets[:16])
    expected = trained.predict(features[16:])
    # The supported single-model writer produces a Python-only archive
    # without recreating a retired workspace or changing an archive receipt.
    python_archive = write_single_model_bundle(trained, tmp_path / "python_only.n4a")
    with BundleLoader(python_archive) as bundle:
        np.testing.assert_allclose(np.asarray(bundle.predict(features[16:])).ravel(), expected, atol=1e-7)
    with (
        patch("joblib.load", side_effect=AssertionError("unsupported public replay loaded Python state")),
        pytest.raises(RtError, match="legacy .n4a model requires conversion") as refused,
    ):
        nirs4all.predict(python_archive, features[16:])
    assert refused.value.verb == "predict"
    assert refused.value.cause == "unsupported_capability"
    assert refused.value.unsupported_capability == "legacy_archive_conversion_required"

    native = nirs4all.run([Ridge(alpha=1)], dataset(), engine="dag-ml", allow_fallback=False,
                          workspace_path=tmp_path / "native", save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        archive = native.export(tmp_path / "native.n4a")
        with patch.object(Ridge, "fit", side_effect=AssertionError("archive replay retrained Ridge")):
            prediction = nirs4all.predict(archive, features[16:])
        np.testing.assert_allclose(np.asarray(prediction.y_pred).ravel(), expected, atol=1e-6)
        with (
            patch("joblib.load", side_effect=AssertionError("portable inspection loaded Python state")),
            pytest.raises(ValueError, match="native entrypoint is unavailable"),
        ):
            read_portable_predictor_archive_v2(archive)
        with open_n4a_source(archive) as source:
            bundle = source.require_host()
            manifest = bundle.bundle_manifest
            assert manifest["source_type"] == "dagml_native"
            assert "dagml_initial_full_refit_package_ref" not in manifest
            assert len([name for name in bundle.namelist() if name.startswith("artifacts/") and name.endswith(".joblib")]) == 1
    finally:
        native.close()
