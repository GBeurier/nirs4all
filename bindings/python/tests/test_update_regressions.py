"""Regression checks for installed native transport and failed exports."""
from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nirs4all_core import generate


@unittest.skipUnless(importlib.util.find_spec('nirs4all_core._native'), 'installed native extension required')
class InstalledNativeTest(unittest.TestCase):
    def test_generate_uses_shipped_extension_without_cli(self):
        with patch.dict(os.environ, {'PATH': ''}):
            os.environ.pop('NIRS4ALL_CORE_CLI', None)
            variants = generate({'components': [1, 2]})
        self.assertEqual(len(variants), 2)

    @unittest.skipUnless(os.environ.get('N4M_LIBRARY_PATH'), 'Methods runtime required')
    def test_tuned_winner_calibrates_and_replays_frozen_uncertainty(self):
        import nirs4all_core as core
        from test_native_pipeline import fixture

        recipe = {"schema": "dag-ml.pipeline-dsl.v1",
                  "dsl": [{"model": {"class": "n4m:models.pls.pls_regression"}}],
                  "tuning": {"n_trials": 2, "sampler": "random", "seed": 91,
                             "space": {"model.n_components": [1, 2]}}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = core.run_pipeline(fixture(), recipe).export(root / "model.n4a")
            calibrated = root / "calibrated.n4a"
            core.calibrate_pipeline(archive, fixture("cal."), coverages=[0.8], archive=calibrated)
            query = fixture("fresh.")
            prediction = core.predict_intervals(calibrated, query)
            report = core.pipeline_robustness(calibrated, query, [{"kind": "spectral_noise", "severity": 0.01, "random_state": 1}])
            self.assertEqual(report["reference"]["sample_ids"], prediction["sample_ids"])
            self.assertEqual(report["reference"]["point_predictions"], prediction["predictions"])
            self.assertEqual(report["reference"]["intervals"][0]["cells"], prediction["results"][0]["cells"])
