"""Native result persistence and cold query across the Core facade."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nirs4all_core._results import open_experiment, save_experiment
from test_native_pipeline import saved_run


@unittest.skipUnless(importlib.util.find_spec("dag_ml") and importlib.util.find_spec("nirs4all_core._native"),
                     "optional DAG-ML binding and installed Core native extension required")
class ExperimentTest(unittest.TestCase):
    def setUp(self) -> None:
        import dag_ml

        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.root = Path(self._temporary.name)
        self.native = self.root / "native"
        self.native.mkdir()
        scores = {
            "schema_version": 2,
            "plan_id": "plan:experiment",
            "selection_metric": "rmse",
            "reports": [
                {"variant_id": "variant:one", "partition": "validation", "fold_id": "fold:1", "level": "sample", "metrics": {"rmse": 0.4, "mae": 1.0, "bias": -0.0}, "row_count": 2},
                {"variant_id": "variant:two", "partition": "validation", "fold_id": "fold:1", "level": "sample", "metrics": {"rmse": 0.2}, "row_count": 2},
            ],
        }
        canonical = json.dumps(scores, sort_keys=True, separators=(",", ":"))
        manifest = {
            "schema_version": 2,
            "engine": "dag-ml",
            "run_id": "run:experiment",
            "selected_variant_id": "variant:two",
            "score_set_hash": hashlib.sha256(canonical.encode()).hexdigest(),
            "files": {"score_set": "score_set.json", "predictions": "predictions.parquet"},
        }
        rows = [self._row("variant:one", [1.4, 2.4]), self._row("variant:two", [1.2, 2.2])]
        dag_ml.write_native_results_v2(self.native, manifest, scores, rows)

    @staticmethod
    def _row(variant: str, predictions: list[float]) -> dict:
        return {
            "dataset": "fixture", "config_name": variant, "variant_id": variant,
            "model_name": "MethodsN4MM", "partition": "validation", "fold_id": "fold:1",
            "refit_context": "", "sample_indices": [3, 8], "sample_ids": ["s:3", "s:8"],
            "y_true": [1.0, 2.0], "y_pred": predictions, "y_proba": [],
            "y_true_shape": [2], "y_pred_shape": [2], "y_proba_shape": [],
            "weights": [], "arrays_present": True, "val_score": None,
            "test_score": None, "train_score": None, "scores": {}, "metric": "rmse",
            "task_type": "regression", "target_width": 1, "target_names": ["y"],
        }

    def _trained(self) -> tuple[Path, Path]:
        """The result files and the model of one run."""
        return saved_run(self.root / "trained", "run:trained")

    def test_reopen_preserves_native_scores_and_sample_identities(self) -> None:
        with patch.dict(sys.modules, {"dag_ml": None}):
            experiment = save_experiment(
                self.native, self.root / "saved", run_id="run:experiment", winner_variant_id="variant:two",
            )
            reopened = open_experiment(experiment.path)
        self.assertEqual(reopened.summary()["variant_ids"], ["variant:one", "variant:two"])
        self.assertEqual(reopened.winner_variant_id, "variant:two")
        self.assertEqual([report["metrics"]["rmse"] for report in reopened.compare()], [0.4, 0.2])
        self.assertEqual(reopened.predictions(variant_id="variant:two")[0]["sample_ids"], ["s:3", "s:8"])
        self.assertEqual(reopened.predictions(variant_id="variant:two")[0]["y_pred"], [1.2, 2.2])
        self.assertEqual(reopened.compare(partition="test"), [])

    def test_queries_are_independent_and_export_keeps_native_scopes(self) -> None:
        saved = save_experiment(self.native, self.root / "saved", run_id="run:experiment", winner_variant_id="variant:two")
        scores = saved.compare()
        scores[0]["metrics"]["rmse"] = 999.0
        rows = saved.predictions()
        rows[0]["sample_ids"][0] = "changed"
        rows[0]["y_pred"][0] = 999.0
        self.assertEqual(saved.compare()[0]["metrics"]["rmse"], 0.4)
        self.assertEqual(saved.predictions()[0]["sample_ids"], ["s:3", "s:8"])
        target = saved.export(self.root / "scores.json", kind="scores", variant_id="variant:two")
        exported = json.loads(target.read_text())
        self.assertEqual(exported[0]["fold_id"], "fold:1")
        self.assertEqual(exported[0]["metrics"], {"rmse": 0.2})
        with self.assertRaisesRegex(ValueError, "score export filters"):
            saved.export(target, kind="scores", fold_id="fold:1")
        with self.assertRaisesRegex(ValueError, "kind"):
            saved.export(target, kind="folds")
        with self.assertRaises(FileExistsError):
            saved.export(target, kind="scores")
        with self.assertRaises(KeyError):
            saved.predictions(variant_id="variant:missing")

    @unittest.skipUnless(os.environ.get("N4M_LIBRARY_PATH"), "requires the Methods runtime")
    def test_model_archive_path(self) -> None:
        native, archive = self._trained()
        manifest = json.loads((native / "manifest.json").read_text())
        saved = save_experiment(native, self.root / "model", run_id=manifest["run_id"],
                                winner_variant_id=manifest["selected_variant_id"], model_archive=archive)
        self.assertEqual(open_experiment(saved.path).model_archive, saved.path / "model.n4a")
