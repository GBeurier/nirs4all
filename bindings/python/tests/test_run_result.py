"""The names of `RunResult`, with numbers computed again from its rows."""

import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from nirs4all_core import Predictions, RunResult, chart, dataset, native_workspace, open_experiment, run_pipeline, run_pipelines

RIDGE = "n4m:models.regularized.ridge"


def data():
    x = np.random.default_rng(4).normal(size=(24, 5))
    y = x[:, 0] - 0.5 * x[:, 2] + 3.0
    partition = ["test" if row % 6 == 5 else "train" for row in range(24)]
    folds = [None if name == "test" else f"f{row % 3}" for row, name in enumerate(partition)]
    ids = [f"s{row}" for row in range(24)]
    axes = {"axes": ["sample", "feature"], "representation_id": "tabular_numeric"}
    array = {"dtype": "float64", "shape": [24, 5], "values": x.tolist()}
    source = {"name": "spectra", "sample_ids": ids, "feature_names": None, "axis_units": {}, "axis_coordinates": {}}
    return {
        "schema": "nirs4all.dataset.v1",
        "schema_version": 1,
        "origin_ids": ids,
        "fold_ids": folds,
        "dataset": {
            "schema": "nirs4all.multimodal-dataset",
            "schema_version": 1,
            "name": "wheat",
            "sample_ids": ids,
            "sources": [source | axes | {"array": array}],
            "y": {"dtype": "float64", "shape": [24], "values": y.tolist()},
            "groups": None,
            "partitions": {"dtype": "<U5", "shape": [24], "values": partition},
            "target_names": ["protein"],
            "task_type": "regression",
        },
    }


def rmse(row):
    return float(np.sqrt(np.mean((row["y_true"] - row["y_pred"]) ** 2)))


@unittest.skipUnless(os.environ.get("N4M_LIBRARY_PATH"), "real native runtime required")
class RunResultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dsl = [{"model": {"class": RIDGE, "params": {"alpha": {"_or_": [100.0, 0.1]}}}}]
        recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"root_seed": 5, "pipeline": dsl}}
        cls.result = RunResult(run_pipeline(data(), recipe, run_id="run:names"))

    def test_a_chart_of_the_result_shows_its_test_rows(self):
        """The points of each partition come from one model, that of a fold."""
        (panel,) = chart("observed_predicted", result=self.result)["panels"]
        points = {series["color"]["category"]: sorted(series["y"]) for series in panel["series"]}

        def models(partition, category):
            rows = self.result.filter(partition=partition)
            return {(row["variant_id"], row["fold_id"]) for row in rows if sorted(row["y_pred"].ravel().tolist()) == points[category]}

        self.assertEqual(len(points["test"]), 4)
        self.assertEqual(len(models("test", "test")), 1)
        self.assertEqual(models("test", "test"), models("val", "validation"))

    def test_a_recipe_with_candidates_has_no_table_of_scores(self):
        x = np.random.default_rng(4).normal(size=(12, 3))
        ids = [f"s{row}" for row in range(12)]
        folds = [{"fold_id": f"f{fold}", "train_sample_ids": [name for name in ids if name not in held], "validation_sample_ids": held} for fold, held in enumerate((ids[::2], ids[1::2]))]
        recipe = {"steps": [{"method_id": "models.regularized.ridge", "role": "regressor", "params": {}}], "candidates": [{"alpha": 1.0}]}
        run = run_pipeline(dataset({"spectra": x}, y=x[:, 0], sample_ids=ids), recipe, folds=folds)
        with self.assertRaisesRegex(ValueError, "`candidates` or `bases` has no table of scores"):
            RunResult(run)

    def test_a_dataset_of_io_runs_as_its_record(self):
        record = data()
        x = np.array(record["dataset"]["sources"][0]["array"]["values"])
        rows = dataset({"spectra": x}, y=record["dataset"]["y"]["values"], sample_ids=record["origin_ids"])
        recipe = [{"model": {"class": RIDGE}}]
        (run,) = run_pipelines([{"dataset": rows}], [recipe])
        same = run_pipeline(rows.to_dict(), recipe)
        held, again = ([row["y_pred"] for row in RunResult(one).filter(partition="val")] for one in (run, same))
        self.assertGreater(len(held), 1)
        for one, other in zip(held, again, strict=True):
            np.testing.assert_array_equal(one, other)

    def test_the_best_model_and_its_scores(self):
        result = self.result
        test = result.filter(partition="test", fold_id="final")
        self.assertEqual(len(test), 1)
        self.assertAlmostEqual(result.best_score, rmse(test[0]), places=12)
        self.assertEqual(result.best_rmse, result.best_score)
        self.assertEqual(result.final_score, result.best_score)
        self.assertTrue(math.isnan(result.best_accuracy))
        self.assertEqual(result.best["steps"], [])
        variants = {row["variant_id"]: rmse(row) for row in result.top(None)}
        self.assertEqual(len(variants), 2)
        self.assertAlmostEqual(result.cv_best_score, min(variants.values()), places=12)
        self.assertEqual(result.best["variant_id"], min(variants, key=variants.get))
        entry = result.models["ridge"]
        self.assertEqual((entry["cv_score"], entry["final_score"]), (result.cv_best_score, result.best_score))
        self.assertEqual(test[0]["y_true"].shape, (4,))
        self.assertEqual(test[0]["sample_indices"].tolist(), [5, 11, 17, 23])
        self.assertNotIn("y_pred", result.filter(partition="test", load_arrays=False)[0])
        self.assertEqual((result.predictions.get_datasets(), result.predictions.get_models()), (["wheat"], ["ridge"]))
        self.assertEqual(len(result.report()), 2)
        self.assertEqual((result.random_state["seed"], result.random_state["set_by"]), (5, "user"))
        self.assertEqual((result.warnings, result.notices), ([], []))
        self.assertEqual((result.run_id, result.execution_engine), ("run:names", "dag-ml"))
        self.assertEqual(result.validate(), {"valid": True, "issues": [], "nan_count": 0, "total_count": result.num_predictions})
        self.assertIn(f"rmse: {result.best_rmse:.4f}", result.summary())
        scores = [f"    {name}: {score:.4f}" for name, score in result.best["scores"]["test"].items()]
        self.assertEqual(str(result).split("\n"), [f"RunResult: {result.num_predictions} predictions", "  Datasets: wheat", "  Models: ridge", "  Best: ridge", *scores])
        self.assertEqual(len(result.predictions.to_dataframe()), result.num_predictions)

    def test_a_run_without_a_final_model_lists_its_models_in_validation(self):
        result = RunResult(run_pipelines([{"dataset": data()}], [{"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": {"class": RIDGE}}], "refit": False}]))
        entry = result.models["ridge"]
        self.assertIsNone(result.final)
        self.assertIsNone(entry["final_entry"])
        self.assertIsNone(result.cv_best["refit_context"])
        self.assertEqual(entry["cv_score"], result.cv_best_score)
        self.assertTrue(math.isnan(result.final_score) and math.isnan(entry["final_score"]))

    def test_a_row_names_the_model_to_export(self):
        best, other = self.result.top(2)
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(self.result.export(Path(folder) / "best.n4a", source=best).exists())
            with self.assertRaisesRegex(ValueError, "has no final model of its own"):
                self.result.export(Path(folder) / "other.n4a", source=other)
            # The same row of another run, and a mapping that is no row of a run.
            for foreign in ({**best, "run_id": "run:other"}, {"id": "foreign"}):
                with self.assertRaisesRegex(ValueError, "run"):
                    self.result.export(Path(folder) / "foreign.n4a", source=foreign)
            self.assertEqual([path.name for path in Path(folder).iterdir()], ["best.n4a"])

    def test_several_recipes_on_several_datasets(self):
        other = data()
        other["dataset"]["name"] = "barley"
        other["dataset"]["y"]["values"] = [10 * value for value in other["dataset"]["y"]["values"]]
        recipes = [{"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"id": name, "root_seed": 5, "pipeline": [{"model": {"class": RIDGE, "params": {"alpha": alpha}}}]}} for name, alpha in (("strong", 100.0), ("weak", 0.1))]
        with RunResult(run_pipelines([{"dataset": data()}, {"dataset": other}], recipes, run_id="run:all")) as result:
            self.assertEqual([run["results"]["manifest"]["run_id"] for run in (item.to_dict() for item in result.pipelines)], [f"run:all.{number}" for number in range(1, 5)])
            rows = {(row["dataset"], row["pipeline"]): rmse(row) for row in result.top(None)}
            self.assertEqual(len(rows), 4)
            self.assertAlmostEqual(result.cv_best_score, min(rows.values()), places=12)
            self.assertEqual((result.best["dataset"], result.best["pipeline"]), min(rows, key=rows.get))
            self.assertEqual(list(result.per_dataset), ["wheat", "barley"])
            barley = result.per_dataset["barley"]
            self.assertEqual(barley.best["pipeline"], "weak")
            alone = RunResult(run_pipeline(other, recipes[1]))
            self.assertAlmostEqual(barley.best_score, alone.best_score, places=12)
            self.assertGreater(barley.best_score, result.best_score)
        self.assertEqual((result.num_predictions, result.best), (0, {}))
        with self.assertRaises(ValueError):
            result.validate()
        report = result.validate(raise_on_failure=False)
        self.assertEqual((report["valid"], report["total_count"], len(report["issues"])), (False, 0, 1))

    def test_predict_retrain_and_a_workspace(self):
        x = np.asarray(data()["dataset"]["sources"][0]["array"]["values"])[[5, 11, 17, 23]]
        test = self.result.filter(partition="test", fold_id="final")[0]
        block = self.result.predict(x)["outputs"][0]["predictions"][0]
        np.testing.assert_allclose(np.ravel(block["values"]), test["y_pred"], rtol=1e-12)
        again = self.result.retrain(data())
        self.assertAlmostEqual(again.best_score, self.result.best_score, places=12)
        with tempfile.TemporaryDirectory() as directory:
            saved = self.result.save(Path(directory) / "experiment")
            stored = Predictions(open_experiment(saved["path"]).view)
            best = stored.top(1, load_arrays=False)[0]
            self.assertEqual(best["rank_score"], self.result.cv_best_score)
            root = Path(directory) / "workspace"
            native_workspace(root, "create", project_id="names")
            native_workspace(root, "import_experiment", artifact=saved["path"])
            view = native_workspace(root, "query", run_id="run:names", read_only=True)["result"]
            self.assertEqual(Predictions(view).num_predictions, self.result.num_predictions)


if __name__ == "__main__":
    unittest.main()
