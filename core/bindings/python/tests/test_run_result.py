"""The models, arrays and display of a run from Python."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from nirs4all_core._dataset import dataset
from nirs4all_core._native_pipeline import run_pipeline, run_pipelines
from nirs4all_core._native_workspace import native_workspace
from nirs4all_core._results import open_results
from nirs4all_core._sdk import Sdk
from nirs4all_core._workspace import open_workspace
from reads import everything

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
        "schema": "nirs4all.dataset.v4",
        "schema_version": 4,
        "origin_ids": ids,
        "fold_ids": folds,
        "dataset": {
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


@unittest.skipUnless(os.environ.get("N4M_LIBRARY_PATH"), "real native runtime required")
class RunResultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dsl = [{"model": {"class": RIDGE, "params": {"alpha": {"_or_": [100.0, 0.1]}}}}]
        recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"root_seed": 5, "pipeline": dsl}}
        cls.result = run_pipeline(data(), recipe, run_id="run:names")

    def test_a_chart_of_a_model_shows_its_test_rows(self):
        (panel,) = self.result.best.chart("measured_predicted", partition=["cv", "test"])["panels"]
        points = {series["color"]["category"]: series["y"] for series in panel["series"] if isinstance(series.get("color"), dict) and "category" in series["color"]}
        self.assertEqual(len(points["test"]), 4)
        for partition in ("cv", "test"):
            np.testing.assert_allclose(points[partition], self.result.best.predictions(partition).predicted, rtol=1e-12)

    def test_a_dataset_of_io_runs_as_its_record(self):
        record = data()
        x = np.array(record["dataset"]["sources"][0]["array"]["values"])
        rows = dataset({"spectra": x}, y=record["dataset"]["y"]["values"], sample_ids=record["origin_ids"])
        recipe = [{"model": {"class": RIDGE}}]
        run, _ = run_pipelines([{"dataset": rows}], [recipe], sdk=Sdk())
        same = run_pipeline(rows.to_dict(), recipe)
        held, again = (one.best.predictions("cv") for one in (run, same))
        self.assertGreater(len(held), 1)
        np.testing.assert_array_equal(held.sample_ids, again.sample_ids)
        np.testing.assert_array_equal(held.predicted, again.predicted)

    def test_the_best_model_and_its_scores(self):
        result, best = self.result, self.result.best
        self.assertEqual((best.name, best.dataset, best.run, best.steps), ("ridge", "wheat", "run:names", []))
        rows = best.predictions("test")
        self.assertEqual(rows.measured.shape, (4,))
        self.assertEqual(rows.positions.tolist(), [5, 11, 17, 23])
        rmse = float(np.sqrt(np.mean((rows.predicted - rows.measured) ** 2)))
        self.assertAlmostEqual(best.score("test.rmse"), rmse, places=12)
        self.assertEqual(best.score(partition="test"), best.score("test.rmse"))
        self.assertEqual(rows.score(), best.score("test.rmse"))
        with self.assertWarnsRegex(UserWarning, "`accuracy` is a metric of classes, and the model predicts numbers"):
            self.assertTrue(np.isnan(best.score("test.accuracy")))
        with self.assertRaisesRegex(ValueError, "no score is named `test.nothing`.*rmse"):
            best.score("test.nothing")
        self.assertEqual(len(result.models), 2)
        self.assertEqual({model.name for model in result.models}, {"ridge"})
        self.assertEqual(best.score(), min(model.score() for model in result.models))
        self.assertEqual(result.datasets["dataset"].tolist(), ["wheat"])
        self.assertEqual(len(result.models.report()), 2)
        self.assertEqual((result.random_state, result._facts["runs"][0]["random_state"]["set_by"]), (5, "user"))
        self.assertEqual((result.warnings, result.notices), ([], []))
        self.assertEqual(result.runs["run"].tolist(), ["run:names"])
        self.assertTrue(result.validate()["valid"])
        self.assertEqual(str(result), result.text())
        for text in ("wheat: 2 models", f"Best model: ridge ({best.id})", f"{best.score('test.rmse'):.4f}"):
            self.assertIn(text, result.text())
        self.assertEqual(len(result.models.table()), 2)

    def test_a_run_without_a_final_model_lists_its_models_in_validation(self):
        result, _ = run_pipelines([{"dataset": data()}], [{"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": {"class": RIDGE}}], "refit": False}], sdk=Sdk())
        self.assertEqual(len(result.models.filter(refitted=True)), 0)
        self.assertEqual((result.best.name, result.best.refitted), ("ridge", False))
        self.assertEqual(result.best.score(), result.best.predictions("cv").score())

    def test_a_model_names_what_is_exported(self):
        best, other = self.result.models.top(2)
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(best.export(Path(folder) / "best.n4a").exists())
            with self.assertRaisesRegex(ValueError, "has no refit"):
                other.export(Path(folder) / "other.n4a")
            with self.assertRaisesRegex(ValueError, "no model has the id `foreign`"):
                self.result.models.get("foreign").export(Path(folder) / "foreign.n4a")
            self.assertEqual([path.name for path in Path(folder).iterdir()], ["best.n4a"])

    def test_a_model_of_joined_results_is_the_one_of_its_run(self):
        other, x = data(), np.eye(5)
        other["dataset"]["y"]["values"][0] += 5.0
        recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": {"class": RIDGE}}]}
        moved = run_pipeline(other, recipe, run_id="run:other")
        both = moved.join(self.result)
        for run in (self.result, moved):
            selected = both.models.get(run.best.id)
            self.assertEqual(selected.run, run.best.run)
            np.testing.assert_array_equal(selected.predict(x).predicted, run.best.predict(x).predicted)

    def test_several_recipes_on_several_datasets(self):
        other = data()
        other["dataset"]["name"] = "barley"
        other["dataset"]["y"]["values"] = [10 * value for value in other["dataset"]["y"]["values"]]
        recipes = [{"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"id": name, "root_seed": 5, "pipeline": [{"model": {"class": RIDGE, "params": {"alpha": alpha}}}]}} for name, alpha in (("strong", 100.0), ("weak", 0.1))]
        with run_pipelines([{"dataset": data()}, {"dataset": other}], recipes, sdk=Sdk(), run_id="run:all")[0] as result:
            self.assertEqual(result.runs["run"].tolist(), [f"run:all.{number}" for number in range(1, 5)])
            self.assertEqual(result.datasets["dataset"].tolist(), ["wheat", "barley"])
            barley = result.models.filter(dataset="barley")
            self.assertEqual({model.run for model in barley}, {"run:all.3", "run:all.4"})
        for closed in (lambda: result.best, lambda: len(result.models), result.validate):
            with self.assertRaisesRegex(ValueError, "closed"):
                closed()

    def test_predict_retrain_and_a_workspace(self):
        x = np.asarray(data()["dataset"]["sources"][0]["array"]["values"])[[5, 11, 17, 23]]
        np.testing.assert_allclose(self.result.predict(x).predicted, self.result.best.predictions("test").predicted, rtol=1e-12)
        again = self.result.retrain(data())
        self.assertAlmostEqual(again.best.score("test.rmse"), self.result.best.score("test.rmse"), places=12)
        with tempfile.TemporaryDirectory() as directory:
            saved = self.result.save(Path(directory) / "results")
            stored = open_results(saved)
            self.assertEqual(stored.models.top(1)[0].score(), self.result.best.score())
            np.testing.assert_equal(everything(stored), everything(self.result))
            root = Path(directory) / "workspace"
            native_workspace(root, "create", project_id="names")
            with open_workspace(root) as workspace:
                self.assertEqual(workspace.add(saved), ["run:names"])
            with open_workspace(root) as workspace:
                np.testing.assert_equal(everything(workspace.results(run="run:names")), everything(self.result))


if __name__ == "__main__":
    unittest.main()
