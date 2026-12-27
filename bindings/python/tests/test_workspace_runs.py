"""The runs, the recipes and the models that a workspace keeps, from Python."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from nirs4all_core import NativePipeline, RunResult, create_workspace, open_workspace, run_pipeline, run_pipelines
from test_run_result import RIDGE, data


def recipe(name, alpha):
    model = {"class": RIDGE, "params": {"alpha": alpha}}
    return {"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"id": name, "pipeline": [{"model": model}]}}


@unittest.skipUnless(os.environ.get("N4M_LIBRARY_PATH"), "real native runtime required")
class WorkspaceRunsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_the_stored_runs_rank_as_the_runs_in_memory(self):
        root = self.folder / "project"
        runs = run_pipelines([{"dataset": data()}], [recipe("weak", 100.0), recipe("strong", 0.1)], run_id="run:two", workspace=root)
        with self.assertRaisesRegex(RuntimeError, "`alpha`"):
            run_pipeline(data(), recipe("wrong", "a text"), run_id="run:wrong", workspace=root)
        with open_workspace(root) as workspace:
            found = workspace.find_runs()
            self.assertEqual([(run["name"], run["status"]) for run in found], [("weak", "finished"), ("strong", "finished"), ("wrong", "failed")])
            self.assertEqual(workspace.find_runs("other"), [])
            stored, memory = workspace.predictions(), RunResult(runs).predictions
            self.assertEqual([row["rank_score"] for row in stored.top()], [row["rank_score"] for row in memory.top()])
            self.assertEqual(stored.report(), memory.report())
            for own, row in zip(stored.filter_predictions(), memory.filter_predictions(), strict=True):
                np.testing.assert_array_equal(own["y_pred"], row["y_pred"])
            self.assertEqual({row["run_id"] for row in workspace.predictions("run:two.1").to_dicts()}, {"run:two.1"})

            path = workspace.export_model("run:two.2", self.folder / "strong.n4a")
            x, ids = data()["dataset"]["sources"][0]["array"]["values"][:3], ["a", "b", "c"]
            values = [model.predict(x, sample_ids=ids)["outputs"][0]["predictions"][0]["values"] for model in (NativePipeline.load(path), runs[1])]
            self.assertEqual(*values)

            workspace.remove_run("run:wrong")
            workspace.remove_run("run:two.1")
            self.assertEqual([run["name"] for run in workspace.find_runs()], ["strong"])
            copy = workspace.backup(self.folder / "copy")
        files = [len(list((root_ / "objects").iterdir())) for root_ in (root, copy)]
        self.assertLess(files[1], files[0])

    def test_reading_leaves_the_folder_as_it_was(self):
        def state(folder):
            return {path: (path.stat().st_mtime_ns, path.is_file() and path.read_bytes()) for path in folder.rglob("*")}

        root = self.folder / "project"
        memory = RunResult([run_pipeline(data(), recipe("one", 0.1), run_id="run:one", workspace=root)])
        (root / "objects" / ("0" * 64)).write_text("a file that a stopped writer left")
        before = state(root)
        with open_workspace(root) as workspace:
            workspace.find_runs()
            predictions = workspace.predictions()
        # The predictions stay after the workspace is closed.
        stored = [row["y_pred"] for row in predictions.filter_predictions()]
        for own, row in zip(stored, memory.predictions.filter_predictions(), strict=True):
            np.testing.assert_array_equal(own, row["y_pred"])
        self.assertEqual(state(root), before)

        with create_workspace(self.folder / "new", project_id="new") as workspace:
            predictions = workspace.predictions()
            self.assertEqual((workspace.find_runs(), predictions.report(), predictions.top()), ([], [], []))
        # A history that does not exist is not an empty one.
        empty, absent = self.folder / "empty", self.folder / "absent"
        empty.mkdir()
        for path in (empty, absent):
            with self.assertRaisesRegex(FileNotFoundError, "holds no workspace"):
                open_workspace(path)
        self.assertEqual((list(empty.iterdir()), absent.exists()), ([], False))

    def test_several_processes_train_in_one_workspace_at_once(self):
        root = self.folder / "project"
        create_workspace(root).close()
        program = (
            "import json, sys\nfrom nirs4all_core import run_pipeline\n"
            "root, number, data, recipe = sys.argv[1:]\n"
            "for run in range(3):\n"
            "    run_pipeline(json.loads(data), json.loads(recipe), run_id=f'run:{number}.{run}', workspace=root)\n"
        )
        texts = [json.dumps(data()), json.dumps(recipe("shared", 0.1))]
        environment = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}
        started = [subprocess.Popen([sys.executable, "-c", program, str(root), str(number), *texts], stderr=subprocess.PIPE, text=True, env=environment) for number in range(4)]
        errors = [process.communicate(timeout=300)[1] for process in started]
        self.assertEqual([process.returncode for process in started], [0] * 4, errors)
        with open_workspace(root) as workspace:
            runs = workspace.find_runs()
            self.assertEqual({run["run_id"] for run in runs}, {f"run:{number}.{run}" for number in range(4) for run in range(3)})
            self.assertEqual({run["status"] for run in runs}, {"finished"})
            self.assertEqual(len({row["rank_score"] for row in workspace.predictions().top(20)}), 1)

    def test_a_copy_of_the_results_answers_as_the_original(self):
        predictions = RunResult(run_pipeline(data(), recipe("one", 0.1), run_id="run:one")).predictions
        self.assertEqual(copy.deepcopy(predictions).report(), predictions.report())
        self.assertEqual(copy.deepcopy(predictions).report(), predictions.report())

    def test_a_recipe_goes_from_a_run_to_another_workspace(self):
        root = self.folder / "project"
        run = run_pipeline(data(), recipe("first", 0.1), run_id="run:one", workspace=root)
        with open_workspace(root) as workspace, create_workspace(self.folder / "other") as other:
            workspace.save_recipe("best", from_run="run:one", category="regression", tags=["kept"], description="The best one")
            with self.assertRaisesRegex(RuntimeError, "another recipe `best`"):
                workspace.save_recipe("best", [{"model": RIDGE}])
            other.save_recipe("mine", [{"model": RIDGE}])
            receipt = other.merge(workspace)
            self.assertEqual(receipt, {"copied": {"run": 1, "recipe": 1}, "left_out": []})
            self.assertEqual([found["recipe_id"] for found in other.find_recipes()], ["mine", "best"])
            self.assertEqual([found["recipe_id"] for found in other.find_recipes(tags=["kept"], text="BEST")], ["best"])
            again = run_pipeline(data(), other.recipe("best")["pipeline"])
            scores = [RunResult(one).top()[0]["rank_score"] for one in (run, again)]
            self.assertEqual(*scores)
            other.remove_recipe("mine")
            self.assertEqual(len(other.find_recipes()), 1)
            saved = RunResult(run_pipeline(data(), recipe("second", 1.0), run_id="run:two")).save(self.folder / "saved")
            other.import_run(saved["path"])
            self.assertEqual([found["name"] for found in other.find_runs()], ["first", "second"])


if __name__ == "__main__":
    unittest.main()
