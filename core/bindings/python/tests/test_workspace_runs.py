"""The runs, the recipes and the models that a workspace keeps, from Python."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from nirs4all_core._models import load_model
from nirs4all_core._native_pipeline import run_pipeline, run_pipelines
from nirs4all_core._sdk import Sdk
from nirs4all_core._workspace import create_workspace, open_workspace
from reads import everything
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
        memory, _ = run_pipelines([{"dataset": data()}], [recipe("weak", 100.0), recipe("strong", 0.1)], sdk=Sdk(), run_id="run:two", workspace=root)
        with self.assertRaisesRegex(ValueError, "`alpha`"):
            run_pipeline(data(), recipe("wrong", "a text"), run_id="run:wrong", workspace=root)
        with open_workspace(root) as workspace:
            found = workspace.results().runs
            # The last run is the first one.
            self.assertEqual(list(zip(found["name"], found["status"], strict=True)), [("wrong", "failed"), ("strong", "finished"), ("weak", "finished")])
            self.assertEqual(len(workspace.results(dataset="other").runs), 0)
            stored = workspace.results(status="finished")
            self.assertEqual([model.score() for model in stored.models.sort()], [model.score() for model in memory.models.sort()])
            np.testing.assert_equal(stored.models.report().to_dict("list"), memory.models.report().to_dict("list"))
            np.testing.assert_equal(everything(stored), everything(memory))
            self.assertEqual({model.run for model in workspace.results(run="run:two.1").models}, {"run:two.1"})

            path = workspace.results(run="run:two.2").best.export(self.folder / "strong.n4a")
            x, ids = np.array(data()["dataset"]["sources"][0]["array"]["values"][:3]), ["a", "b", "c"]
            (strong,) = memory.models.filter(run="run:two.2")
            np.testing.assert_array_equal(load_model(path, Sdk()).predict(x, ids).predicted, strong.predict(x, ids).predicted)

            workspace.remove_run("run:wrong")
            workspace.remove_run("run:two.1")
            self.assertEqual(workspace.results().runs["name"].tolist(), ["strong"])
            copy = workspace.backup(self.folder / "copy")
        files = [len(list((root_ / "objects").iterdir())) for root_ in (root, copy)]
        self.assertLess(files[1], files[0])

    def test_reading_leaves_the_folder_as_it_was(self):
        def state(folder):
            return {path: (path.stat().st_mtime_ns, path.is_file() and path.read_bytes()) for path in folder.rglob("*")}

        root = self.folder / "project"
        memory = run_pipeline(data(), recipe("one", 0.1), run_id="run:one", workspace=root)
        (root / "objects" / ("0" * 64)).write_text("a file that a stopped writer left")
        before = state(root)
        with open_workspace(root) as workspace:
            stored = workspace.results()
        # The results stay after the workspace is closed.
        np.testing.assert_equal(everything(stored), everything(memory))
        self.assertEqual(state(root), before)

        with create_workspace(self.folder / "new", name="new") as workspace:
            results = workspace.results()
            self.assertEqual((len(results.runs), len(results.models), results.text()), (0, 0, "No results yet."))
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
            "import json, sys\nfrom nirs4all_core._native_pipeline import run_pipeline\n"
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
            results = workspace.results()
            self.assertEqual(set(results.runs["run"]), {f"run:{number}.{run}" for number in range(4) for run in range(3)})
            self.assertEqual(set(results.runs["status"]), {"finished"})
            self.assertEqual(len({model.score() for model in results.models.top(20)}), 1)

    def test_a_recipe_goes_from_a_run_to_another_workspace(self):
        root = self.folder / "project"
        run = run_pipeline(data(), recipe("first", 0.1), run_id="run:one", workspace=root)
        with open_workspace(root) as workspace, create_workspace(self.folder / "other") as other:
            workspace.save_recipe("best", None, from_run="run:one", category="regression", tags=["kept"], description="The best one")
            with self.assertRaisesRegex(ValueError, "another recipe `best`"):
                workspace.save_recipe("best", [{"model": RIDGE}])
            other.save_recipe("mine", [{"model": RIDGE}])
            receipt = other.merge(workspace)
            self.assertEqual(receipt, {"copied": {"run": 1, "recipe": 1}, "left_out": []})
            self.assertEqual(list(other.find_recipes()["recipe_id"]), ["mine", "best"])
            self.assertEqual(list(other.find_recipes(tags=["kept"], text="BEST")["recipe_id"]), ["best"])
            again = run_pipeline(data(), other.recipe("best")["recipe"])
            self.assertEqual(again.best.score(), run.best.score())
            other.remove_recipe("mine")
            self.assertEqual(len(other.find_recipes()), 1)


if __name__ == "__main__":
    unittest.main()
