"""Run the Python blocks of the main documentation pages.

The blocks of a page run in order and share their variables, as a reader would run
them. Two shortcuts of the pages are completed here:

* imports that a page leaves out come from ``COMMON_IMPORTS``;
* a block that only defines a pipeline, or shows one step as a dictionary, is run
  on a small dataset, so that a refused option fails the test.

Write a comment on the line before a block that must not run, with the reason::

    <!-- docs-test: skip, needs TensorFlow -->

``<!-- docs-test: classes -->`` runs the next block on a dataset with three classes.
"""

from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest

import nirs4all

DOCS = Path(__file__).resolve().parents[3] / "docs" / "source"
PAGES = [
    "getting_started/quickstart.md",
    "getting_started/tutorial.md",
    "concepts/pipelines.md",
    "concepts/cross_validation.md",
    "concepts/augmentation.md",
    "user_guide/data/repetitions_by_source.md",
    "user_guide/predictions/analyzing_results.md",
    "user_guide/predictions/exporting_models.md",
    "user_guide/predictions/making_predictions.md",
    "user_guide/predictions/understanding_predictions.md",
    "user_guide/visualization/in_pipeline_charts.md",
    "user_guide/deployment/index.md",
    "user_guide/deployment/retrain_transfer.md",
    "user_guide/models/hyperparameter_tuning.md",
    "api/module_api.md",
    "api/sklearn_integration.md",
    "reference/api/session.md",
    "developer/sdk_testing.md",
]
# These pages use the files of the guide, and the model of its first page.
GUIDE_PAGES = [
    page.relative_to(DOCS).as_posix()
    for folder, text in (("guide", "```python"), ("reference/nodes", '"dataset.json"'))
    for page in sorted((DOCS / folder).glob("*.md"))
    if text in page.read_text(encoding="utf-8")
]
GUIDE_FILES = DOCS / "_downloads" / "guide"
COMMON_IMPORTS = """
import nirs4all
from n4m import roles
from n4m.roles import Detrend
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler
"""
# The pages use realistic sizes. These edits only make the same calls shorter.
SHORTER = [(r'("n_trials": )\d+', r"\g<1>3")]
N_TRAIN, N_TEST, N_FEATURES = 48, 12, 40


class Block(NamedTuple):
    line: int
    marker: str
    code: str


def read_blocks(text: str) -> list[Block]:
    """Return the Python blocks of a page with their docs-test marker."""
    blocks = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if lines[index].strip() == "```python":
            end = next(i for i in range(index + 1, len(lines)) if lines[i].strip() == "```")
            before = next((line for line in reversed(lines[:index]) if line.strip()), "")
            marker = re.fullmatch(r"<!-- docs-test: (.+) -->", before.strip())
            blocks.append(Block(index + 2, marker.group(1) if marker else "", "\n".join(lines[index + 1 : end])))
            index = end
        index += 1
    return blocks


def is_model(step: Any) -> bool:
    return hasattr(step, "predict") or (isinstance(step, dict) and "model" in step)


def shown_pipelines(tree: ast.Module, namespace: dict[str, Any], model: Any) -> list[list[Any]]:
    """Return the pipelines that a block shows without running them."""
    from sklearn.model_selection import KFold

    pipelines = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List) and isinstance(node.targets[0], ast.Name):
            steps = namespace[node.targets[0].id]
            if any(is_model(step) for step in steps):
                pipelines.append(steps)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Dict):
            step = eval(compile(ast.Expression(node.value), "step", "eval"), namespace)
            pipelines.append([KFold(3), step] if is_model(step) else [step, KFold(3), {"model": model}])
    return pipelines


def write_dataset(folder: Path, spectra: np.ndarray, target: np.ndarray) -> None:
    folder.mkdir(parents=True)
    header = [str(1000 + 10 * i) for i in range(N_FEATURES)]
    samples = [f"S{i // 2}" for i in range(len(spectra))]
    for name, rows in (("cal", slice(0, N_TRAIN)), ("val", slice(N_TRAIN, None))):
        pd.DataFrame(spectra[rows], columns=header).to_csv(folder / f"X{name}.csv", index=False, sep=";")
        pd.DataFrame({"target": target[rows]}).to_csv(folder / f"Y{name}.csv", index=False, sep=";")
        pd.DataFrame({"sample_id": samples[rows]}).to_csv(folder / f"M{name}.csv", index=False, sep=";")


@pytest.fixture(scope="module")
def reader_folder(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """Create the files and variables that the pages take for granted."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import LogisticRegression

    folder = tmp_path_factory.mktemp("docs")
    rng = np.random.default_rng(0)
    spectra = np.cumsum(rng.normal(size=(N_TRAIN + N_TEST, N_FEATURES)), axis=1) * 0.1 + 5
    target = 2 * spectra[:, 10] - spectra[:, 30] + rng.normal(0, 0.05, len(spectra))
    more = np.cumsum(rng.normal(size=(40, N_FEATURES)), axis=1) * 0.1 + 5
    more_target = 2 * more[:, 10] - more[:, 30] + rng.normal(0, 0.05, len(more))
    classes = np.digitize(target, np.quantile(target, [1 / 3, 2 / 3]))
    for name in ("sample_data/regression", "path/to/data", "data", "new_samples"):
        write_dataset(folder / name, spectra, target)
    (folder / "sample_data/regression.yaml").write_text("folder: regression\n", encoding="utf-8")
    write_dataset(folder / "classes", spectra, classes)

    train, test = slice(0, N_TRAIN), slice(N_TRAIN, None)
    (folder / "exports").mkdir()
    for model, y, names in ((PLSRegression(3), target, ("model.n4a", "exports/wheat_model.n4a")), (LogisticRegression(), classes, ("classifier.n4a",))):
        result = nirs4all.run([{"model": model}], (spectra[train], y[train]), verbose=0, save_charts=False, workspace_path=folder / "models")
        for name in names:
            result.export(folder / name)
    (folder / "corrupt.n4a").write_bytes(b"not an archive")

    variables = {
        "X_new": spectra[test],
        "X_test": spectra[test],
        "y_test": target[test],
        "X_background": spectra[train],
        "X_train": spectra[train],
        "y_train": target[train],
        "y_new": target[test],
        "X_calibration": more[::2],
        "y_calibration": more_target[::2],
        "X_score": more[1::2],
        "y_score": more_target[1::2],
        "X_wrong_shape": spectra[test][:, :7],
        "dataset": str(folder / "data"),
        "classes": str(folder / "classes"),
    }
    return folder, variables


def run_blocks(page: str, namespace: dict[str, Any], data: dict[str, Any]) -> None:
    """Run the blocks of a page, and the pipelines that they only show on ``data``."""
    from sklearn.linear_model import LogisticRegression, Ridge

    failures = []
    ran = 0
    for block in read_blocks((DOCS / page).read_text(encoding="utf-8")):
        if block.marker.startswith("skip"):
            assert re.match(r"skip, \w", block.marker), f"{page}:{block.line}: give the reason after 'skip,'"
            continue
        assert block.marker in ("", "classes"), f"{page}:{block.line}: unknown marker {block.marker!r}"
        code = block.code
        for pattern, replacement in SHORTER:
            code = re.sub(pattern, replacement, code)
        try:
            tree = ast.parse(code)
            exec(compile(tree, f"{page}:{block.line}", "exec"), namespace)
            on_classes = block.marker == "classes"
            shown = [] if "nirs4all.run(" in code else shown_pipelines(tree, namespace, LogisticRegression() if on_classes else Ridge())
            for steps in shown:
                nirs4all.run(steps, data["classes" if on_classes else "dataset"], verbose=0, save_charts=False)
            ran += 1
        except Exception as error:  # every block of the page is reported
            failures.append(f"{page}:{block.line}: {type(error).__name__}: {str(error)[-400:]}")
    assert not failures, "\n\n".join(failures)
    assert ran


@pytest.mark.parametrize("page", PAGES)
def test_page_blocks_run(page: str, reader_folder: tuple[Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sklearn.model_selection import KFold

    folder, variables = reader_folder
    monkeypatch.chdir(folder)
    monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(tmp_path / "workspace"))
    namespace: dict[str, Any] = dict(variables)
    exec(COMMON_IMPORTS, namespace)
    namespace["pipeline"] = [KFold(3), {"model": namespace["PLSRegression"](3)}]

    run_blocks(page, namespace, variables)


@pytest.fixture
def guide_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy the files of the guide, and train the model of its first page."""
    folder = shutil.copytree(GUIDE_FILES, tmp_path / "guide")
    monkeypatch.chdir(folder)
    monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(tmp_path / "workspace"))
    nirs4all.run("ridge.recipe.json", "dataset.json", random_state=17, verbose=0).export("model.n4a")
    return folder


@pytest.mark.parametrize("page", GUIDE_PAGES)
def test_guide_blocks_run(page: str, guide_folder: Path) -> None:
    run_blocks(page, {}, {"dataset": "dataset.json"})


@pytest.mark.parametrize("recipe", sorted(path.name for path in GUIDE_FILES.glob("*.recipe.json")))
def test_guide_recipes_run(recipe: str, guide_folder: Path) -> None:
    data = "sources.json" if recipe.startswith("residual") else "dataset.json"
    assert nirs4all.run(recipe, data, verbose=0).cv_best_score < 1
