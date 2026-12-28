"""AutoGluon in a run of Core.

A recipe asks for it with `framework: autogluon`, in the step or in its model, or with the class `TabularPredictor`.
"""

from __future__ import annotations

import io
import tempfile
import zipfile
from collections.abc import Mapping
from contextlib import suppress
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
from nirs4all_core._sklearn_host import SklearnHost
from sklearn.utils.metaestimators import available_if


class AutoGluon:
    """One `TabularPredictor`, fitted on the rows of one fit. Its own models and holdout come from these rows.

    Args:
        params: The options of `TabularPredictor.fit`, with `eval_metric` and `verbosity` of the predictor.
            `random_state` is the seed of its models; without it, AutoGluon uses its own fixed seeds.
    """

    def __init__(self, params: Mapping[str, Any]) -> None:
        self.params = {key: value for key, value in params.items() if value is not None}

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        import pandas as pd
        from autogluon.tabular import TabularPredictor

        if y.ndim > 1:
            raise ValueError("AutoGluon learns one target. Choose one, or write one model for each target.")
        kind = "regression"
        if y.dtype.kind == "i":
            self.classes_ = np.unique(y)
            kind = "multiclass" if len(self.classes_) > 2 else "binary"
        options = {"presets": "medium_quality", **self.params}
        seed = options.pop("random_state", None)
        if seed is not None:
            options["ag_args_fit"] = {**options.get("ag_args_fit", {}), "random_seed": seed}
        metric = {"eval_metric": options.pop("eval_metric")} if "eval_metric" in options else {}
        rows = pd.DataFrame(x)
        rows["__target__"] = y
        self.directory = tempfile.TemporaryDirectory(prefix="nirs4all_autogluon_")
        self.predictor = TabularPredictor(label="__target__", path=self.directory.name, problem_type=kind, verbosity=options.pop("verbosity", 0), **metric)
        self.predictor.fit(rows, **options)

    def predict(self, x: np.ndarray) -> np.ndarray:
        import pandas as pd

        return np.asarray(self.predictor.predict(pd.DataFrame(x)))

    @available_if(lambda self: hasattr(self, "classes_"))
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """One column for each class, in the order of `classes_`."""
        import pandas as pd

        return np.asarray(self.predictor.predict_proba(pd.DataFrame(x))[list(self.classes_)])

    def __getstate__(self) -> dict[str, Any]:
        """The parameters, and the folder of the predictor as a ZIP."""
        state = {key: value for key, value in self.__dict__.items() if key not in ("predictor", "directory")}
        block, folder = io.BytesIO(), Path(self.directory.name)
        with zipfile.ZipFile(block, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(path for path in folder.rglob("*") if path.is_file()):
                archive.write(file, file.relative_to(folder))
        return state | {"files": block.getvalue()}

    def __setstate__(self, state: dict[str, Any]) -> None:
        from autogluon.tabular import TabularPredictor

        files = state.pop("files")
        self.__dict__.update(state)
        self.directory = tempfile.TemporaryDirectory(prefix="nirs4all_autogluon_")
        with zipfile.ZipFile(io.BytesIO(files)) as archive:
            archive.extractall(self.directory.name)
        self.predictor = TabularPredictor.load(self.directory.name)


class AutoGluonHost(SklearnHost):
    """Runs AutoGluon for Core."""

    name = f"{AutoGluon.__module__}.{AutoGluon.__qualname__}"

    def owns(self, operator: Any) -> bool:
        """Whether `operator` is the predictor of AutoGluon."""
        cls = operator if isinstance(operator, type) else type(operator)
        return cls is AutoGluon or cls.__name__ == "TabularPredictor" and cls.__module__.startswith("autogluon.")

    def reference(self, operator: Any, role: str | None = None) -> str:
        """The name of AutoGluon. A predictor object is refused, because each fit makes its own."""
        if not isinstance(operator, type):
            raise ValueError("Write the class `TabularPredictor` and its options in `params`: each fit makes a new predictor.")
        return f"python:{self.name}"

    def _describe(self, name: str, made: Any = None) -> dict[str, Any] | None:
        if find_spec("autogluon") is None:
            return None
        library = "autogluon.tabular"
        with suppress(metadata.PackageNotFoundError):
            library = f"autogluon.tabular {metadata.version('autogluon.tabular')}"
        return {"roles": ["regressor", "classifier"], "capabilities": ["open_params", "predict_proba"], "inputs": {"y": "required"}, "params": [], "library": library}

    def _make(self, name: str, params: Mapping[str, Any]) -> AutoGluon:
        return AutoGluon(params)


def write_autogluon(value: Any, key: str = "") -> Any:
    """Write `framework: autogluon` of a recipe, in a step or in its model, as the name of its operator."""
    if isinstance(value, Mapping):
        written = {name: write_autogluon(item, name) for name, item in value.items()}
        if written.get("framework") != "autogluon":
            return written
        del written["framework"]
        return written | {"class" if key == "model" else "model": f"python:{AutoGluonHost.name}"}
    if isinstance(value, (list, tuple)):
        return type(value)(write_autogluon(item) for item in value) if type(value) in (list, tuple) else value
    return value
