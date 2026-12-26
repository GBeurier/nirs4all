"""The option `tuning` of `nirs4all.run`: a search of Core over the parameters of the steps."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
from nirs4all_core import dataset as io_dataset
from nirs4all_core.methods import UnsupportedRecipe
from sklearn.base import is_classifier

#: The options of `tuning` that the recipe language has under the same name.
SEARCH = ("engine", "sampler", "pruner", "seed", "metric", "direction", "n_trials", "force_params", "space")
#: The other options: the data, and the file that keeps the trials.
READ = {*SEARCH, "score_data", "winner", "tuning_id", "storage", "study_name", "resume"}


class SearchStopped(RuntimeError):
    """`progress_callback` stopped a search. The trials that finished are in its `storage`."""


class Tuning:
    """One search: its named steps, its rows and its options, as Core reads them."""

    def __init__(self, pipeline: Any, data: Any, tuning: Any) -> None:
        from nirs4all.pipeline.dagml.pipeline_objective_compiler import _compile_linear_estimator, _LinearPipelineEstimator, _PassthroughTransformer

        from .run import _coerce_public_tuning_payload, _load_tuning_sources, _tuning_spec_payload

        self._options = dict(_coerce_public_tuning_payload(tuning))
        self._callback = self._options.pop("progress_callback", None)
        if self._callback is not None and not callable(self._callback):
            raise TypeError("`progress_callback` of `tuning` must be a function")
        _tuning_spec_payload(self._options)
        if other := sorted(key for key, value in self._options.items() if value is not None and key not in READ and not (key == "n_jobs" and value == 1)):
            raise UnsupportedRecipe(f"Core does not take the option `{other[0]}` of `tuning` yet.")
        if type(data).__name__ in ("DataProvider", "MultimodalSpectroDataset"):
            raise UnsupportedRecipe("Core does not search on several sources from Python yet.")
        data, self._options = _load_tuning_sources(data, self._options)
        estimator = _compile_linear_estimator(pipeline)
        named = isinstance(estimator, _LinearPipelineEstimator) or hasattr(estimator, "named_steps")
        steps = estimator.steps if named else [("model", estimator)]
        self._names = {name for name, _ in steps} | {"model"}
        kept = [(name, step) for name, step in steps[:-1] if step != "passthrough" and not isinstance(step, _PassthroughTransformer)]
        shown = (self._options.get("winner") or {}).get("model_name") or (steps[-1][0] if named else None)
        self._last = steps[-1][0]
        self.steps = [*({"name": name, "transform": step} for name, step in kept), {"model": steps[-1][1]} | ({"name": shown} if shown else {})]
        self._winner_score: Any = None
        self._classifier = is_classifier(steps[-1][1])
        self._parts = self._rows(data, pipeline)

    def _rows(self, data: Any, pipeline: Any) -> dict[str, tuple[Any, ...]]:
        """`X`, `y`, the sample names, the groups and the metadata of each part of the data."""
        from .run import _raw_array_tuning_dataset, _score_data_for_run, _winner_payload_for_run

        parts = {"train": _raw_array_tuning_dataset(data, pipeline)}
        if self._options.get("score_data") is not None:
            x, y, _, ids, groups, metadata, extractor = _score_data_for_run(self._options, pipeline)
            if extractor is not None:
                raise UnsupportedRecipe("Core does not search with a conformal metric yet.")
            parts["score"] = (x, y, ids, groups, metadata)
        if (winner := self._options.get("winner")) is not None:
            x, y, score, _, ids, *_, metadata = _winner_payload_for_run(winner, pipeline)
            if x is None or y is None:
                raise UnsupportedRecipe("Core gives the scores of `winner` itself: write its `X` and its `y_true`.")
            self._winner_score = score
            parts["test"] = (x, y, ids, None, metadata)
        return parts

    @property
    def follow(self) -> Callable[[dict[str, Any]], None] | None:
        """What Core calls after each trial. The function of the user stops the search when it returns False."""
        callback = self._callback
        if callback is None:
            return None

        def told(checkpoint: dict[str, Any]) -> None:
            if callback({"checkpoint": checkpoint}) is False:
                raise SearchStopped(f"`progress_callback` returned False, so the search is cancelled between trials, after {len(checkpoint['trials'])} of them.")

        return told

    def check(self, best_score: float) -> None:
        """Warn when the user gave a score of the winner that its predictions do not have."""
        given = self._winner_score
        if given is not None and not np.isclose(float(given), best_score):
            warnings.warn(f"`winner` gives the score {float(given):.6g}, and the predictions of its `X` have {best_score:.6g}. The result has the second one.", UserWarning, stacklevel=3)

    def path(self, name: str) -> str:
        """A searched parameter in the recipe language: `<step>.<parameter>`, or the name of a step."""
        head, _, inner = name.strip().replace("__", ".").partition(".")
        if head not in self._names:
            return "model." + name.strip().replace(".", "__")
        if head == self._last:  # The recipe language names the last model so, whatever its own name is.
            head = "model"
        return f"{head}.{inner.replace('.', '__')}" if inner else head

    def options(self) -> dict[str, Any]:
        """The option `tuning` of the recipe."""
        search = {key: self._options[key] for key in SEARCH if self._options.get(key) is not None}
        for key in {"space", "force_params"} & set(search):
            search[key] = {self.path(name): value for name, value in search[key].items()}
        return search

    def record(self) -> dict[str, Any]:
        """The rows, with one validation fold for `score_data`, and the file of the trials."""
        from .core_run import _metadata, finite, target_values

        ids = {part: [f"{part}:{row}" for row in range(len(x))] if given is None else [str(name) for name in given] for part, (x, _, given, *_) in self._parts.items()}
        partitions = ["test" if part == "test" else "train" for part in ids for _ in ids[part]]
        y = target_values(np.concatenate([np.asarray(part[1]) for part in self._parts.values()]), self._classifier)
        groups = [part[3] for part in self._parts.values()]
        counts = [len(names) for names in ids.values()]
        tables = [pd.DataFrame(part[4], index=range(count)) for part, count in zip(self._parts.values(), counts, strict=True)]
        built = io_dataset(
            {"spectra": finite(np.concatenate([np.asarray(part[0], dtype=float) for part in self._parts.values()]))},
            sample_ids=[name for part in ids.values() for name in part], partitions=partitions, name="dataset",
            groups=None if any(group is None for group in groups) else [str(name) for group in groups for name in group],
            task_type="classification" if self._classifier else "regression", **y,
            metadata=_metadata(tables, counts, np.arange(sum(counts))) or None, representations={"spectra": "tabular_numeric"},
        )
        record: dict[str, Any] = {"dataset": dict(built.to_dict())}
        if "score" in ids:
            record["folds"] = [{"fold_id": "score_data", "train_sample_ids": ids["train"], "validation_sample_ids": ids["score"]}]
        if (storage := self._options.get("storage")) is not None:
            record["search_checkpoint"] = str(self._trials_file(str(storage)))
        return record

    def _trials_file(self, storage: str) -> Path:
        """`storage` is a folder, and `study_name` the file in it. A search that does not resume starts a new file."""
        address = urlparse(storage)
        if address.scheme not in ("", "file"):
            raise UnsupportedRecipe(f"Core keeps the trials of a search in a folder, and `{address.scheme}:` is not one.")
        file = Path(unquote(address.path)) / f"{self._options.get('study_name') or 'study'}.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        if not self._options.get("resume"):
            file.unlink(missing_ok=True)
        return file

    def rename(self, search: dict[str, Any]) -> None:
        """Give the parameters of a finished search the names that the user wrote."""
        user = {self.path(name): name for name in [*self._options["space"], *(self._options.get("force_params") or {})]}

        def written(params: Mapping[str, Any]) -> dict[str, Any]:
            return {user.get(name, name): value for name, value in params.items()}

        search["params"] = written(search["params"])
        search["trials"] = [{**trial, "params": written(trial["params"])} for trial in search["trials"]]
