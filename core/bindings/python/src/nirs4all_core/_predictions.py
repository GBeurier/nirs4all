"""The predicted and measured values of samples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from ._frame import Table, as_table, shown, target_columns, write_frame
from ._question import Question, given
from ._sdk import Sdk


class Predictions:
    """The predictions of a run, of `predict`, or of another program.

    The fields are arrays with one line for each row: ``measured`` and ``predicted`` have one column for each target when
    there are several. Core reads them once, when the first one is needed. A field that these predictions do not have is None.

    Example:
        >>> predictions = result.best.predictions("test")
        >>> predictions.predicted - predictions.measured
        >>> predictions.filter(metadata={"site": "Montpellier"}).score("rmse")
        >>> nirs4all.predict("model.n4a", X_new).table()
    """

    #: The JSON text of the calibration that made the intervals.
    _calibration: str | None = None

    def __init__(self, question: Question, rows: Mapping[str, Any] | None = None) -> None:
        self._rows = dict(rows or {})
        self._question = replace(question, predictions=self._rows)
        self._whole = replace(question, predictions=None)

    @cached_property
    def _read(self) -> tuple[Table, dict[str, Any]]:
        answer = self._whole.ask("predictions", **self._rows)
        return answer.tables[0], answer.record

    def _column(self, name: str) -> Any:
        return self._read[0].columns.get(name)

    def _by_target(self, word: str) -> Any:
        """One column for each target, or the only one."""
        found = self._starting(word)
        if not found:
            return self._column(word)
        # A target that nobody measured has no column, and keeps its place beside the others.
        names = [target["name"] for target in self.targets] if word != "probability" else []
        places = names if found.keys() <= set(names) else found
        return np.column_stack([found.get(name, np.full(len(self), np.nan)) for name in places])

    def _starting(self, word: str) -> dict[str, np.ndarray]:
        """The columns `word.name`, by their name."""
        return {title.removeprefix(f"{word}."): cells for title, cells in self._read[0].columns.items() if title.startswith(f"{word}.")}

    @property
    def sample_ids(self) -> np.ndarray:
        """The name of the sample of each row."""
        return self._read[0].columns["sample_ids"]

    @property
    def scan_ids(self) -> np.ndarray | None:
        """The names of the scans, when a sample has several."""
        return self._column("scan_ids")

    @property
    def measured(self) -> np.ndarray | None:
        """The measured values, or the true classes."""
        return self._by_target("measured")

    @property
    def predicted(self) -> np.ndarray:
        """The predicted values, or the predicted classes."""
        return self._by_target("predicted")

    @property
    def residuals(self) -> np.ndarray | None:
        """The predicted values minus the measured ones."""
        return self._by_target("residual")

    @property
    def probabilities(self) -> np.ndarray | None:
        """One column for each of `classes`."""
        return self._by_target("probability")

    @property
    def classes(self) -> list[str] | None:
        """The names of the classes, in the order of `probabilities`."""
        return self._read[1]["classes"]

    @property
    def targets(self) -> list[dict[str, Any]]:
        """The ``name``, the ``unit`` and the ``classes`` of each target."""
        return list(self._read[1]["targets"])

    @property
    def model(self) -> Any:
        """The id of the model, or the one of each row when there are several models."""
        several = self._column("model")
        return self._read[1]["model"] if several is None else several

    @property
    def partition(self) -> Any:
        """The name of the partition, or the one of each row when there are several partitions."""
        several = self._column("partition")
        return self._read[1]["partition"] if several is None else several

    @property
    def fold(self) -> np.ndarray | None:
        """The fold of the model that predicted each row."""
        return self._column("fold")

    @property
    def group(self) -> np.ndarray | None:
        """The group of each row."""
        return self._column("group")

    @property
    def repetition(self) -> np.ndarray | None:
        """The repetition of the folds, when they are drawn several times."""
        return self._column("repetition")

    @property
    def positions(self) -> np.ndarray | None:
        """The place of each row in the dataset."""
        return self._column("positions")

    @property
    def n_scans(self) -> np.ndarray | None:
        """The number of scans behind each row, after `average_scans`."""
        return self._column("n_scans")

    @property
    def n_excluded(self) -> np.ndarray | None:
        """The number of scans that the mean of each row leaves out."""
        return self._column("n_excluded")

    @property
    def metadata(self) -> Any:
        """The metadata columns of the samples, as a table."""
        return as_table(self._starting("metadata"))

    @property
    def intervals(self) -> Any:
        """A table with ``sample_ids``, ``target``, ``coverage``, ``lower``, ``upper`` and the ``guarantee`` of the calibration."""
        table, record = self._read
        names = [target["name"] for target in record["targets"]]
        parts = []
        for interval in record["intervals"]:
            for name in names:
                column = f"{interval['coverage']}" if len(names) == 1 else f"{interval['coverage']}.{name}"
                parts.append({
                    "sample_ids": self.sample_ids, "target": _repeated(name, table.rows), "coverage": np.full(table.rows, interval["coverage"]),
                    "lower": table.columns[f"lower.{column}"], "upper": table.columns[f"upper.{column}"],
                    "guarantee": _repeated((interval["guarantee"] or {}).get("status"), table.rows),
                })
        return as_table(_stacked(parts, ("sample_ids", "target", "coverage", "lower", "upper", "guarantee")))

    @property
    def class_sets(self) -> Any:
        """A table with ``sample_ids``, ``coverage`` and ``class``: one line for each class of the set of a sample."""
        parts = []
        for one in self._read[1]["class_sets"] or []:
            lines = [(sample, name) for sample, names in zip(self.sample_ids, one["sets"], strict=True) for name in names]
            parts.append({"sample_ids": _texts([sample for sample, _ in lines]), "coverage": np.full(len(lines), one["coverage"]), "class": _texts([name for _, name in lines])})
        return as_table(_stacked(parts, ("sample_ids", "coverage", "class")))

    @property
    def unpredicted(self) -> list[dict[str, Any]]:
        """The rows without a prediction: ``sample_id`` and ``reason``."""
        return list(self._read[1]["unpredicted"])

    @cached_property
    def warnings(self) -> list[str]:
        """What to know before these values are used."""
        return [*self._whole.ask("facts").record["warnings"], *self._read[1]["not_independent"]]

    def __len__(self) -> int:
        return self._read[0].rows

    def filter(self, **conditions: Any) -> Predictions:
        """Keep rows by ``sample_ids``, ``fold``, ``group`` or ``metadata``, a mapping of its columns. A condition is as for `Models.filter`."""
        known = self._rows.get("filter", {})
        if twice := known.keys() & conditions.keys():
            raise ValueError(f"These rows have a condition on `{min(twice)}` already: give all its values in one `filter`.")
        return Predictions(self._whole, {**self._rows, "filter": {**known, **conditions}})

    def average_scans(self, by: str | Sequence[str] | None = None, method: str | None = None, exclude_outliers: bool | None = None,
                      outlier_level: float | None = None, weights: str | None = None) -> Predictions:
        """One prediction for each sample that has several scans. See `Models.average_scans`."""
        fields = given(by=by, method=method, exclude_outliers=exclude_outliers, outlier_level=outlier_level, weights=weights)
        return Predictions(self._whole.then("average_scans", **fields), self._rows)

    def with_measured(self, values: Any) -> Predictions:
        """The same predictions with values that were measured after them.

        Args:
            values: One value for each row, in their order, with one column for each target. Or the values by the names of the samples:
                a mapping, or a series or a table of pandas whose index has these names.

        Example:
            >>> nirs4all.predict(model, X_new).with_measured({"leaf 1": 12.4, "leaf 2": 11.9}).score("rmse")
        """
        columns: dict[str, Any] = {}
        if isinstance(values, Mapping):
            columns["sample_ids"], values = list(values), np.asarray(list(values.values()))
        elif hasattr(values, "index") and not callable(values.index) and values.index.dtype.kind not in "iuf":
            columns["sample_ids"] = list(values.index)
        names = [target["name"] for target in self.targets]
        made = Predictions(Question(self._alone().with_measured(write_frame(columns | target_columns("measured", values, names if len(names) > 1 else None))), self._whole.sdk))
        made._calibration = self._calibration
        return made

    def _alone(self) -> Any:
        """These rows as results of their own, for the functions that take the predictions of one model."""
        if not self._rows and not self._whole.select:
            return self._whole.handle
        table, record = self._read
        if record["model"] is None or not isinstance(record["partition"], str):
            raise ValueError("Take the predictions of one model and of one partition: `result.best.predictions(\"test\")`.")
        from ._native import ResultsHandle

        said = {"name": record["model"], **{name: record[name] for name in ("dataset", "partition", "task", "classes")}}
        return ResultsHandle.predictions(write_frame({title: cells for title, cells in table.columns.items() if title not in ("fold", "partition")}, said))

    def _calibrated(self, calibration: str) -> Predictions:
        """These predictions with their intervals or sets of classes. `calibration` is its JSON text."""
        made = Predictions(Question(self._alone().calibrated(calibration), self._whole.sdk))
        made._calibration = calibration
        return made

    def score(self, metric: Any = None) -> float:
        """One score of these rows: a name such as ``rmse``, or your own metric, as for `Model.score`."""
        return self._question.score(metric)

    def scores(self, each: str | Sequence[str] | None = None) -> Any:
        """All the scores of these rows. ``each`` adds a line for each ``target``, ``class`` or ``fold``."""
        return self._question.table("scores", each=each)

    def table(self, layout: str = "long") -> Any:
        """The rows as a table: ``long`` has a line for each sample and model, ``wide`` a column for each model."""
        if layout == "long":
            return shown(self._read[0])
        return self._whole.table("predictions", **{**self._rows, "layout": layout})

    def chart(self, name: str, file: str | Path | None = None, **options: Any) -> Any:
        """A chart of these rows, such as ``measured_predicted`` or ``residuals``, which is also written in `file`."""
        return self._question.chart(name, file, options)

    def save(self, path: str | Path, layout: str = "long", digits: int | None = None) -> Path:
        """Write the table. The suffix gives the format: ``csv``, ``parquet``, ``md``, ``tex``, ``html`` or ``json``."""
        return self._whole.save(path, {"what": "predictions", **self._rows, "layout": layout}, digits=digits)

    def text(self) -> str:
        """What a person reads first."""
        return self._question.text()

    def __repr__(self) -> str:
        return self.text()


def _repeated(text: str | None, rows: int) -> np.ndarray:
    return np.full(rows, text, dtype=object)


def _texts(values: list[Any]) -> np.ndarray:
    return np.array(values, dtype=object)


def _label(value: Any) -> str:
    """A class as Core writes it: the number 1.0 is the class ``1``."""
    return str(int(value)) if isinstance(value, (float, np.floating)) and float(value).is_integer() else str(value)


def _stacked(parts: list[dict[str, np.ndarray]], names: Sequence[str]) -> dict[str, np.ndarray]:
    """The lines of these parts under each other."""
    return {name: np.concatenate([part[name] for part in parts]) if parts else np.array([]) for name in names}


def predictions(predicted: Any, sample_ids: Any = None, *, measured: Any = None, probabilities: Any = None, classes: Sequence[Any] | None = None,
                targets: Sequence[str] | None = None, metadata: Mapping[str, Any] | None = None, name: str | None = None, sdk: Sdk | None = None) -> Predictions:
    """Make `Predictions` from the values of another program, to score them, draw them or add them to results.

    Args:
        predicted: One value or one class for each row. Several targets are the columns of a matrix or of a table.
        sample_ids: The names of the samples. A name that comes back is a sample with several scans.
        measured: The measured values, in the same form.
        probabilities: One column for each class.
        classes: The names of these columns. A table has them already.
        targets: The names of the targets, when `predicted` is a matrix.
        metadata: Columns of the samples by name.
        name: The name of the model.
        sdk: The hosts of the operators.

    Example:
        >>> predictions([12.1, 11.4], ["leaf 1", "leaf 2"], measured=[12.4, 11.9], name="my network").score("rmse")
    """
    from ._native import ResultsHandle

    columns: dict[str, Any] = {} if sample_ids is None else {"sample_ids": sample_ids}
    columns |= target_columns("predicted", predicted, targets)
    if measured is not None:
        columns |= target_columns("measured", measured, targets)
    if probabilities is not None:
        names = list(probabilities.columns) if classes is None and hasattr(probabilities, "columns") else classes
        if names is None:
            raise ValueError("Give `classes`, the name of each column of `probabilities`.")
        classes = names
        wrong = f"`probabilities` is a table of numbers with one column for each of the {len(names)} classes."
        try:
            table = np.asarray(probabilities, dtype=float)
        except ValueError as error:
            raise ValueError(wrong) from error
        if table.ndim != 2 or table.shape[1] != len(names):
            raise ValueError(wrong)
        if len(set(map(_label, names))) != len(names):
            raise ValueError("`classes` has one class twice.")
        columns |= {f"probability.{_label(label)}": table[:, at] for at, label in enumerate(names)}
    columns |= {f"metadata.{title}": cells for title, cells in dict(metadata or {}).items()}
    said = given(name=name, classes=None if classes is None else [_label(label) for label in classes])
    return Predictions(Question(ResultsHandle.predictions(write_frame(columns, said)), sdk or Sdk()))
