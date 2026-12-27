"""Options for several runs, or one recipe with its last model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Unpack

from nirs4all_core import FittedModel, NativePipeline, RunResult

from nirs4all import archive_1_10

from .core_model import core_model
from .predict import predict
from .results import PredictResult
from .retrain import retrain
from .run import Data, Recipe, RunOptions, run


class SessionClosedError(RuntimeError):
    """The session was used after `close`."""


class Session:
    """Options that several runs share, or one recipe that is trained, used and saved.

    Args:
        pipeline: The recipe of the session. Leave it out to share options only.
        name: The name of the recipe, in the results.
        **options: The options of :func:`nirs4all.run`, for each run of the session.

    Attributes:
        pipeline: The recipe.
        name: Its name.
        options: The options of each run.
        model: The last trained model: the result of the last run or training, or the model of a file.

    Example:
        >>> with nirs4all.session(random_state=1, save_artifacts=False) as shared:
        ...     first = nirs4all.run(recipe_1, data, session=shared)
        ...     second = nirs4all.run(recipe_2, data, session=shared)

        >>> session = nirs4all.Session(pipeline=recipe, name="protein")
        >>> session.run("sample_data/regression.yaml")
        >>> session.predict(X_new)
        >>> session.save("protein.n4a")
    """

    def __init__(self, pipeline: Recipe | None = None, name: str = "", **options: Unpack[RunOptions]) -> None:
        self.pipeline, self.name, self.options = pipeline, name, options
        self.model: RunResult | NativePipeline | FittedModel | archive_1_10.Archive | None = None
        self._closed = False

    @property
    def is_trained(self) -> bool:
        """Whether the session has a model."""
        return self.model is not None

    def run(self, dataset: Data | list[Data], **options: Unpack[RunOptions]) -> RunResult:
        """Train the recipe of the session. A failed run keeps the previous model."""
        self.check_open()
        if self.pipeline is None:
            raise ValueError("This session has no recipe: give one to `nirs4all.Session(pipeline=...)`, or call `nirs4all.run(recipe, dataset, session=session)`.")
        result = run(self.pipeline, dataset, name=self.name, session=self, **options)
        self.model = result
        return result

    def predict(self, data: Any, **options: Any) -> PredictResult:
        """Predict new rows with the last model, as :func:`nirs4all.predict`."""
        return predict(self._trained(), data, **options)

    def retrain(self, data: Any, **options: Any) -> RunResult | FittedModel:
        """Train the last model again, as :func:`nirs4all.retrain`. The session keeps the new model."""
        self.model = made = retrain(self._trained(), data, **options)
        return made

    def save(self, path: str | Path) -> Path:
        """Write the last model to a `.n4a` file."""
        return Path(self._trained().export(path))

    def check_open(self) -> None:
        """Raise :class:`SessionClosedError` after :meth:`close`."""
        if self._closed:
            raise SessionClosedError("This session is closed. Make a new one, or open a file with `nirs4all.load_session`.")

    def _trained(self) -> Any:
        self.check_open()
        if self.model is None:
            raise ValueError("This session has no model yet: call `session.run(dataset)`, or open a file with `nirs4all.load_session`.")
        return self.model

    def close(self) -> None:
        """Forget the last model. The session cannot be used again."""
        self.model, self._closed = None, True

    def __enter__(self) -> Session:
        self.check_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Session(name={self.name!r}, trained={self.is_trained})"


def session(pipeline: Recipe | None = None, name: str = "", **options: Unpack[RunOptions]) -> Session:
    """Make a :class:`Session`, for a ``with`` statement."""
    return Session(pipeline, name, **options)


def load_session(path: str | Path) -> Session:
    """Open the ``.n4a`` file of a model as a session that predicts and trains again. A file of nirs4all 1.10 only predicts.

    A file with Python operators loads their fitted objects, which can run code: open only a file that you trust.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"There is no model file `{path}`.")
    opened = Session(name=Path(path).stem)
    opened.model = core_model(path) or archive_1_10.open_archive(path)
    if opened.model is None:
        raise ValueError(f"`{path}` is not a model that nirs4all 1.10 or later wrote.")
    return opened
