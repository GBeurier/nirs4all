"""Optuna as the optimiser of a Core search: ``engine: optuna``.

A study proposes the trials. Core fits and scores them, and keeps the folds and the trials.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

STRUCTURE = "structure"


class OptunaStudy:
    """One search. A choice is its place in the list of Core, whatever its type."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        try:
            import optuna
        except ImportError as error:
            raise ImportError("`engine: optuna` needs the package optuna; install it, or write `engine: n4m`") from error
        pruners = {
            "none": optuna.pruners.NopPruner,
            "median": optuna.pruners.MedianPruner,
            "successive_halving": optuna.pruners.SuccessiveHalvingPruner,
            "hyperband": optuna.pruners.HyperbandPruner,
        }
        self._optuna = optuna
        self._structures = options["structures"]
        self._parameters = options["parameters"]
        self._complete = False
        self._trials: dict[int, Any] = {}
        direction, pruner = options["direction"], pruners[options["pruner"]]()
        # The brackets of Hyperband follow the name of the study, which has a random one by default.
        level = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(max(level, optuna.logging.WARNING))
        try:
            self._study = optuna.create_study(study_name="nirs4all", direction=direction, sampler=self._sampler(options["sampler"], options["seed"]), pruner=pruner)
        finally:
            optuna.logging.set_verbosity(level)
        # A complete grid stops the study, which here has no loop of its own.
        self._study.stop = self._stop  # type: ignore[method-assign]
        forced = {}
        for name, value in options["force_params"].items():
            forced |= {f"{name}_{index}": item for index, item in enumerate(value)} if isinstance(value, list) else {name: value}
        if forced:
            self._study.enqueue_trial(forced)

    def _stop(self) -> None:
        self._complete = True

    def _sampler(self, name: str, seed: int | None) -> Any:
        samplers = self._optuna.samplers
        if name == "grid":
            space = {name: range(len(one["labels"])) if one["labels"] else one["grid"] for name, one in self._parameters.items()}
            if self._structures > 1:
                space[STRUCTURE] = range(self._structures)
            return samplers.GridSampler(space, seed=seed)
        return {"tpe": samplers.TPESampler, "random": samplers.RandomSampler, "cmaes": samplers.CmaEsSampler}[name](seed=seed)

    def ask(self, trial: int, name: str | None = None, sampler: str | None = None, seed: int | None = None) -> Any:
        """Open a trial or suggest a value in it. A stopped grid has no next trial."""
        if name is not None:
            return self._suggest(self._trials[trial], name)
        if sampler is not None:
            self._study.sampler = self._sampler(sampler, seed)
            self._complete = False
        if self._complete:
            return None
        asked = self._trials[trial] = self._study.ask()
        return asked.suggest_categorical(STRUCTURE, range(self._structures)) if self._structures > 1 else 0

    def _suggest(self, trial: Any, name: str) -> Any:
        parameter = self._parameters[name]
        values = parameter["values"]
        if parameter["labels"]:
            return trial.suggest_categorical(name, range(len(parameter["labels"])))
        if values["type"] == "sorted_tuple":
            length = values["length"]
            if isinstance(length, list):
                length = trial.suggest_int(f"{name}_length", int(length[1]), int(length[2]))
            values = {**values, "type": values["element_type"]}
            return [self._number(trial, f"{name}_{index}", values) for index in range(length)]
        return self._number(trial, name, values)

    @staticmethod
    def _number(trial: Any, name: str, values: Mapping[str, Any]) -> Any:
        low, high, step, log = values["low"], values["high"], values.get("step"), values["log"]
        if values["type"] == "int":
            return trial.suggest_int(name, int(low), int(high), step=int(step or 1), log=log)
        return trial.suggest_float(name, low, high, step=step, log=log)

    def report(self, trial: int, step: int, score: float) -> bool:
        """Whether the pruner stops the trial after the score of one fold."""
        self._trials[trial].report(score, step)
        return bool(self._trials[trial].should_prune())

    def tell(self, trial: int, state: str, score: float | None = None) -> None:
        states = self._optuna.trial.TrialState
        ended = {"complete": states.COMPLETE, "pruned": states.PRUNED, "fail": states.FAIL}[state]
        self._study.tell(self._trials.pop(trial), score, state=ended)
