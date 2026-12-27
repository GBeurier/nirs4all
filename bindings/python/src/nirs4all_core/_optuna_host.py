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
        self._options = options
        self._parameters = {one["name"]: one for one in options["parameters"]}
        self._phase = 0
        self._complete = False
        self._trials: dict[int, Any] = {}
        direction, pruner = options["direction"], pruners[options["pruner"]]()
        # The brackets of Hyperband follow the name of the study, which has a random one by default.
        level = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(max(level, optuna.logging.WARNING))
        try:
            self._study = optuna.create_study(study_name="nirs4all", direction=direction, sampler=self._sampler(options["sampler"], 0), pruner=pruner)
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

    def _sampler(self, name: str, phase: int) -> Any:
        """Another seed for each phase: with the same one, a phase repeats the first values of the one before."""
        samplers, seed = self._optuna.samplers, self._options["seed"] + phase
        if name == "grid":
            space = {name: range(len(one["labels"])) if one["labels"] else one["grid"] for name, one in self._parameters.items()}
            structures = self._options["structures"]
            space |= {STRUCTURE: range(len(structures))} if len(structures) > 1 else {}
            return samplers.GridSampler(space, seed=seed)
        return {"tpe": samplers.TPESampler, "random": samplers.RandomSampler, "cmaes": samplers.CmaEsSampler}[name](seed=seed)

    def ask(self, trial: int, phase: int | None) -> dict[str, Any] | None:
        """The place of the structure and the values of its parameters, or None when the grid is complete."""
        phases, at = self._options["phases"], max(phase or 0, self._phase)
        if self._complete and at == self._phase:  # The trials that a complete grid leaves go to the next phase.
            at += 1
            if at >= len(phases):
                return None
        if at != self._phase:
            self._phase, self._complete = at, False
            self._study.sampler = self._sampler(phases[at], at)
        asked = self._trials[trial] = self._study.ask()
        structures, structure = self._options["structures"], 0
        if len(structures) > 1:
            structure = asked.suggest_categorical(STRUCTURE, range(len(structures)))
        found: dict[str, Any] = {}
        for name in structures[structure]["parameters"]:
            self._suggest(asked, name, structures[structure]["parameters"], found)
        return {STRUCTURE: structure, "params": {name: value for name, value in found.items() if value is not None}}

    def _suggest(self, trial: Any, name: str, names: list[str], found: dict[str, Any]) -> Any:
        """The value of one parameter, None when its condition is not met."""
        if name in found or name not in names:
            return found.get(name)
        parameter = self._parameters[name]
        if parameter["condition"] is not None:
            parent, labels = parameter["condition"]
            chosen = self._suggest(trial, parent, names, found)
            if chosen is None or self._parameters[parent]["labels"][chosen] not in labels:
                found[name] = None
                return None
        values = parameter["values"]
        if parameter["labels"]:
            found[name] = trial.suggest_categorical(name, range(len(parameter["labels"])))
        elif values["type"] == "sorted_tuple":
            length = values["length"]
            if isinstance(length, list):
                length = trial.suggest_int(f"{name}_length", int(length[1]), int(length[2]))
            values = {**values, "type": values["element_type"]}
            found[name] = sorted(self._number(trial, f"{name}_{index}", values) for index in range(length))
        else:
            found[name] = self._number(trial, name, values)
        return found[name]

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
