"""Compare the defaults of n4m 1.10.0 with the present ones, and with the table that reads the archives of 1.10.0.

    python scripts/ci/check_published_defaults.py <python of an environment with nirs4all 1.10.0>

Run it after each change of a default in n4m. It lists what ``DEFAULTS_1_10`` in
``nirs4all/pipeline/config/stored_recipes.py`` lacks, and ends with status 1 if there is something.
It reads signatures. A class that changed without a change of its signature needs a comparison of
results: ``operators=None`` of ``AOMPLSRegressor`` meant another bank, and ``SparsePLSDAClassifier``
has no option for its new discriminant. It does not see the defaults of nirs4all itself, such as
``eval_mode`` of ``finetune_params``: ``write_defaults`` writes that one.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import pkgutil
import subprocess
import sys
import warnings
from typing import Any

#: Changed or new options with which the present default still gives the results of 1.10.0.
SAME_RESULTS = {
    ("pls4all.sklearn._method_result_regressors.MBPLSRegression", "scale_y"),  # 1.10.0 ignored it.
    ("n4m.roles.MBPLS", "scale_y"),
    ("n4m.roles.MBPLSStandardizedSIMPLS", "scale_y"),
    ("n4m.roles.CPPLS", "preset"),
    ("n4m.roles.RobustPLS", "centring"),  # The preset of the table decides it.
}


def signatures() -> dict[str, dict[str, Any]]:
    """The defaults of every public class of n4m and pls4all, as JSON values."""
    found: dict[str, dict[str, Any]] = {}
    for package in ("n4m", "pls4all"):
        for info in pkgutil.walk_packages(importlib.import_module(package).__path__, f"{package}."):
            for item in vars(importlib.import_module(info.name)).values():
                if inspect.isclass(item) and item.__module__.startswith(("n4m", "pls4all")) and not item.__name__.startswith(("_", "LP_")):
                    parameters = inspect.signature(item.__init__).parameters.values()
                    found[f"{item.__module__}.{item.__qualname__}"] = {
                        each.name: "required" if each.default is each.empty else each.default
                        for each in parameters if each.name != "self" and each.kind not in (each.VAR_KEYWORD, each.VAR_POSITIONAL)
                    }
    listed: dict[str, dict[str, Any]] = json.loads(json.dumps(found, default=repr))
    return listed


def missing_defaults(published_python: str) -> list[str]:
    """What the table lacks to read the archives of 1.10.0."""
    from nirs4all.pipeline.config.stored_recipes import DEFAULTS_1_10, REMOVED

    clean = {key: value for key, value in os.environ.items() if key != "PYTHONPATH" and not key.startswith(("N4M_", "NIRS4ALL_"))}
    listed = subprocess.run([published_python, "-W", "ignore", __file__, "--list"], env=clean, capture_output=True, text=True, check=True)
    published, present, problems = json.loads(listed.stdout.splitlines()[-1]), signatures(), []
    for name, old in published.items():
        if name not in present:
            problems.append(f"{name}: the class no longer exists")
            continue
        new, table = present[name], DEFAULTS_1_10.get(name, {})
        problems += [f"{name}: {key} no longer exists" for key in old if key not in new and key not in REMOVED]
        problems += [f"{name}: {key} is new, with the default {new[key]!r}" for key in new if key not in old and key not in table and (name, key) not in SAME_RESULTS]
        problems += [f"{name}: the default of {key} was {old[key]!r} and is {new[key]!r}; the table has {table.get(key)!r}"
                     for key in old if key in new and (name, key) not in SAME_RESULTS
                     and table.get(key, new[key]) != old[key] and (key not in table or old[key] is not None)]
    return problems


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1:] == ["--list"]:
        print(json.dumps(signatures()))
    else:
        problems = missing_defaults(sys.argv[1])
        print("\n".join(problems) or "The table holds every changed default.")
        sys.exit(bool(problems))
