"""Data and anchors of the scenarios with a branch by a metadata column.

    python derive_metadata_scenarios.py [<scenarios-dir>]

The expected values use NumPy and scikit-learn only. No nirs4all, DAG-ML or
Methods code runs here. The scatter corrections and the scaler of each group are
written below. Each anchor also stores what a wrong implementation would give,
to show that the scenario tells the difference.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from derive_registry_scenarios import query_of, record, spectra, write
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

PACK = Path(__file__).resolve().parents[1]
# The rows do not show the groups in the order of their names, which hold a space and an accent.
SITES = np.array(["Sète", "Le Mans", "Albi"])
MARGIN = 1e-3


def rmse(errors) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


# ------------------------------------------------------------ steps: (rows to learn from, rows) -> rows


def msc(fit, rows):
    """Remove from each row the line that links it to the mean row of `fit`."""
    slope, offset = np.polyfit(fit.mean(0), rows.T, 1)
    return (rows - offset[:, None]) / slope[:, None]


def snv(_, rows):
    return (rows - rows.mean(1, keepdims=True)) / rows.std(1, keepdims=True)


def scale(fit, rows):
    return (rows - fit.mean(0)) / fit.std(0)


def by_group(steps, sites, shared=False):
    """Each row takes the step of its group, learned from the training rows of the group,
    or from all training rows when the group has none (`shared`: always)."""

    def apply(fit, rows, new, new_sites):
        out = np.full_like(new, np.nan)
        for name in SITES:
            own = rows[sites[rows] == name]
            out[new_sites == name] = steps[name](fit[rows if shared or not len(own) else own], new[new_sites == name])
        assert np.isfinite(out).all(), "a row has no step"
        return out

    return apply


def everywhere(step):
    return lambda fit, rows, new, _: step(fit[rows], new)


# ------------------------------------------------------------ models: (x, y, new x) -> predictions


def pls(x, y, new):
    # NIPALS until it converges, as Methods does.
    return PLSRegression(4, tol=1e-20, max_iter=20000).fit(x, y).predict(new).ravel()


def ridge(x, y, new):
    return Ridge(1.0).fit(x, y).predict(new)


class Case:
    """Declared folds, refit and replay of `features`, then one model."""

    def __init__(self, data, query):
        raw = data["dataset"]
        self.ids, self.query = np.array(raw["sample_ids"]), query
        self.x, self.y = np.array(raw["sources"][0]["array"]["values"]), np.array(raw["y"]["values"])
        self.sites, self.folds = np.array(raw["metadata"]["site"]), np.array(data["fold_ids"], dtype=object)
        self.train = np.flatnonzero(np.array(raw["partitions"]["values"]) == "train")

    def predict(self, features, model, rows, new, new_sites):
        return model(features(self.x, rows, self.x[rows], self.sites[rows]), self.y[rows], features(self.x, rows, new, new_sites))

    def each_site(self, features, model, rows, new, new_sites):
        """One model for each site, fitted on the rows of the site alone."""
        out = np.full(len(new), np.nan)
        for name in np.unique(new_sites):
            own, asked = rows[self.sites[rows] == name], new_sites == name
            if len(own):  # A site without a training row has no model, and its rows no prediction.
                out[asked] = self.predict(features, model, own, new[asked], new_sites[asked])
        return out

    def residual(self, features, rows, new, new_sites):
        """One PLS component, then a ridge on its out-of-fold errors: the halves alternate over
        the names sorted as text, and the steps learn again in each half."""

        def base(x, y, new):
            return PLSRegression(1).fit(x, y).predict(new).ravel()

        rows = rows[np.argsort(self.ids[rows])]
        half, oof = np.arange(len(rows)) % 2, np.empty(len(rows))
        for k in (0, 1):
            held = rows[half == k]
            oof[half == k] = self.predict(features, base, rows[half != k], self.x[held], self.sites[held])
        x, target = features(self.x, rows, self.x[rows], self.sites[rows]), self.y[rows] - oof
        new = features(self.x, rows, new, new_sites)
        return base(x, self.y[rows], new) + ridge(x, target, new)

    def run(self, features, model, by_site=False):
        one = self.each_site if by_site else self.predict
        fit = self.residual if model is None else lambda features, *rest: one(features, model, *rest)
        oof = {}
        for label in sorted(set(self.folds[self.train])):
            rows, held = (self.train[(self.folds[self.train] == label) == side] for side in (False, True))
            oof.update(zip(held, fit(features, rows, self.x[held], self.sites[held]), strict=True))
        values = np.array([oof[i] for i in self.train])
        found = np.isfinite(values)
        new = np.array(self.query["x"]), np.array(self.query["metadata"]["site"])
        return {
            "rmse": rmse((values - self.y[self.train])[found]),
            "oof": dict(zip(self.ids[self.train][found].tolist(), values[found].tolist(), strict=True)),
            "replay": fit(features, self.train, *new).tolist(),
            "final": dict(zip(self.ids.tolist(), fit(features, self.train, self.x, self.sites).tolist(), strict=True)),
        }


def anchor(path, case, features, model, wrong, *, others=(), patch=None, by_site=False):
    """`others` are the candidates that lose, `wrong` the scores that a mistake would give.
    With one model for each site (`by_site`), the anchor holds the final model on every row."""
    result = case.run(features, model, by_site)
    wrong = {name: case.run(*form)["rmse"] for name, form in wrong.items()}
    assert all(abs(result["rmse"] - other) > MARGIN for other in wrong.values()), (path.name, result["rmse"], wrong)
    losers = [case.run(*form)["rmse"] for form in others]
    assert all(other > result["rmse"] + MARGIN for other in losers), (path.name, result["rmse"], losers)
    write(path, {
        "provenance": {
            "kind": "independent-reference",
            "source": "tools/derive_metadata_scenarios.py: steps of each group in NumPy, model of scikit-learn",
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        },
        "selection": {"ranked_scores": sorted([result["rmse"], *losers]), "selected_patch": patch or {}},
        "oof": result["oof"],
        **({"final": result["final"]} if by_site else {}),
        "other_scores": wrong,
        "replay": {"sample_ids": case.query["sample_ids"], "values": result["replay"]},
    }, 1)
    print("   ", result["rmse"], losers, wrong)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    data, anchors = out / "data", out / "anchors"
    x, y, ids, folds, parts = spectra(json.loads((data / "portable_dense_40x28.json").read_text()))
    # Each site has its own instrument: another gain, offset and slope, and another curvature.
    # This seed leaves three rows of each site or more in every fold and in every half of a residual fit.
    kind = np.random.default_rng(2714).permutation(40) % 3
    band = np.linspace(-1, 1, x.shape[1])
    gain, offset = np.array([1.0, 1.6, 0.7])[kind], np.array([0.0, 2.0, -1.0])[kind]
    slope, curve = np.array([0.0, 0.5, -0.8])[kind], np.array([0.0, 0.6, -0.4])[kind]
    x = gain[:, None] * x + offset[:, None] + slope[:, None] * band + curve[:, None] * band**2
    # A float32 holds these values exactly, as the shared spectra `native_spectra_40x28.float32.json`.
    x = x.astype(np.float32).astype(float)
    sites = SITES[kind]
    base = record(x, y, ids, folds, parts, name="sites-40x28")
    base["dataset"]["metadata"] = {"site": sites.tolist()}
    write(data / "native_sites_40x28.json", base)
    # All rows of one site are in one fold: no training row of this fold has the site.
    alone = copy.deepcopy(base)
    alone["fold_ids"] = [None if part == "test" else "b" if site == "Albi" else "ac"[i % 2] for i, (site, part) in enumerate(zip(sites, parts, strict=True))]
    write(data / "native_sites_40x28.one_fold.json", alone)
    # Two training rows, one Test row and one unseen spectrum, out of order. The column `plot` is not read.
    picks = [30, 5, 2]
    unseen = np.float32(0.6 * x[3] + 0.4 * x[np.flatnonzero(kind == kind[3])[-1]]).astype(float).tolist()
    query = query_of(x, ids, picks, unseen)
    query["metadata"] = {"site": [*sites[picks].tolist(), str(sites[3])], "plot": ["p1", "p2", "p3", "p4"]}
    write(data / "native_sites_40x28.query.json", query)
    unknown = copy.deepcopy(query)
    unknown["metadata"]["site"][1] = "Brest"
    write(data / "native_sites_40x28.unknown.query.json", unknown)

    exchanged = sites.copy()
    pair = [int(np.flatnonzero((kind == k) & (np.array(parts) == "train"))[0]) for k in (0, 1)]
    exchanged[pair] = exchanged[pair[::-1]]
    swapped = copy.deepcopy(base)
    swapped["dataset"]["metadata"]["site"] = exchanged.tolist()

    case, one_fold, mistaken = (Case(raw, query) for raw in (base, alone, swapped))
    same = {name: scale for name in SITES}
    each = {"Sète": scale, "Le Mans": msc, "Albi": snv}

    def branch(steps, of=case, **options):
        return by_group(steps, of.sites, **options)

    def errors(steps, model, of=case):
        found = {"steps_learn_from_all_rows": (branch(steps, of, shared=True), model), "no_step": (lambda _, __, new, ___: new, model)}
        return found

    for name, steps, model, of in (
        ("native.branch.by_metadata", same, pls, case),
        ("native.branch.by_metadata.named", each, pls, case),
        ("native.branch.by_metadata.absent_in_fold", same, pls, one_fold),
        ("native.residual.by_metadata", same, None, case),
    ):
        anchor(anchors / f"{name}.json", of, branch(steps, of), model, errors(steps, model, of))
    anchor(anchors / "native.branch.by_metadata.candidates.json", case, branch(same), ridge,
           errors(same, ridge), others=[(everywhere(snv), ridge)])
    for name, of in (("native.models.by_metadata", case), ("native.models.by_metadata.absent_in_fold", one_fold)):
        wrong = {
            "steps_learn_from_all_rows": (lambda _, rows, new, __: scale(case.x[case.train], new), ridge, True),
            "one_model_for_all_rows": (branch(same, of), ridge),
            "no_step": (lambda _, __, new, ___: new, ridge, True),
        }
        anchor(anchors / f"{name}.json", of, everywhere(scale), ridge, wrong, by_site=True)
    # Two models in the list of a group are two pipelines. The second one reads the raw and the
    # scaled columns side by side, and the scaler learns from the rows of the site.
    views = everywhere(lambda fit, new: np.hstack([new, scale(fit, new)]))
    wrong = {
        "steps_learn_from_all_rows": (lambda _, rows, new, __: np.hstack([new, scale(case.x[case.train], new)]), ridge, True),
        "one_model_for_all_rows": (views, ridge),
    }
    alone = everywhere(lambda _, new: new)
    anchor(anchors / "native.models.by_metadata.lists.json", case, views, ridge, wrong, others=[(alone, ridge, True)], by_site=True)
    # The negative control: two rows with the label of the other must move the score.
    for features, model, by_site in ((lambda of: branch(same, of), pls, False), (lambda _: everywhere(scale), ridge, True)):
        moved = mistaken.run(features(mistaken), model, by_site)["rmse"]
        assert abs(moved - case.run(features(case), model, by_site)["rmse"]) > MARGIN, moved
        print("    two labels exchanged:", moved)


if __name__ == "__main__":
    main()
