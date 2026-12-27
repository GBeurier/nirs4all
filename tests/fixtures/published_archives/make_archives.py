"""Write the archives of this folder with a published nirs4all. The data are synthetic.

    python make_archives.py <folder>            one archive per recipe of DAG that has none
    python make_archives.py <folder> retrain    a model retrained with mode="transfer"
    python make_archives.py <folder> defaults   models of n4m whose defaults changed later, and their full retrain
    python make_archives.py <folder> sources    stacks and multimodal models on named sources
    python make_archives.py <folder> native     the two profiles of engine="native", whose models Core reads
    python make_archives.py <folder> examples   the multimodal examples U07 and U24 (Torch); run it in the
                                                folder of the examples of that version

Run it in an environment that has nirs4all 1.10, never with the checkout. The script
stores what the exporting version itself predicts in ``<folder>/<version>/expected.npz``.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from n4m.roles import MBPLS, IntegerKBinsDiscretizer
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import MetaModel, ResidualModel

try:
    from nirs4all.operators.transforms import StandardNormalVariate
except ImportError:  # 1.11 has no such class; the tests import this file for the names and the data only.
    from n4m.roles import SNV as StandardNormalVariate

ROWS, TRAIN, NEW, WIDTH = 36, 30, 7, 10


def spectra(seed: int, rows: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 2 + np.sin(np.linspace(0, 4, WIDTH)) * rng.uniform(0.7, 1.3, (rows, 1)) + rng.normal(scale=0.1, size=(rows, WIDTH))


def wide_spectra(seed: int) -> np.ndarray:
    """Spectra for the operators of AOM, whose largest window is 11. More than two components are useful."""
    rng = np.random.default_rng(seed)
    peaks = np.exp(-((np.arange(30) - np.array([[5], [12], [20], [26]])) ** 2) / 18)
    return 2 + rng.uniform(0, 1, (ROWS, 4)) @ peaks + rng.uniform(-0.2, 0.2, (ROWS, 1)) + rng.normal(scale=0.02, size=(ROWS, 30))


def dataset(target: str = "number", sources: int = 1, sites: bool = False, widths: tuple[int, ...] = ()) -> SpectroDataset:
    blocks = [spectra(seed, ROWS) for seed in range(sources)]
    y = 5 + 3 * blocks[0][:, 2] - 2 * blocks[0][:, 7]
    if target == "two":
        y = np.column_stack([y, 1 - y / 2 + blocks[0][:, 4]])
    elif target == "two classes":
        y = (np.argsort(np.argsort(y))[:, None] * [3, 2] // ROWS).astype(float)
    elif target != "number":
        names = np.array(["dry", "wet"] if target == "binary" else ["high", "low", "medium"], dtype=object)
        y = names[np.argsort(np.argsort(y)) * len(names) // ROWS]
    blocks = [block[:, :width] for block, width in zip(blocks, widths)] or blocks
    data = SpectroDataset("published")
    # 1.10.0 exports a mean of branches only when the dataset has test rows.
    for part, rows in (("train", slice(0, TRAIN)), ("test", slice(TRAIN, None))):
        data.add_samples([block[rows] for block in blocks] if sources > 1 else blocks[0][rows], {"partition": part})
    data.add_targets(y if y.ndim == 2 else y.reshape(-1, 1))
    if sites:
        data.add_metadata(np.array(["A", "B"], dtype=object)[np.arange(ROWS) % 2].reshape(-1, 1), headers=["site"])
    return data


def meta(**options):  # noqa: ANN003, ANN201
    return {"model": MetaModel(model=LogisticRegression(), **options)}


FOLDS, CLASS_FOLDS = KFold(3), StratifiedKFold(3)
RETRAIN_DATA = (spectra(3, ROWS) - 1, spectra(3, ROWS)[:, 5])
WIDE_RETRAIN_DATA = (wide_spectra(1), wide_spectra(1)[:, [5, 20]] @ [3, -2])
TWO = {"branch": {"a": [StandardNormalVariate(), PLSRegression(2)], "b": [StandardScaler(), Ridge()]}}
SOURCES = {"branch": {"by_source": True, "steps": [StandardNormalVariate(), PLSRegression(2)]}}
OWN_STEPS = {"source_2": [StandardScaler()], "source_0": [StandardNormalVariate()], "source_1": [StandardScaler(), StandardNormalVariate()]}
THREE = {"sources": 3, "widths": (7, 5, 6)}
SITES = {"branch": {"by_metadata": "site", "steps": [StandardScaler(), Ridge()]}}
DAG = {
    "preprocessing": ([StandardNormalVariate(), StandardScaler(), FOLDS, PLSRegression(2)], {}),
    "scaled_target": ([{"y_processing": StandardScaler()}, FOLDS, PLSRegression(2)], {}),
    "two_targets": ([FOLDS, PLSRegression(2)], {"target": "two"}),
    "text_labels": ([StandardScaler(), CLASS_FOLDS, LogisticRegression()], {"target": "three"}),
    "mean_branches": ([FOLDS, TWO, {"merge": "mean"}], {}),
    "mean_branches_two_targets": ([FOLDS, TWO, {"merge": "mean"}], {"target": "two"}),
    "mean_sources": ([FOLDS, SOURCES, {"merge": "mean"}], {"sources": 2}),
    "joined_sources": ([FOLDS, {"branch": {"by_source": True, "steps": OWN_STEPS}}, {"merge": "concat"}, Ridge()], THREE),
    "joined_sources_same_steps": ([FOLDS, {"branch": {"by_source": True, "steps": [StandardNormalVariate()]}}, {"merge": "concat"}, Ridge()], THREE),
    "blocks_of_sources": ([StandardScaler(), FOLDS, {"model": MBPLS(n_components=2)}], THREE),
    "branches_without_merge": ([FOLDS, TWO], {}),
    "stacked_branches": ([FOLDS, TWO, {"merge": "predictions"}, Ridge()], {}),
    "weighted_mean_in_a_stack": ([FOLDS, {"branch": [[Ridge(), Ridge(9.0)], [PLSRegression(2)]]}, {"merge": {"predictions": [{"branch": 0, "aggregate": "weighted_mean", "metric": "rmse"}, {"branch": 1, "select": "best"}]}}, Ridge()], {}),
    "features_and_predictions": ([FOLDS, TWO, {"merge": "all"}, Ridge()], {}),
    "stacked_probabilities_two_classes": ([CLASS_FOLDS, KNeighborsClassifier(3), LogisticRegression(), meta(use_proba=True)], {"target": "binary"}),
    "stacked_probabilities_three_classes": ([CLASS_FOLDS, KNeighborsClassifier(3), LogisticRegression(), meta(use_proba=True)], {"target": "three"}),
    "learned_target_bins": ([{"y_processing": KBinsDiscretizer(3, encode="ordinal", strategy="uniform")}, FOLDS, LogisticRegression(C=1000)], {}),
    "native_target_bins": ([{"y_processing": IntegerKBinsDiscretizer(n_bins=3, strategy="uniform", return_centers=True)}, FOLDS, LogisticRegression(C=1000)], {}),
    "residual_after_features_and_predictions": ([FOLDS, TWO, {"merge": "all"}, {"model": ResidualModel(Ridge(), PLSRegression(2))}], {}),
    "three_and_two_classes": ([KNeighborsClassifier(3)], {"target": "two classes"}),
    "model_per_site": ([FOLDS, SITES, {"merge": "concat"}], {"sites": True}),
}


MEASURED = np.array([7.0, 8.6, np.nan, 8.7, 9.4, 9.5, 12.0])


def example_exports(folder: Path, expected: dict) -> None:
    """Early fusion of four modalities, and a Torch stack chosen by structural tuning."""
    sys.path[:0] = ["user/02_data_handling", "user/04_models"]
    import U07_multimodal
    import U24_structural_hpo_torch

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        tuning = {**U24_structural_hpo_torch.make_tuning(Path(root) / "study", fusion="late"), "n_trials": 1}
        runs = {
            "multimodal_early_fusion": (U07_multimodal.make_pipeline(), U07_multimodal.make_cohort(), {}, U07_multimodal.make_cohort(29, prediction=True)),
            "torch_late_fusion": (
                U24_structural_hpo_torch.make_pipeline("late"),
                U24_structural_hpo_torch.make_dataset(),
                {"tuning": tuning, "cpu_threads": 1, "gpu_devices": []},
                U24_structural_hpo_torch.make_dataset(29, prediction=True),
            ),
        }
        for name, (steps, data, options, rows) in runs.items():
            archive = folder / f"{name}.n4a"
            result = nirs4all.run(steps, data, workspace_path=Path(root) / name, random_state=17, verbose=0, save_charts=False, **options)
            result.export(archive)
            expected[f"{name}/y_pred"] = np.asarray(nirs4all.predict(archive, rows).y_pred)


def retrain_exports(folder: Path, expected: dict) -> None:
    """A model transferred to a second dataset, and what 1.10.0 predicts after a full retrain on a third one.

    Make the archives of DAG first: ``branches_without_merge`` is retrained too.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        rows, x = new_rows({}), spectra(0, ROWS)
        first = nirs4all.run([StandardScaler(), FOLDS, Ridge()], (x, x[:, 0]), workspace_path=root, verbose=0, save_charts=False)
        source = first.export(Path(root) / "first.n4a")
        nirs4all.retrain(source, (x + 4, x[:, 1]), mode="transfer", verbose=0, save_charts=False).export(folder / "transferred.n4a")
        again = nirs4all.retrain(folder / "transferred.n4a", RETRAIN_DATA, verbose=0, save_charts=False).export(Path(root) / "again.n4a")
        expected["transferred/y_pred"] = np.asarray(nirs4all.predict(folder / "transferred.n4a", rows).y_pred)
        expected["transferred/retrained"] = np.asarray(nirs4all.predict(again, rows).y_pred)
        again = nirs4all.retrain(folder / "branches_without_merge.n4a", RETRAIN_DATA, verbose=0, save_charts=False).export(Path(root) / "branch.n4a")
        expected["branches_without_merge/retrained"] = np.asarray(nirs4all.predict(again, rows).y_pred)


def tuned_pls(**options):  # noqa: ANN003, ANN201
    return {"model": PLSRegression(), "finetune_params": {"n_trials": 2, "sampler": "grid", "model_params": {"n_components": [9, 12]}, **options}}


def changed_defaults() -> dict:
    """Recipes of n4m classes whose defaults changed after 1.10.0. The archives name the classes only.

    The archive of a sweep holds the fitted model without a recipe. ``tuned_branches`` holds a
    search that a retrain runs again: 1.10.0 ranked its trials by their best fold.
    """
    from n4m import roles
    from n4m.model_selection.aom_search import AOMPLSRegressor

    return {
        "aom_regressor": [FOLDS, AOMPLSRegressor()],
        "aom_role": [FOLDS, {"model": roles.AOMPLS(scale_x=False)}],  # The option had no effect and left n4m.
        "bipls": [roles.BiPLS(n_intervals=5), FOLDS, {"model": roles.PLSRegression()}],
        "sweep_aom": [FOLDS, {"model": AOMPLSRegressor(), "cv": {"_range_": [3, 4]}}],
        "sweep_robust": [FOLDS, {"model": roles.RobustPLS(), "n_components": {"_range_": [2, 3]}}],
        "sweep_cppls": [FOLDS, {"model": roles.CPPLS(), "n_components": {"_range_": [2, 3]}}],
        "tuned_branches": [FOLDS, {"branch": {"tuned": [tuned_pls()], "weak": [PLSRegression(1)]}}],
    }


def defaults_exports(folder: Path, expected: dict) -> None:
    """Archives of ``changed_defaults``, with what 1.10.0 predicts after a full retrain on other data."""
    data = (wide_spectra(0), wide_spectra(0)[:, [5, 20]] @ [3, -2])
    for name, steps in changed_defaults().items():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            nirs4all.run(steps, data, workspace_path=root, verbose=0, save_charts=False).export(folder / f"{name}.n4a")
            with nirs4all.retrain(folder / f"{name}.n4a", WIDE_RETRAIN_DATA, verbose=0, save_charts=False) as result:
                expected[f"{name}/rmsecv"] = np.asarray(result.cv_best_score)
                again = result.export(Path(root) / "again.n4a")
            expected[f"{name}/retrained"] = np.asarray(nirs4all.predict(again, wide_spectra(2)[:NEW]).y_pred)


def named_sources(train: bool, *, target: str = "number", missing: bool = False) -> MultimodalDataset:
    """A table, a wider table and a series of 36 samples. Samples 1, 5 and 9 can lack the second table. Without `train`, the first 12 as new rows."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(ROWS, 5))
    y = x[:, 0] + x[:, 3] + rng.normal(scale=0.4, size=ROWS)
    series = rng.normal(size=(ROWS, 2, 3)) + y[:, None, None]
    rows = np.arange(ROWS if train else 12)
    targets = {"number": y, "two": np.column_stack([y, 1 - y / 2]), "classes": np.array(["low", "mid", "top"], dtype=object)[np.argsort(np.argsort(y)) * 3 // ROWS]}
    sources = {}
    for name, values, kind in (("z", x[:, :2], "tabular_numeric"), ("a", x[:, 2:], "tabular_numeric"), ("t", series, "series_mv")):
        kept = [row for row in rows if not (missing and name == "a" and row in (1, 5, 9))]
        sources[name] = TensorSource(values[kept], [f"n{row}" for row in kept], representation_id=kind)
    return MultimodalDataset(
        sources, sample_ids=[f"n{row}" for row in rows], y=targets[target] if train else None, target_names=("p", "q") if target == "two" else None,
        task_type="classification" if target == "classes" else "regression", source_alignment="left" if missing else "strict",
        partitions=["predict" if not train else "train" if row < TRAIN else "test" for row in rows],
    )


#: The archives on named sources, with the options of their data.
SOURCE_STACKS = {
    "stacked_sources": {}, "stacked_sources_missing_rows": {"target": "classes", "missing": True}, "stacked_sources_per_target": {"target": "two"},
    "joined_named_sources": {}, "multimodal_missing_rows": {"missing": True}, "multimodal_per_target": {"target": "two"}, "multimodal_classifier": {"target": "classes"},
}


def source_exports(folder: Path, expected: dict) -> None:
    from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor, TensorPCA

    def stack(model, **options):  # noqa: ANN001, ANN003, ANN202
        body = {"z": [StandardScaler(), {"model": model}], "a": [{"model": model}], "t": [TensorPCA(2), {"model": model}]}
        return [{"branch": {"by_source": True, "steps": body, **options}}, {"merge": "predictions"}, {"model": model}]

    encoders = {"z": StandardScaler(), "a": None, "t": TensorPCA(2)}
    recipes = {
        "stacked_sources": [FOLDS, *stack(Ridge())],
        "stacked_sources_missing_rows": [CLASS_FOLDS, *stack(LogisticRegression(), missing_source_policy="zero_with_indicator")],
        "stacked_sources_per_target": [FOLDS, *stack(Ridge(), target_policy="per_target")],
        "joined_named_sources": [FOLDS, {"branch": {"by_source": True, "steps": {"z": [StandardScaler()], "a": [StandardScaler()], "t": [TensorPCA(2)]}}}, {"merge": "concat"}, Ridge()],
        "multimodal_missing_rows": [FOLDS, {"model": MultimodalRegressor(encoders, MBPLS(n_components=2), fusion="intermediate", source_weights={"a": 2.0}, missing_source_policy="zero_with_indicator")}],
        "multimodal_per_target": [FOLDS, {"model": MultimodalRegressor(encoders, Ridge(), target_policy="per_target")}],
        "multimodal_classifier": [CLASS_FOLDS, {"model": MultimodalClassifier(encoders, LogisticRegression())}],
    }
    for name, steps in recipes.items():
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            nirs4all.run(steps, named_sources(True, **SOURCE_STACKS[name]), workspace_path=root, random_state=1, verbose=0, save_charts=False).export(folder / f"{name}.n4a")
        values = np.asarray(nirs4all.predict(folder / f"{name}.n4a", named_sources(False, **SOURCE_STACKS[name])).y_pred)
        expected[f"{name}/y_pred"] = values.astype(str) if values.dtype == object else values


def record(rows: np.ndarray, y: np.ndarray | None, partition: str) -> dict:
    """The rows as the record that the canonical profile reads."""
    names = [f"{partition}{at}" for at in range(len(rows))]
    source = {"name": "spectra", "sample_ids": names, "representation_id": "signal_1d", "axes": ["sample", "wavelength"], "feature_names": None, "axis_units": {}, "axis_coordinates": {},
              "array": {"dtype": "float64", "shape": list(rows.shape), "values": rows.tolist()}}
    data = {"schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "d", "sample_ids": names, "sources": [source], "groups": None,
            "y": None if y is None else {"dtype": "float64", "shape": [len(y), 1], "values": y.reshape(-1, 1).tolist()}, "target_names": [] if y is None else ["protein"],
            "partitions": {"dtype": f"<U{len(partition)}", "shape": [len(rows)], "values": [partition] * len(rows)}}
    folds = [None if y is None else f"fold:{at % 3}" for at in range(len(rows))]
    return {"schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": names, "fold_ids": folds, "dataset": data}


def native_exports(folder: Path, expected: dict) -> None:
    x = spectra(0, TRAIN)
    y, rows = 5 + 3 * x[:, 2] - 2 * x[:, 7], spectra(50, NEW)
    names = [f"s{at}" for at in range(TRAIN)]
    steps = [KFold(3), {"model": PLSRegression(2)}]
    nirs4all.run(steps, {"X": x, "y": y, "sample_ids": names}, engine="native", verbose=0).export(folder / "native_engine.n4a")
    expected["native_engine/y_pred"] = nirs4all.predict(folder / "native_engine.n4a", {"X": rows, "sample_ids": names[:NEW]}).y_pred
    recipe = {"steps": [{"method_id": "models.regularized.robust_pls", "params": {}, "role": "regressor"}], "candidates": [{"n_components": 2}, {"n_components": 1}]}
    canonical = {"engine": "native", "native_profile": "nirs4all.n4a.container.v1", "source_id": "spectra", "verbose": 0}
    nirs4all.run(recipe, json.dumps(record(x, y, "train")).encode(), **canonical).export(folder / "canonical.n4a")
    new = {"record": json.dumps(record(rows, None, "predict")).encode(), "partition": "predict"}
    expected["canonical/y_pred"] = nirs4all.predict(folder / "canonical.n4a", new, engine="native").y_pred


def new_rows(options: dict) -> dict | np.ndarray:
    """Unseen rows. No target."""
    blocks = [spectra(50 + seed, NEW) for seed in range(options.get("sources", 1))]
    blocks = [block[:, :width] for block, width in zip(blocks, options.get("widths", ()))] or blocks
    if options.get("sites"):
        return {"X": blocks[0], "metadata": {"site": np.array(["A", "B", "A", "A", "B", "B", "A"], dtype=object)}}
    return {"X": blocks} if len(blocks) > 1 else blocks[0]


def main(folder: Path, mode: str) -> None:
    folder = folder / nirs4all.__version__
    folder.mkdir(parents=True, exist_ok=True)
    known = folder / "expected.npz"
    expected = dict(np.load(known)) if known.exists() else {}
    if mode == "examples":
        example_exports(folder, expected)
    if mode == "retrain":
        retrain_exports(folder, expected)
    if mode == "sources":
        source_exports(folder, expected)
    if mode == "native":
        native_exports(folder, expected)
    if mode == "defaults":
        defaults_exports(folder, expected)
    for name, (steps, options) in (DAG if mode == "dag" else {}).items():
        archive, rows = folder / f"{name}.n4a", new_rows(options)
        if archive.exists():
            continue
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workspace:
            nirs4all.run(steps, dataset(**options), workspace_path=workspace, verbose=0, save_charts=False).export(archive)
        result = nirs4all.predict(archive, rows)
        if "target_bins" in name:
            expected[f"{name}/scoring"] = result.scoring_targets(MEASURED)["values"]
        values = result.y_pred
        expected[f"{name}/y_pred"] = np.asarray(values).astype(str) if np.asarray(values).dtype == object else np.asarray(values)
    np.savez_compressed(known, **expected)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "dag")
