"""Write the archives of this folder with a published nirs4all. The data are synthetic.

    python make_archives.py <folder>            1.7 or later: one archive per recipe of DAG
    python make_archives.py <folder> former     1.6.1 only: the former engine, last model step
    python make_archives.py <folder> removed    1.6.1 only: an operator that later versions do not have
    python make_archives.py <folder> retrain    a model retrained with mode="transfer"
    python make_archives.py <folder> defaults   models of n4m whose defaults changed later, and their full retrain
    python make_archives.py <folder> examples   the multimodal examples U07 and U24 (Torch); run it in the
                                                folder of the examples of that version

Run it in an environment that has the published version, never with the checkout. The script
stores what the exporting version itself predicts in ``<folder>/<version>/expected.npz``.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from n4m.roles import IntegerKBinsDiscretizer
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import MetaModel, ResidualModel
from nirs4all.pipeline.bundle import BundleLoader
from nirs4all.sklearn.classifier import NIRSPipelineClassifier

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


def dataset(target: str = "number", sources: int = 1, sites: bool = False) -> SpectroDataset:
    blocks = [spectra(seed, ROWS) for seed in range(sources)]
    y = 5 + 3 * blocks[0][:, 2] - 2 * blocks[0][:, 7]
    if target == "two":
        y = np.column_stack([y, 1 - y / 2 + blocks[0][:, 4]])
    elif target != "number":
        names = np.array(["dry", "wet"] if target == "binary" else ["high", "low", "medium"], dtype=object)
        y = names[np.argsort(np.argsort(y)) * len(names) // ROWS]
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
SITES = {"branch": {"by_metadata": "site", "steps": [StandardScaler(), Ridge()]}}
DAG = {
    "preprocessing": ([StandardNormalVariate(), StandardScaler(), FOLDS, PLSRegression(2)], {}),
    "scaled_target": ([{"y_processing": StandardScaler()}, FOLDS, PLSRegression(2)], {}),
    "two_targets": ([FOLDS, PLSRegression(2)], {"target": "two"}),
    "text_labels": ([StandardScaler(), CLASS_FOLDS, LogisticRegression()], {"target": "three"}),
    "mean_branches": ([FOLDS, TWO, {"merge": "mean"}], {}),
    "mean_branches_two_targets": ([FOLDS, TWO, {"merge": "mean"}], {"target": "two"}),
    "mean_sources": ([FOLDS, SOURCES, {"merge": "mean"}], {"sources": 2}),
    "branches_without_merge": ([FOLDS, TWO], {}),
    "stacked_branches": ([FOLDS, TWO, {"merge": "predictions"}, Ridge()], {}),
    "features_and_predictions": ([FOLDS, TWO, {"merge": "all"}, Ridge()], {}),
    "stacked_probabilities_two_classes": ([CLASS_FOLDS, KNeighborsClassifier(3), LogisticRegression(), meta(use_proba=True)], {"target": "binary"}),
    "stacked_probabilities_three_classes": ([CLASS_FOLDS, KNeighborsClassifier(3), LogisticRegression(), meta(use_proba=True)], {"target": "three"}),
    "learned_target_bins": ([{"y_processing": KBinsDiscretizer(3, encode="ordinal", strategy="uniform")}, FOLDS, LogisticRegression(C=1000)], {}),
    "native_target_bins": ([{"y_processing": IntegerKBinsDiscretizer(n_bins=3, strategy="uniform", return_centers=True)}, FOLDS, LogisticRegression(C=1000)], {}),
    "residual_after_features_and_predictions": ([FOLDS, TWO, {"merge": "all"}, {"model": ResidualModel(Ridge(), PLSRegression(2))}], {}),
    "model_per_site": ([FOLDS, SITES, {"merge": "concat"}], {"sites": True}),
}
FORMER = {
    "former_single_model": ([FOLDS, PLSRegression(2)], {}),
    "former_stacked_probabilities_two_classes": ([CLASS_FOLDS, KNeighborsClassifier(3), LogisticRegression(), meta(use_proba=True)], {"target": "binary"}),
    "former_stacked_probabilities_three_classes": ([CLASS_FOLDS, KNeighborsClassifier(3), LogisticRegression(), meta(use_proba=True)], {"target": "three"}),
    "former_features_and_predictions": (
        [
            StandardScaler(),
            FOLDS,
            {"branch": {"a": [{"model": Ridge(), "name": "A"}], "b": [PCA(2), {"model": Ridge(), "name": "B"}]}},
            {"merge": {"predictions": [0, 1], "features": [1], "include_original": True}},
            {"model": Ridge(), "name": "last"},
        ],
        {},
    ),
}


def removed() -> dict:
    from nirs4all.operators.transforms import MultiplicativeScatterCorrection

    return {"removed_operator": ([MultiplicativeScatterCorrection(), FOLDS, PLSRegression(2)], {})}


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
            expected[f"{name}/y_pred"] = np.asarray(nirs4all.predict(archive, rows, verbose=0).y_pred)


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
        expected["transferred/y_pred"] = np.asarray(nirs4all.predict(folder / "transferred.n4a", rows, verbose=0).y_pred)
        expected["transferred/retrained"] = np.asarray(nirs4all.predict(again, rows, verbose=0).y_pred)
        again = nirs4all.retrain(folder / "branches_without_merge.n4a", RETRAIN_DATA, verbose=0, save_charts=False).export(Path(root) / "branch.n4a")
        expected["branches_without_merge/retrained"] = np.asarray(nirs4all.predict(again, rows, verbose=0).y_pred)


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
            expected[f"{name}/retrained"] = np.asarray(nirs4all.predict(again, wide_spectra(2)[:NEW], verbose=0).y_pred)


def new_rows(options: dict) -> dict | np.ndarray:
    """Unseen rows. No target."""
    blocks = [spectra(50 + seed, NEW) for seed in range(options.get("sources", 1))]
    if options.get("sites"):
        return {"X": blocks[0], "metadata": {"site": np.array(["A", "B", "A", "A", "B", "B", "A"], dtype=object)}}
    return {"X": blocks} if len(blocks) > 1 else blocks[0]


def former_export(steps: list, data: SpectroDataset, workspace: str, target: Path) -> None:
    """Export the last model step: ``result.export`` keeps the best row, which can be a base model."""
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

    result = nirs4all.run(steps, data, engine="legacy", workspace_path=workspace, refit=True, verbose=0, save_charts=False)
    pipelines = {row["pipeline_uid"] for row in result.predictions.iter_entries()}
    result.close()
    with WorkspaceStore(Path(workspace)) as store:
        chains = [chain for uid in pipelines for chain in store.get_chains_for_pipeline(uid).iter_rows(named=True)]
        final = [chain for chain in chains if any("final" in fold for fold in json.loads(chain["fold_artifacts"] or "{}"))]
        store.export_chain(max(final, key=lambda chain: chain["model_step_idx"])["chain_id"], target)


def main(folder: Path, mode: str) -> None:
    folder = folder / nirs4all.__version__
    folder.mkdir(parents=True, exist_ok=True)
    known = folder / "expected.npz"
    expected = dict(np.load(known)) if known.exists() else {}
    former = mode == "former"
    if mode == "examples":
        example_exports(folder, expected)
    if mode == "retrain":
        retrain_exports(folder, expected)
    if mode == "defaults":
        defaults_exports(folder, expected)
    for name, (steps, options) in {"dag": DAG, "former": FORMER, "removed": removed() if mode == "removed" else {}, "examples": {}, "retrain": {}, "defaults": {}}[mode].items():
        archive, rows = folder / f"{name}.n4a", new_rows(options)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workspace:
            if former:
                former_export(steps, dataset(**options), workspace, archive)
            else:
                nirs4all.run(steps, dataset(**options), workspace_path=workspace, verbose=0, save_charts=False).export(archive)
        if former:
            with BundleLoader(archive) as bundle:
                values = bundle.predict(rows)
        else:
            values = nirs4all.predict(archive, rows, verbose=0).y_pred
        expected[f"{name}/y_pred"] = np.asarray(values).astype(str) if np.asarray(values).dtype == object else np.asarray(values)
        if former and "target" in options:
            expected[f"{name}/proba"] = NIRSPipelineClassifier.from_bundle(archive).predict_proba(rows)
    np.savez_compressed(known, **expected)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "dag")
