"""Archives of 1.10 name classes that left nirs4all."""

import pickle
import re
from pathlib import Path

import numpy as np
import pytest
from n4m import roles

from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.bundle.archived_classes import AOM_REPLACEMENTS, load_archived, rename_steps
from nirs4all.pipeline.config.context import DataSelector, ExecutionContext
from nirs4all.pipeline.execution.preprocessing import PreprocessingReplay


def _dataset(X: np.ndarray) -> SpectroDataset:
    dataset = SpectroDataset("rows")
    dataset.add_samples(X, {"partition": "test"})
    return dataset


def _member(folder: Path, module: str, name: str, state: dict[str, object]) -> Path:
    """Write the pickle of a class that no longer exists: GLOBAL, empty arguments, NEWOBJ, state, BUILD."""
    body = pickle.dumps(state, protocol=2)[2:-1]
    path = folder / "step.joblib"
    path.write_bytes(b"\x80\x02c" + f"{module}\n{name}\n".encode() + b")\x81" + body + b"b.")
    return path


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_removed_transforms_give_the_values_of_n4m_in_the_input_type(tmp_path: Path, dtype: type) -> None:
    X = np.random.default_rng(0).normal(size=(6, 20)).astype(dtype)
    transforms = "nirs4all.operators.transforms."
    snv = {"axis": 1, "with_mean": True, "with_std": True, "ddof": 1, "copy": True}
    for module, name, state, now in (
        ("scalers", "StandardNormalVariate", snv, roles.SNV(ddof=1).fit_transform(X)),
        ("scalers", "StandardNormalVariate", {**snv, "axis": 0}, roles.SNV(ddof=1).fit_transform(X.T).T),
        ("nirs", "SavitzkyGolay", {"window_length": 7, "polyorder": 2, "deriv": 1, "delta": 2.0, "copy": True},
         roles.SavitzkyGolay(window_length=7, polyorder=2, deriv=1, delta=2.0, mode="interp").fit_transform(X)),
    ):
        values = load_archived(_member(tmp_path, transforms + module, name, state), "1.10.0").transform(X)
        assert values.dtype == dtype
        np.testing.assert_array_equal(values, np.asarray(now, dtype=dtype))


@pytest.mark.parametrize("module,name,action", [
    ("_aom_nirs.ridge.aom_ridge_pls", "AOMRidgePLS", "Train again with n4m.roles.AOMRidgePLSSuperblock(ridge_space='scores')."),
    ("_aom_nirs.ridge.blender", "AOMRidgeBlender", "The class was removed."),
])
def test_a_model_of_the_python_aom_copy_is_refused(tmp_path: Path, module: str, name: str, action: str) -> None:
    message = f"exported by nirs4all 1.10.0 and holds {name}. This class belonged to the Python copy of AOM, which nirs4all no longer has. {action}"
    with pytest.raises(ValueError, match=re.escape(message)):
        load_archived(_member(tmp_path, f"nirs4all.operators.models.{module}", name, {}), "1.10.0")


def test_the_replacements_are_classes_of_n4m() -> None:
    for text in AOM_REPLACEMENTS.values():
        for name in re.findall(r"AOM\w+", text):
            assert hasattr(roles, name), name


def test_the_recorded_recipe_names_n4m_with_the_defaults_of_1_10() -> None:
    transforms = "nirs4all.operators.transforms."
    assert rename_steps([
        transforms + "scalers.StandardNormalVariate",
        {"class": transforms + "nirs.SavitzkyGolay", "params": {"window_length": 7, "copy": True}},
        {"model": {"class": "sklearn.linear_model.Ridge", "params": {"alpha": 2.0}}},
    ]) == [
        {"class": "n4m:preprocessing.scatter.snv", "params": {}},
        {"class": "n4m:preprocessing.derivatives.savitzky_golay", "params": {"window_length": 7, "polyorder": 3, "mode": "interp"}},
        {"model": {"class": "sklearn.linear_model.Ridge", "params": {"alpha": 2.0}}},
    ]


@pytest.mark.parametrize("axis", [0, 1])
def test_a_saved_replay_finds_the_steps_that_it_names_by_path(tmp_path: Path, axis: int) -> None:
    """The old engine saved a step as the path of its class. Without that class the step was left out of the prediction."""
    path = "nirs4all.operators.transforms.scalers.StandardNormalVariate"
    state = {"axis": axis, "with_mean": True, "with_std": True, "ddof": 0, "copy": True}
    fitted = load_archived(_member(tmp_path, *path.rsplit(".", 1), state), "1.10.0")
    X = np.random.default_rng(0).normal(size=(6, 20))
    replay = PreprocessingReplay.capture(_dataset(X), ExecutionContext(selector=DataSelector(processing=[["raw"]])))
    replay.steps, replay.artifacts = [(1, path)], {1: [("raw_StandardNormalVariate_1", fitted)]}
    values = pickle.loads(pickle.dumps(replay)).transform(X)  # noqa: S301
    rows = X.astype(np.float32).astype(float) if axis else X.astype(np.float32).astype(float).T
    expected = (rows - rows.mean(1, keepdims=True)) / rows.std(1, keepdims=True)
    np.testing.assert_allclose(values, expected if axis else expected.T, rtol=0, atol=1e-6)
