"""Predictions of another program, or of new samples, that a workspace keeps under a name."""

import json
import os
import warnings

import numpy as np
import pytest
from nirs4all_core import _conformal
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._native_workspace import native_workspace
from nirs4all_core._predictions import predictions
from nirs4all_core._workspace import create_workspace, open_workspace

pytestmark = pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="native CLI required")

SAMPLES = ["lot.Z", "Thé vert n° 12", "lot.A"]
PROBABILITIES = np.array([[0.125, 0.75, 0.125], [0.0625, 0.125, 0.8125], [0.875, 0.0625, 0.0625]])


@pytest.fixture
def root(tmp_path, monkeypatch):
    for name in ("N4M_LIBRARY_PATH", "N4M_LIB_PATH", "DAGML_NATIVE_LIBRARY"):
        monkeypatch.delenv(name, raising=False)
    create_workspace(tmp_path / "workspace")
    return tmp_path / "workspace"


def classes_of(names, measured):
    """The columns of the probabilities are not in the order of the names."""
    return predictions(names, SAMPLES, measured=measured, probabilities=PROBABILITIES, classes=[names[2], names[0], names[1]])


def check(read, made):
    assert read.sample_ids.tolist() == SAMPLES
    assert (read.classes, read.targets) == (made.classes, made.targets)
    np.testing.assert_array_equal(read.predicted, made.predicted)
    np.testing.assert_array_equal(read.measured, made.measured)
    np.testing.assert_equal(read.probabilities, made.probabilities)
    np.testing.assert_equal(read.scores().to_dict("list"), made.scores().to_dict("list"))


@pytest.mark.parametrize("names", [["blé", "orge", "épeautre"], [-(2**63), 17, 2**63 - 1]], ids=["utf8", "int64"])
def test_a_workspace_keeps_the_classes_and_the_order_of_their_probabilities(root, tmp_path, names):
    made = classes_of(names, [names[1], names[1], names[0]])
    texts = [str(name) for name in names]
    assert made.predicted.tolist() == texts and made.measured.tolist() == [texts[1], texts[1], texts[0]]
    assert made.classes == [texts[2], texts[0], texts[1]]
    np.testing.assert_array_equal(made.probabilities, PROBABILITIES)
    assert made.score("accuracy") == pytest.approx(1 / 3)
    with open_workspace(root) as workspace:
        workspace.save_predictions(made, "crop.1")
        revision = workspace.revision
        check(workspace.load_predictions("crop.1"), made)
        workspace.save_predictions(made, "crop.1")
        assert workspace.revision == revision
        with pytest.raises(RuntimeError, match="identity_conflict"):
            workspace.save_predictions(classes_of(names, [names[1], names[1], names[2]]), "crop.1")
    with pytest.raises(RuntimeError, match="revision_conflict"):
        native_workspace(root, "verify_objects", expected_revision=0, read_only=True)
    archive, restored = tmp_path / "classes.n4w", tmp_path / "restored"
    native_workspace(root, "pack", path=str(archive), read_only=True)
    root.rename(tmp_path / "offline")
    native_workspace(restored, "unpack", archive=str(archive))
    with open_workspace(restored) as workspace:
        assert workspace.saved_predictions()["predictions"].tolist() == ["crop.1"]
        check(workspace.load_predictions("crop.1"), made)


def test_a_backup_keeps_the_targets_and_a_damaged_file_is_refused(root, tmp_path):
    values = np.array([[0.25, 1.5], [-0.5, 3.0], [-0.0, 1e-300]])
    made = predictions(values, SAMPLES, measured=values + [0.5, -1.0], targets=["mass", "zinc"], metadata={"plot": ["north", "south", "north"]})
    with open_workspace(root) as workspace:
        workspace.save_predictions(made, "June", {"method": "another program"})
        backup = workspace.backup(tmp_path / "backup")
    objects = native_workspace(root, "verify_objects", read_only=True)
    root.rename(tmp_path / "offline")
    assert native_workspace(backup, "verify_objects", read_only=True) == objects
    with open_workspace(backup) as workspace:
        saved = workspace.saved_predictions()
        assert (saved["n_rows"].tolist(), saved["metadata"].tolist()) == ([3], [{"method": "another program"}])
        read = workspace.load_predictions("June")
        check(read, made)
        assert [target["name"] for target in read.targets] == ["mass", "zinc"]
        assert read.predicted.tobytes() == values.tobytes()  # The sign of -0.0 too.
        assert read.metadata["plot"].tolist() == ["north", "south", "north"]
        errors = read.scores("target").query("metric == 'rmse' and target in ('mass', 'zinc')")
        np.testing.assert_allclose(errors.set_index("target")["value"][["mass", "zinc"]], [0.5, 1.0], rtol=1e-12)
        (member,) = [members["predictions.parquet"] for members in saved["members"]]
    with open_workspace(backup) as workspace:
        (backup / "objects" / member).write_bytes(b"damaged")
        with pytest.raises(ValueError, match="predictions.parquet.*object_integrity"):
            len(workspace.load_predictions("June"))
    with pytest.raises(RuntimeError, match="object_integrity"):
        open_workspace(backup)
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(backup, "verify_objects", read_only=True)
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(backup, "backup", path=str(tmp_path / "refused"), read_only=True)
    assert not (tmp_path / "refused").exists()


@pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")
def test_a_workspace_keeps_the_intervals_of_a_prediction(tmp_path):
    """The half-width is a rank of the absolute errors of the calibration rows. Five rows are too few for 90 %."""
    linear_model = pytest.importorskip("sklearn.linear_model")
    from test_conformal_pipeline import NATIVE, record, rows

    rng = np.random.default_rng(3)
    (x, y), (asked, truth), (new, _) = rows(rng, 30), rows(rng, 5), rows(rng, 4)
    model = run_pipeline(record("t", x, y), [{"model": NATIVE}]).best
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The warning about the infinite intervals has its own test.
        calibration = _conformal.calibrate_pipeline(model, record("c", asked, truth), coverages=[0.5, 0.9], small_sample_policy="unbounded")
        made = model.predict(new, [f"n{row}" for row in range(4)])._calibrated(json.dumps(calibration))
    oracle = linear_model.Ridge(alpha=1.0).fit(x, y)
    half = np.sort(np.abs(truth - oracle.predict(asked)))[2]  # ceil((5 + 1) * 0.5) = 3
    create_workspace(tmp_path / "workspace").save_predictions(made, "June")
    with open_workspace(tmp_path / "workspace") as workspace:
        read = workspace.load_predictions("June")
    np.testing.assert_equal(read.intervals.to_dict("list"), made.intervals.to_dict("list"))
    finite, endless = (read.intervals[read.intervals["coverage"] == coverage] for coverage in (0.5, 0.9))
    np.testing.assert_allclose(finite["lower"], oracle.predict(new) - half, rtol=0, atol=1e-9)
    np.testing.assert_allclose(finite["upper"], oracle.predict(new) + half, rtol=0, atol=1e-9)
    assert len(endless) == 4 and not np.isfinite(endless[["lower", "upper"]].to_numpy(dtype=float)).any()


@pytest.mark.parametrize(("change", "message"), [
    ({"predicted": ["a", "z", "a"]}, "class"),
    ({"measured": ["a", "b"]}, "different lengths"),
    ({"sample_ids": ["one", "two"]}, "different lengths"),
    ({"probabilities": [[1.0], [1.0], [1.0]]}, "class|column|probabilit"),
    ({"probabilities": [[0.5, 0.5], [0.5], [0.5, 0.5]]}, "class|column|probabilit"),
    ({"classes": None}, "Give `classes`"),
], ids=["a class without a column", "measured", "names", "one column", "ragged", "no names"])
def test_predictions_that_do_not_fit_together_are_refused(change, message):
    given = {"predicted": ["a", "b", "a"], "sample_ids": SAMPLES, "measured": ["a", "b", "b"], "probabilities": [[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]], "classes": ["a", "b"]}
    with pytest.raises(ValueError, match=message):
        predictions(**given | change).scores()
