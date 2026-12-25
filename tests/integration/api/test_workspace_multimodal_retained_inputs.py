"""Preserve named IO sources and physical row identity across a cold workspace read."""

import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import import_workspace, native_workspace, open_workspace
from nirs4all_io import Dataset, MultimodalDataset, TensorSource
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalRegressor
from nirs4all.workspace.store import WorkspaceStore

_COMPANION = "nirs4all.python.run.v1"


@pytest.fixture(params=[False, True], ids=["one-source", "two-sources"])
def cohort(request):
    rng = np.random.default_rng(42)
    spectra = rng.normal(size=(30, 5))
    metadata = rng.normal(size=(30, 2)).astype(np.float32)
    y = spectra[:, 0] + spectra[:, 1] ** 2 + metadata[:, 0]
    held_out = np.array([28, 24, 29, 25, 27, 26])
    order = np.concatenate((np.arange(24), held_out))
    ids = tuple(f"scan.{100 + 7 * i}" for i in order)
    nir = TensorSource(
        spectra[order],
        ids,
        representation_id="signal_1d",
        axis_units={"wavelength": "nm"},
        axis_coordinates={"wavelength": [1502.25, 1450, 1300, 1100, 900]},
        presence_mask=np.ones(len(ids), dtype=bool),
    )
    sources = {"nir": nir}
    if request.param:
        # Source assembly must align this input to the declared canonical IDs.
        sources["aux"] = TensorSource(
            metadata[order[::-1]],
            ids[::-1],
            representation_id="tabular_numeric",
            feature_names=["temperature", "humidity"],
        )
    return MultimodalDataset(
        sources,
        sample_ids=ids,
        y=y[order],
        target_names=["response"],
        task_type="regression",
        partitions=["train"] * 24 + ["test"] * len(held_out),
        name="retained-io",
        groups=[f"origin.{sample}" for sample in ids] if request.param else None,
    )


def _assert_sources(actual, expected):
    assert actual.sample_ids == expected.sample_ids
    assert list(actual.partitions) == list(expected.partitions)
    if expected.groups is None:
        assert actual.groups is None
    else:
        np.testing.assert_array_equal(actual.groups, expected.groups)
    assert actual.independent_unit_ids is expected.independent_unit_ids is None
    assert actual.repetition_ids is expected.repetition_ids is None
    assert tuple(actual.sources) == tuple(expected.sources)
    for name in expected.sources:
        observed, reference = actual.sources[name], expected.sources[name]
        assert observed.sample_ids == reference.sample_ids
        assert observed.representation_id == reference.representation_id
        assert observed.axes == reference.axes
        assert observed.axis_coordinates == reference.axis_coordinates
        assert observed.axis_units == reference.axis_units
        assert observed.feature_names == reference.feature_names
        assert observed.values.dtype == reference.values.dtype
        np.testing.assert_array_equal(observed.presence_mask, reference.presence_mask)
        np.testing.assert_array_equal(observed.values, reference.values)


def test_io_and_core_can_roundtrip_ordered_dense_sources(tmp_path, cohort):
    """The owner formats already support this independently of SDK retention."""
    payload = Dataset(cohort).to_dict()
    original = tmp_path / "input.json"
    original.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    project = tmp_path / "project"
    native_workspace(project, "create", project_id="io-retention-contract")
    native_workspace(
        project,
        "register_dataset",
        dataset_id="cohort",
        artifact=str(original),
        retain=True,
    )
    exported = tmp_path / "exported.json"
    native_workspace(
        project,
        "export_dataset",
        read_only=True,
        dataset_id="cohort",
        destination=str(exported),
    )
    assert exported.read_bytes() == original.read_bytes()
    restored = Dataset.from_dict(json.loads(exported.read_bytes()))
    ids = (cohort.sample_ids[-1], cohort.sample_ids[0], cohort.sample_ids[-3])
    selected = restored.take(ids)
    _assert_sources(selected.multimodal, cohort.take(ids))
    assert selected.origin_ids == ids
    np.testing.assert_array_equal(
        selected.multimodal.target_mask, cohort.take(ids).target_mask
    )


def test_multimodal_retained_inputs_reopen_by_exact_prediction_identity(
    tmp_path, cohort
):
    project = tmp_path / "project"
    native_workspace(project, "create", project_id="retained-mm")
    train, test = np.arange(24), np.arange(24, 30)
    scaled = [
        StandardScaler().fit(values[train]).transform(values)
        for values in (source.values.astype(np.float64) for source in cohort.sources.values())
    ]
    design = np.hstack(scaled)
    independent = (
        Ridge(alpha=0.4).fit(design[train], cohort.y[train]).predict(design[test])
    )
    model = MultimodalRegressor(
        {name: StandardScaler() for name in cohort.sources}, Ridge(alpha=0.4)
    )
    with nirs4all.run(
        [KFold(3), model],
        cohort,
        engine="dag-ml",
        workspace_path=project,
        retain_inputs=True,
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    ) as result, WorkspaceStore.open_readonly(project) as store:
        receipts = store.retained_input_evidence(result.predictions)
        assert receipts
        for item in receipts:
            assert item["input_dataset"]["kind"] == "dataset"
            assert item["status"] == "needs_spectral_replay_evidence"
            assert not item["has_executable_X_or_spectra"]
            assert "row_aligned_executable_X_or_spectra" in item["missing"]

    archived = tmp_path / "snapshot.n4w"
    restored = tmp_path / "restored"
    with patch(
        "joblib.load",
        side_effect=AssertionError("retained input read hydrated fitted state"),
    ):
        (entry,) = native_workspace(project, "list", read_only=True)["result"]["runs"]
        run_id = entry["run_id"]
        with open_workspace(project) as workspace:
            workspace.export(archived)
        with import_workspace(archived, restored):
            pass
        with open_workspace(restored) as workspace:
            companion = workspace.record(_COMPANION, run_id)
            (reference,) = [
                ref for ref in companion["references"] if ref["kind"] == "dataset"
            ]
            assert {
                "kind": "run",
                "run_id": run_id,
                "sha256": entry["sha256"],
            } in companion["references"]
            exported = tmp_path / "retained.json"
            native_workspace(
                restored,
                "export_dataset",
                read_only=True,
                dataset_id=reference["dataset_id"],
                destination=str(exported),
                expected_workspace_id=workspace.workspace_id,
                expected_revision=workspace.revision,
            )
        assert hashlib.sha256(exported.read_bytes()).hexdigest() == reference["sha256"]
        retained = Dataset.from_dict(json.loads(exported.read_bytes()))
        _assert_sources(retained.multimodal, cohort)

        truth = dict(zip(cohort.sample_ids, cohort.y, strict=True))
        predictions = dict(
            zip((cohort.sample_ids[i] for i in test), independent, strict=True)
        )
        with WorkspaceStore.open_readonly(restored) as store:
            rows = list(
                store.iter_prediction_records(run_id=run_id, include_inputs=True)
            )
            assert rows
            for row in rows:
                assert isinstance(row["input_dataset"], Dataset)
                selected = row["input_dataset"]
                ids = tuple(row["sample_ids"])
                assert selected.sample_ids == ids
                assert selected.multimodal.y is None
                assert selected.multimodal.target_mask is None
                _assert_sources(selected.multimodal, cohort.take(ids))
                assert selected.origin_ids == ids
                if len(cohort.sources) > 1:
                    assert row.get("X") is None
            (final,) = [
                row
                for row in rows
                if (row["partition"], row["fold_id"]) == ("test", "final")
            ]
            assert (
                store.get_prediction(final["prediction_id"], load_arrays=True).get(
                    "input_dataset"
                )
                is None
            )
            exact = store.get_prediction(
                final["prediction_id"], load_arrays=True, include_inputs=True
            )
            assert exact["input_dataset"].to_dict() == final["input_dataset"].to_dict()
        ids = final["sample_ids"]
        assert set(ids) == set(predictions)
        assert ids != sorted(ids)
        np.testing.assert_array_equal(
            final["y_true"].ravel(), [truth[key] for key in ids]
        )
        np.testing.assert_allclose(
            final["y_pred"].ravel(),
            [predictions[key] for key in ids],
            atol=1e-8,
            rtol=0,
        )
