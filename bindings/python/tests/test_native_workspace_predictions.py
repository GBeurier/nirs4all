"""Cross-run pages must preserve whole native DAG prediction blocks."""

import json
import os

import pytest
from nirs4all_core import native_workspace, open_workspace
from nirs4all_core._results import save_experiment
from nirs4all_core._workflow import run
from test_workflow_native import fixture

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI") or not os.environ.get("N4M_LIBRARY_PATH"),
    reason="native CLI and Methods required to produce experiments",
)


def make_results(tmp_path, run_id):
    triple = tmp_path / run_id
    model = run(
        fixture(),
        components=[1, 2],
        archive=tmp_path / f"{run_id}.n4a",
        results_directory=triple,
        run_id=run_id,
    )
    return triple, model.archive


def import_results(workspace, triple, archive=None):
    manifest = json.loads((triple / "manifest.json").read_bytes())
    experiment = save_experiment(
        triple,
        triple.with_suffix(".model" if archive else ".results"),
        run_id=manifest["run_id"],
        winner_variant_id=manifest["selected_variant_id"],
        model_archive=archive,
    )
    native_workspace(workspace, "import_experiment", artifact=str(experiment.path))
    return experiment.view["predictions"]


def query(workspace, run_ids, limit=1, **fields):
    return native_workspace(
        workspace,
        "query_predictions",
        read_only=True,
        run_ids=run_ids,
        limit=limit,
        **fields,
    )


def test_ordered_pages_equal_dag_rows_and_preserve_scope(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="predictions")
    first, archive = make_results(tmp_path, "first")
    a = import_results(workspace, first, archive)
    import_results(workspace, first)  # Complementary retention is the same run.
    second, _ = make_results(tmp_path, "second")
    b = import_results(workspace, second)
    run_ids = ["second", "first"]
    expected = [
        {"run_id": run_id, "row_index": i, "prediction": row}
        for run_id, rows in zip(run_ids, (b, a), strict=True)
        for i, row in enumerate(rows)
    ]
    assert len({row["variant_id"] for row in a}) == 2
    assert a[0]["sample_ids"] != a[-1]["sample_ids"]
    for rows in (a, b):
        assert "s10" in rows[0]["sample_ids"]
        assert sum(row["fold_id"] == "" for row in rows) == 1
        assert rows[-1]["fold_id"] == "" and not rows[-1]["y_true"]

    # Only the index and DAG triple are needed at query time.
    entry = native_workspace(workspace, "list")["result"]["runs"][0]
    for name in ("model.n4a", "result_view.json"):
        (workspace / "objects" / entry["members"][name]["sha256"]).unlink()
    monkeypatch.delenv("N4M_LIBRARY_PATH")

    cursor = None
    actual = []
    for limit in (1, len(b), len(a) - 1):
        reply = query(workspace, run_ids, limit, cursor=cursor)
        assert reply["revision"] == 3
        assert len(reply["result"]["rows"]) == limit
        actual.extend(reply["result"]["rows"])
        cursor = reply["result"]["next_cursor"]
    assert cursor is None
    assert actual == expected

    filters = {
        key: a[0][key]
        for key in ("variant_id", "model_name", "partition", "fold_id", "refit_context")
    }
    filters.update(sample_id="s10", target_name="y")
    matches = query(workspace, run_ids, 2, filters=filters)["result"]
    assert matches == {"rows": [expected[0], expected[len(b)]], "next_cursor": None}
    for key in filters:
        empty = query(workspace, run_ids, filters=filters | {key: "absent"})
        assert empty["result"] == {"rows": [], "next_cursor": None}
    final = {"fold_id": ""}
    page = query(workspace, run_ids, limit=1, filters=final)["result"]
    assert page["rows"] == [expected[len(b) - 1]]
    assert page["next_cursor"] is not None
    last = query(workspace, run_ids, limit=1, filters=final, cursor=page["next_cursor"])
    assert last["result"] == {"rows": [expected[-1]], "next_cursor": None}

    # A short page entirely within the first requested run leaves later files alone.
    manifest = entry["members"]["results/manifest.json"]
    (workspace / "objects" / manifest["sha256"]).unlink()
    assert query(workspace, run_ids, limit=1)["result"]["rows"] == [expected[0]]


def test_query_refuses_cursor_drift_and_corruption(tmp_path):
    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="predictions")
    triple, archive = make_results(tmp_path, "first")
    import_results(workspace, triple)
    cursor = query(workspace, ["first"])["result"]["next_cursor"]
    for fields, reason in [
        ({"run_ids": []}, "prediction_runs_required"),
        ({"run_ids": ["first", "first"]}, "duplicate_prediction_run"),
        ({"run_ids": ["first", "missing"]}, "unknown_entry"),
        ({"limit": 0}, "invalid_prediction_limit"),
        ({"filters": {"dataset": "label"}}, "unknown field"),
        ({"cursor": cursor | {"row_index": 0}}, "invalid_prediction_cursor"),
        (
            {"cursor": cursor, "filters": {"fold_id": "avg"}},
            "invalid_prediction_cursor",
        ),
    ]:
        with pytest.raises(RuntimeError, match=reason):
            query(workspace, **({"run_ids": ["first"]} | fields))
    import_results(workspace, triple, archive)
    with pytest.raises(RuntimeError, match="stale_prediction_cursor"):
        query(workspace, ["first"], cursor=cursor)

    entry = native_workspace(workspace, "list")["result"]["runs"][0]
    parquet = entry["members"]["results/predictions.parquet"]
    (workspace / "objects" / parquet["sha256"]).write_bytes(b"damaged")
    assert native_workspace(workspace, "query", run_id="first")["result"]["predictions"]
    with pytest.raises(RuntimeError, match="object_integrity: predictions.parquet"):
        query(workspace, ["first"])


def test_pages_preserve_scalar_sdk_host_predictions(tmp_path):
    sdk = pytest.importorskip("nirs4all")
    np = pytest.importorskip("numpy")
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="sdk-predictions")
    x = np.random.default_rng(42).normal(size=(24, 3)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] ** 2).astype(np.float32)
    with sdk.run(
        [StandardScaler(), KFold(3), Ridge()],
        (x, y, {"train": 18}),
        workspace_path=workspace,
        engine="dag-ml",
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    ) as result:
        metadata, = result.per_dataset.values()
        run_id = metadata["run_id"]

    stored = native_workspace(workspace, "query", read_only=True, run_id=run_id)
    expected = stored["result"]["predictions"]
    with open_workspace(workspace) as opened:
        summary, = opened.score_summaries(run_id)
        assert summary["cv_basis"] == "fold_mean"
        assert summary["cv_fold_count"] == 3
        by_scope = {(r["partition"], r["fold_id"]): r for r in expected}
        for partition in ("train", "val", "test"):
            fold_scores = [by_scope[partition, str(i)]["scores"][partition]["rmse"] for i in range(3)]
            assert summary["cv_scores"][partition]["rmse"] == pytest.approx(sum(fold_scores) / 3)
        assert summary["final_scores"]["test"] == by_scope["test", "final"]["scores"]["test"]
        assert "val" not in summary["final_scores"]
    first_validation_index = next(
        i for i, row in enumerate(expected) if (row["partition"], row["fold_id"]) == ("val", "0")
    )
    validation = expected[first_validation_index]
    assert validation["sample_indices"] == list(range(6))
    assert len(set(validation["sample_ids"])) == 6
    assert validation["target_names"] == ["y"]
    assert validation["y_true_shape"] == validation["y_pred_shape"] == [6]
    np.testing.assert_array_equal(validation["y_true"], y[:6])

    page = query(workspace, [run_id], limit=first_validation_index + 1)["result"]
    rest = query(workspace, [run_id], limit=len(expected), cursor=page["next_cursor"])["result"]
    assert rest["next_cursor"] is None
    assert page["rows"] + rest["rows"] == [
        {"run_id": run_id, "row_index": i, "prediction": row}
        for i, row in enumerate(expected)
    ]
    filtered = query(
        workspace,
        [run_id],
        filters={
            "partition": "val",
            "fold_id": "0",
            "sample_id": validation["sample_ids"][-1],
            "target_name": "y",
        },
    )
    assert filtered["result"] == {"rows": [page["rows"][-1]], "next_cursor": None}


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("sample_ids", [], "prediction_sample_ids_required"),
        ("y_pred_shape", [1, 12], "unsupported_prediction_shape"),
        ("target_names", '[""]', "ambiguous_prediction_targets"),
        ("model_name", "", "prediction_scope_required"),
    ],
)
def test_refuse_unsupported_dag_blocks_before_filtering(tmp_path, field, value, reason):
    parquet = pytest.importorskip("pyarrow.parquet")
    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="predictions")
    triple, _ = make_results(tmp_path, "first")
    path = triple / "predictions.parquet"
    table = parquet.read_table(path)
    rows = table.to_pylist()
    assert len(rows) > 2
    rows[-1][field] = value
    parquet.write_table(type(table).from_pylist(rows, schema=table.schema), path)
    import_results(workspace, triple)
    with pytest.raises(RuntimeError, match=reason):
        query(workspace, ["first"], limit=1)
    with pytest.raises(RuntimeError, match=reason):
        query(workspace, ["first"], filters={"partition": "absent"})
