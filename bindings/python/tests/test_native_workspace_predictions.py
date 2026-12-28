"""Cross-run pages must preserve whole native DAG prediction blocks."""

import json
import os

import pytest
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._native_workspace import native_workspace
from nirs4all_core._sklearn_host import SklearnHost
from nirs4all_core._workspace import open_workspace
from nirs4all_core._results import save_experiment
from test_native_pipeline import saved_run
from test_run_result import data

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI") or not os.environ.get("N4M_LIBRARY_PATH"),
    reason="native CLI and Methods required to produce experiments",
)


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
    first, archive = saved_run(tmp_path / "first", "first")
    a = import_results(workspace, first, archive)
    import_results(workspace, first)  # Complementary retention is the same run.
    second, _ = saved_run(tmp_path / "second", "second")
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
        assert sum(row["fold_id"] == "final" for row in rows) == 1
        assert next(row for row in rows if row["fold_id"] == "final")["y_true"]

    # Only the index and DAG triple are needed at query time.
    entry = native_workspace(workspace, "list")["result"]["runs"][0]
    (workspace / "objects" / entry["members"]["model.n4a"]["sha256"]).unlink()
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
    final = {"fold_id": "final"}
    first, second = [entry for entry in expected if entry["prediction"]["fold_id"] == "final"]
    page = query(workspace, run_ids, limit=1, filters=final)["result"]
    assert page["rows"] == [first]
    assert page["next_cursor"] is not None
    last = query(workspace, run_ids, limit=1, filters=final, cursor=page["next_cursor"])
    assert last["result"] == {"rows": [second], "next_cursor": None}

    # A short page entirely within the first requested run leaves later files alone.
    manifest = entry["members"]["results/manifest.json"]
    (workspace / "objects" / manifest["sha256"]).unlink()
    assert query(workspace, run_ids, limit=1)["result"]["rows"] == [expected[0]]


def test_query_refuses_cursor_drift_and_corruption(tmp_path):
    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="predictions")
    triple, archive = saved_run(tmp_path / "first", "first")
    import_results(workspace, triple)
    cursor = query(workspace, ["first"])["result"]["next_cursor"]
    for fields, reason in [
        ({"run_ids": []}, "prediction_runs_required"),
        ({"run_ids": ["first", "first"]}, "duplicate_prediction_run"),
        ({"run_ids": ["first", "missing"]}, "unknown_entry"),
        ({"limit": 0}, "invalid_prediction_limit"),
        ({"filters": {"colour": "label"}}, "unknown field"),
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
    for read in (lambda: query(workspace, ["first"]), lambda: native_workspace(workspace, "query", run_id="first")):
        with pytest.raises(RuntimeError, match="object_integrity: predictions.parquet"):
            read()


def test_pages_preserve_scalar_sdk_host_predictions(tmp_path):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    workspace = tmp_path / "workspace"
    record = data()
    record["fold_ids"] = [None] * 24
    train = [i for i, name in enumerate(record["dataset"]["partitions"]["values"]) if name == "train"]
    y = [record["dataset"]["y"]["values"][i] for i in train]
    run_pipeline(record, [StandardScaler(), KFold(3), Ridge()], host=SklearnHost(), workspace=workspace)
    (entry,) = native_workspace(workspace, "list", read_only=True)["result"]["runs"]
    run_id = entry["run_id"]

    stored = native_workspace(workspace, "query", read_only=True, run_id=run_id)
    expected = stored["result"]["predictions"]
    with open_workspace(workspace) as opened:
        summary, = opened.score_summaries(run_id)
        assert summary["cv_basis"] == "fold_mean"
        assert summary["cv_fold_count"] == 3
        by_scope = {(r["partition"], r["fold_id"]): r for r in expected}
        for partition in ("train", "val", "test"):
            fold_scores = [by_scope[partition, f"fold{i}"]["scores"][partition]["rmse"] for i in range(3)]
            assert summary["cv_scores"][partition]["rmse"] == pytest.approx(sum(fold_scores) / 3)
        assert summary["final_scores"]["test"] == by_scope["test", "final"]["scores"]["test"]
        assert "val" not in summary["final_scores"]
    first_validation_index = next(
        i for i, row in enumerate(expected) if (row["partition"], row["fold_id"]) == ("val", "fold0")
    )
    validation = expected[first_validation_index]
    assert validation["sample_ids"] == [f"s{i}" for i in train[:7]]
    assert validation["target_names"] == ["protein"]
    assert validation["y_true_shape"] == validation["y_pred_shape"] == [7, 1]
    assert validation["y_true"] == y[:7]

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
            "fold_id": "fold0",
            "sample_id": validation["sample_ids"][-1],
            "target_name": "protein",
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
    triple, _ = saved_run(tmp_path / "first", "first")
    # Use unlinked rows so score validation at import cannot catch the damaged block first.
    manifest_path = triple / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    del manifest["run"], manifest["score_links"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    path = triple / "predictions.parquet"
    table = parquet.read_table(path).drop(["score_links"])
    rows = table.to_pylist()
    assert len(rows) > 2
    rows[-1][field] = value
    parquet.write_table(type(table).from_pylist(rows, schema=table.schema), path, compression="none")
    import_results(workspace, triple)
    with pytest.raises(RuntimeError, match=reason):
        query(workspace, ["first"], limit=1)
    with pytest.raises(RuntimeError, match=reason):
        query(workspace, ["first"], filters={"partition": "absent"})
