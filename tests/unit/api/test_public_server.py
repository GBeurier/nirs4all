"""Server facade: store-only by default, explicit Arena ingestion, optional clients; no network calls."""

from __future__ import annotations

import builtins
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

import nirs4all
from nirs4all.api import server


@pytest.fixture
def public_reader(monkeypatch):
    """Supply only the optional owner's public entrypoint for facade unit tests."""
    module = ModuleType("nirs4all_benchmarks.public_client")
    reader = Mock()
    module.get_public_run = reader
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return reader


def test_public_scores_preserve_complete_projection_and_options(public_reader, monkeypatch):
    projection = {
        "schema": "arena.project-public-run/v1",
        "execution": {"status": "completed", "validity_status": None, "oof_enforced": None},
        "identity": {"dataset": {"dataset_fingerprint": None}},
        "scores": [
            {"metric_name": "rmse", "metric_value": 2.5, "partition": "test",
             "score_context": {"aggregation_policy": "per_fold", "standardization": None}},
            {"metric_name": "rmse", "metric_value": 4.0, "partition": "test",
             "score_context": {"aggregation_policy": "pooled", "standardization": None}},
        ],
        "scientific_verification": "not_performed",
        "ranking": "not_evaluated",
        "producer_visibility": "private",
    }
    public_reader.return_value = projection
    private_client = Mock(side_effect=AssertionError("private transport must not be used"))
    monkeypatch.setattr(server, "_client", private_client)

    result = nirs4all.pull_public_scores(
        "https://public.example.test", "a" * 32, timeout=12.5, ca_bundle="/certs/public.pem",
    )

    assert result is projection
    public_reader.assert_called_once_with(
        "a" * 32, server_url="https://public.example.test", timeout=12.5, ca_bundle="/certs/public.pem",
    )
    private_client.assert_not_called()
    assert "pull_public_scores" in nirs4all.__all__


def test_public_scores_forward_default_options(public_reader):
    server.pull_public_scores("http://127.0.0.1:8000", "b" * 32)

    public_reader.assert_called_once_with(
        "b" * 32, server_url="http://127.0.0.1:8000", timeout=60.0, ca_bundle=None,
    )


def test_public_owner_refusal_propagates_without_private_fallback(public_reader, monkeypatch):
    refusal = RuntimeError("publication withdrawn")
    public_reader.side_effect = refusal
    private_client = Mock(side_effect=AssertionError("private transport must not be used"))
    monkeypatch.setattr(server, "_client", private_client)

    with pytest.raises(RuntimeError) as caught:
        server.pull_public_scores("https://public.example.test", "c" * 32)

    assert caught.value is refusal
    private_client.assert_not_called()


def test_optional_reader_absence_refuses_on_use(monkeypatch):
    original_import = builtins.__import__

    def without_public_reader(name, *args, **kwargs):
        if name == "nirs4all_benchmarks.public_client":
            raise ModuleNotFoundError("optional owner unavailable", name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_public_reader)

    with pytest.raises(ImportError, match="nirs4all-benchmarks with public reader support"):
        server.pull_public_scores("https://public.example.test", "d" * 32)


def test_facade_import_does_not_require_optional_clients(monkeypatch):
    original_import = builtins.__import__

    def without_optional_clients(name, *args, **kwargs):
        if name.split(".")[0] in {"nirs4all_benchmarks", "nirs4all_server"}:
            raise AssertionError("facade import attempted to load an optional client")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_optional_clients)

    namespace = runpy.run_path(server.__file__)

    assert callable(namespace["pull_public_scores"])


def test_private_score_denial_does_not_call_public_reader(public_reader, monkeypatch):
    refusal = PermissionError("project token required")
    private_client = Mock(side_effect=refusal)
    monkeypatch.setattr(server, "_client", private_client)

    with pytest.raises(PermissionError) as caught:
        server.pull_scores("https://private.example.test")

    assert caught.value is refusal
    private_client.assert_called_once_with("https://private.example.test", None, None, 60.0)
    public_reader.assert_not_called()


class _FakeClient:
    """Records server client calls; never opens a connection."""

    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def upload(self, path):
        self.calls.append(("upload", Path(path).name, Path(path).read_bytes()))
        return {"artifact_id": "f" * 64}

    def process_actions(self, artifact_id, actions):
        self.calls.append(("actions", artifact_id, list(actions)))
        return {"receipts": [{"destination": action["destination"], "status": "completed"} for action in actions]}

    def download_artifact(self, artifact_id, destination):
        self.calls.append(("download", artifact_id, destination))
        return SimpleNamespace(path=Path(destination))

    def arena_run(self, execution_hash):
        self.calls.append(("arena_run", execution_hash))
        return {"run": execution_hash}

    def arena_scores(self, **filters):
        self.calls.append(("arena_scores", filters))
        return {"leaderboard": filters}

    def iter_arena_observations(self, **filters):
        self.calls.append(("observations", filters))
        return iter([{"metric_name": "rmse"}])


@pytest.fixture
def fake_client(monkeypatch):
    calls: list[tuple] = []
    opened: list[tuple] = []

    def factory(url, token, token_file, timeout):
        opened.append((url, token, token_file, timeout))
        return _FakeClient(calls)

    monkeypatch.setattr(server, "_client", factory)
    return calls, opened


class _ExportableResult:
    def __init__(self):
        self.options = None

    def export(self, path, **options):
        self.options = options
        Path(path).write_bytes(b"model-archive")
        return path


def _forbid_benchmarks(monkeypatch):
    original_import = builtins.__import__

    def without_benchmarks(name, *args, **kwargs):
        if name.split(".")[0] == "nirs4all_benchmarks":
            raise AssertionError("store-only push imported the Arena adapter")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_benchmarks)


def test_push_results_defaults_to_store_only_without_arena(fake_client, monkeypatch):
    calls, opened = fake_client
    _forbid_benchmarks(monkeypatch)
    result = _ExportableResult()

    reply = nirs4all.push_results(result, "https://store.example.test", "token", chain_id="best")

    assert calls == [("upload", "result.n4a", b"model-archive")]
    assert reply == {"artifact": {"artifact_id": "f" * 64}, "receipts": []}
    assert result.options == {"chain_id": "best"}
    assert opened == [("https://store.example.test", "token", None, 600.0)]


def test_push_results_store_only_forwards_only_explicit_actions(fake_client):
    calls, _opened = fake_client
    actions = [{"destination": "repository", "options": {"profile": "explicit"}}]

    reply = server.push_results(_ExportableResult(), "https://store.example.test", actions=actions)

    assert calls[1] == ("actions", "f" * 64, actions)
    assert reply["receipts"] == [{"destination": "repository", "status": "completed"}]


@pytest.mark.parametrize("options", [{"context": {}}, {"collection": "private"}])
def test_arena_options_require_explicit_ingest(fake_client, options):
    calls, opened = fake_client
    with pytest.raises(ValueError, match="arena_options_require_ingest_arena"):
        server.push_results(_ExportableResult(), "https://store.example.test", **options)
    assert calls == [] and opened == []


def test_push_results_refuses_unknown_ingest_and_non_exportable_results(fake_client):
    calls, opened = fake_client
    with pytest.raises(ValueError, match="unsupported_result_ingest"):
        server.push_results(_ExportableResult(), "https://store.example.test", ingest="repository")
    with pytest.raises(TypeError, match="public export"):
        server.push_results(object(), "https://store.example.test")
    assert calls == [] and opened == []


@pytest.fixture
def arena_adapter(monkeypatch):
    module = ModuleType("nirs4all_benchmarks.adapters.sdk_result")
    seen = {}

    def export_result_scores(result, target, *, context):
        seen.update(result=result, context=context)
        Path(target).write_bytes(b"arena-evidence")
        return SimpleNamespace(path=target, evidence_artifact_ids=["arena-evidence-0"])

    module.export_result_scores = export_result_scores
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return seen


def test_explicit_arena_ingest_requests_arena_actions(fake_client, arena_adapter):
    calls, _opened = fake_client
    result, context = object(), {"task": {"task_type": "regression"}}

    reply = server.push_results(result, "https://arena.example.test", ingest="arena", context=context, collection="trials")

    assert arena_adapter == {"result": result, "context": context}
    assert calls[0] == ("upload", "result.n4a", b"arena-evidence")
    assert calls[1] == ("actions", "f" * 64, [{"destination": "arena", "options": {
        "profile": "arena.export.v2", "evidence_artifact_id": "arena-evidence-0", "collection": "trials"}}])
    assert reply["receipts"] == [{"destination": "arena", "status": "completed"}]


def test_explicit_arena_ingest_with_empty_actions_stores_only(fake_client, arena_adapter):
    calls, _opened = fake_client
    server.push_results(object(), "https://arena.example.test", ingest="arena", actions=[])
    assert [call[0] for call in calls] == ["upload"]


@pytest.mark.parametrize(("options", "message"), [
    ({"chain_id": "best"}, "does_not_accept_model_export_options"),
    ({"collection": "Bad Name"}, "invalid_arena_collection"),
])
def test_arena_ingest_refuses_invalid_options_before_network(fake_client, arena_adapter, options, message):
    calls, opened = fake_client
    with pytest.raises(ValueError, match=message):
        server.push_results(object(), "https://arena.example.test", ingest="arena", **options)
    assert calls == [] and opened == [] and arena_adapter == {}


def test_arena_ingest_without_adapter_raises_clear_import_error(fake_client, monkeypatch):
    calls, opened = fake_client
    monkeypatch.setitem(sys.modules, "nirs4all_benchmarks.adapters.sdk_result", None)
    with pytest.raises(ImportError, match="nirs4all-benchmarks with the SDK result adapter"):
        server.push_results(object(), "https://arena.example.test", ingest="arena")
    assert calls == [] and opened == []


def test_missing_server_client_raises_clear_import_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "nirs4all_server.client", None)
    archive = tmp_path / "model.n4a"
    archive.write_bytes(b"archive")
    with pytest.raises(ImportError, match=r"nirs4all-server\[client\]"):
        server.push_archive(archive, "https://store.example.test")


def test_fetch_archive_and_pull_scores_use_owner_client(fake_client, tmp_path):
    calls, _opened = fake_client
    destination = tmp_path / "copy.n4a"

    assert server.fetch_archive("a" * 64, destination, "https://store.example.test") == destination
    assert server.pull_scores("https://store.example.test", dataset="corn") == {
        "items": [{"metric_name": "rmse"}], "next_cursor": None}
    assert server.pull_scores("https://store.example.test", mode="leaderboard", metric="rmse") == {"leaderboard": {"metric": "rmse"}}
    assert server.pull_scores("https://store.example.test", execution_hash="b" * 64) == {"run": "b" * 64}
    assert [call[0] for call in calls] == ["download", "observations", "arena_scores", "arena_run"]
    with pytest.raises(ValueError, match="unsupported_score_pull_mode"):
        server.pull_scores("https://store.example.test", mode="public")
    with pytest.raises(ValueError, match="execution_score_pull_filter_conflict"):
        server.pull_scores("https://store.example.test", mode="leaderboard", execution_hash="b" * 64)


def test_server_functions_are_lazy_public_exports():
    for name in server.__all__:
        assert name in nirs4all.__all__
        assert getattr(nirs4all, name) is getattr(server, name)
