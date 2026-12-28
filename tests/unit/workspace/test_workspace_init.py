"""The active workspace follows the environment."""

import os
from pathlib import Path

import nirs4all as ws


class TestGetActiveWorkspace:

    def test_set_replaces_the_environment_value(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(tmp_path / "env_dir"))
        explicit = tmp_path / "explicit_dir"
        ws.set_active_workspace(explicit)
        assert ws.get_active_workspace() == explicit.resolve()

    def test_env_var_used_when_no_explicit_set(self, tmp_path, monkeypatch):
        env_path = tmp_path / "from_env"
        monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(env_path))
        assert ws.get_active_workspace() == env_path

    def test_default_is_cwd_workspace_when_nothing_set(self, monkeypatch):
        monkeypatch.delenv("NIRS4ALL_WORKSPACE", raising=False)
        expected = Path.cwd() / "workspace"
        assert ws.get_active_workspace() == expected

    def test_multiple_calls_return_same_path(self, tmp_path):
        ws.set_active_workspace(tmp_path)
        assert ws.get_active_workspace() == ws.get_active_workspace()

# ---------------------------------------------------------------------------
# set_active_workspace()
# ---------------------------------------------------------------------------

class TestSetActiveWorkspace:

    def test_accepts_string_path(self, tmp_path):
        ws.set_active_workspace(str(tmp_path))
        assert ws.get_active_workspace() == tmp_path.resolve()

    def test_accepts_path_object(self, tmp_path):
        ws.set_active_workspace(tmp_path)
        assert ws.get_active_workspace() == tmp_path.resolve()

    def test_sets_env_variable(self, tmp_path):
        ws.set_active_workspace(tmp_path)
        assert os.environ.get("NIRS4ALL_WORKSPACE") == str(tmp_path.resolve())

    def test_resolves_relative_paths(self):
        ws.set_active_workspace("some/relative/path")
        result = ws.get_active_workspace()
        assert result.is_absolute()

    def test_overwrite_with_new_path(self, tmp_path):
        path1 = tmp_path / "ws1"
        path2 = tmp_path / "ws2"
        ws.set_active_workspace(path1)
        ws.set_active_workspace(path2)
        assert ws.get_active_workspace() == path2.resolve()

# ---------------------------------------------------------------------------
# set_active_workspace() without a path
# ---------------------------------------------------------------------------

class TestResetActiveWorkspace:

    def test_reset_clears_explicit_path(self, tmp_path):
        ws.set_active_workspace(tmp_path)
        ws.set_active_workspace()
        assert ws.get_active_workspace() == Path.cwd() / "workspace"

    def test_reset_removes_env_variable(self, tmp_path):
        ws.set_active_workspace(tmp_path)
        ws.set_active_workspace()
        assert "NIRS4ALL_WORKSPACE" not in os.environ

    def test_get_after_reset_returns_default(self, monkeypatch):
        monkeypatch.delenv("NIRS4ALL_WORKSPACE", raising=False)
        # Explicitly set, then reset
        ws.set_active_workspace("/some/explicit/path")
        ws.set_active_workspace()
        assert ws.get_active_workspace() == Path.cwd() / "workspace"

    def test_reset_is_idempotent(self):
        ws.set_active_workspace()
        ws.set_active_workspace()
        assert ws.get_active_workspace() == Path.cwd() / "workspace"

# ---------------------------------------------------------------------------
# __all__ exports
# ---------------------------------------------------------------------------

class TestWorkspaceModuleExports:

    def test_public_functions_in_all(self):
        for name in ("get_active_workspace", "set_active_workspace"):
            assert name in ws.__all__, f"{name} missing from __all__"

    def test_functions_callable(self):
        assert callable(ws.get_active_workspace)
        assert callable(ws.set_active_workspace)


def test_environment_change_after_setting_workspace(tmp_path, monkeypatch):
    ws.set_active_workspace(tmp_path / "first")
    monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(tmp_path / "next"))
    assert ws.get_active_workspace() == tmp_path / "next"
