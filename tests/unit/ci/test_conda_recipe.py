"""Conda recipes must identify one published SDK cohort."""

import io
import json
import runpy
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/sync_conda_recipe.py"


@pytest.fixture
def recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict]:
    source = ROOT / "conda-forge/meta.yaml"
    path = tmp_path / "meta.yaml"
    path.write_text(source.read_text())
    tool = runpy.run_path(str(SCRIPT))
    monkeypatch.setitem(tool["main"].__globals__, "META_YAML", path)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--sha", tool["read_version"]()])
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(json.dumps({
        "urls": [{"filename": f"nirs4all-{sys.argv[2]}.tar.gz", "digests": {"sha256": "a" * 64}, "packagetype": "sdist", "yanked": False}]
    }).encode()))
    return path, tool


def test_update_pins_release_and_run_ranges_together(recipe: tuple[Path, dict]) -> None:
    path, tool = recipe
    original = path.read_text().replace('set version = "', 'set version = "0.').replace("dag-ml >=", "dag-ml >=99.")
    path.write_text(original)
    tool["main"]()
    updated = path.read_text()
    assert f'{{% set version = "{tool["read_version"]()}" %}}' in updated
    assert "sha256: " + "a" * 64 in updated
    assert "dag-ml >=0.13,<0.14" in updated
    assert "nirs4all-core >=0.11.3,<0.12" in updated
    assert "nirs4all-io >=0.9,<0.10" in updated
    assert updated.split("  run_constrained:")[1] == original.split("  run_constrained:")[1]
    tool["main"]()
    assert path.read_text() == updated


@pytest.mark.parametrize("failure", ["different_release", "missing_dependency", "invalid_digest"])
def test_failed_update_leaves_recipe_unchanged(recipe: tuple[Path, dict], failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path, tool = recipe
    if failure == "different_release":
        monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--sha", "0.0.1"])
    elif failure == "missing_dependency":
        path.write_text(path.read_text().replace("    - dag-ml ", "    - missing-owner "))
    else:
        monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b'{"urls": []}'))
    before = path.read_bytes()
    with pytest.raises(SystemExit) as exc:
        tool["main"]()
    assert exc.value.code != 0
    assert path.read_bytes() == before


def test_recipe_job_uses_the_same_release_as_the_published_package() -> None:
    import yaml

    jobs = yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text())["jobs"]
    recipe_job = jobs["notify-conda-forge"]
    assert "publish-pypi" in recipe_job["needs"]
    checkout, _, prepare, artifact = recipe_job["steps"]
    assert checkout["with"]["ref"] == prepare["env"]["EXPECTED_TAG_SHA"] == "${{ needs.release-preflight.outputs.tag_sha }}"
    assert 'python scripts/sync_conda_recipe.py --sha "$VERSION"' in prepare["run"]
    assert artifact["with"]["path"] == "conda-forge/meta.yaml"
