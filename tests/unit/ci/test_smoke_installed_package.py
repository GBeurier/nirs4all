"""Release smoke tests refuse Python files left behind by a stale build."""

import importlib.util
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/smoke_installed_package.py"
SPEC = importlib.util.spec_from_file_location("smoke_installed_package", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


@pytest.mark.parametrize("stale", [False, True])
def test_installed_wheel_python_files_must_exist_in_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: bool) -> None:
    source = tmp_path / "source"
    (source / "nirs4all").mkdir(parents=True)
    (source / "nirs4all/__init__.py").write_text("", encoding="utf-8")
    metadata = tmp_path / "nirs4all-1.11.0.dist-info"
    metadata.mkdir()
    records = ["nirs4all/__init__.py,,", "nirs4all/data.json,,"]
    if stale:
        records.append("nirs4all/pipeline/runner.py,,")
    (metadata / "RECORD").write_text("\n".join(records) + "\n", encoding="utf-8")
    monkeypatch.setattr(smoke, "distribution", lambda _: PathDistribution(metadata))
    if stale:
        with pytest.raises(SystemExit, match=r"absent from its source tree:\nnirs4all/pipeline/runner\.py"):
            smoke.check_installed_sdk_sources(source)
    else:
        smoke.check_installed_sdk_sources(source)
