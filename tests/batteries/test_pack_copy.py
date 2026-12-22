"""The declaration in ``pack/`` is a byte copy of the node pack of nirs4all-core."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

COPY = Path(__file__).parent / "pack"
CONFORMANCE = Path(os.environ.get("NIRS4ALL_CONFORMANCE", Path(__file__).resolve().parents[3] / "nirs4all-core" / "conformance"))


def test_pack_is_a_byte_copy_of_the_core_pack():
    source = CONFORMANCE / "batteries"
    if not source.is_dir():
        pytest.skip(f"no node pack at {source}; set NIRS4ALL_CONFORMANCE to nirs4all-core/conformance")

    def files(root: Path) -> dict[str, bytes]:
        names = [root / "nodes.v0.json", root / "hosts" / "python.json", *(root / "fixtures").iterdir()]
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in names}

    expected, copied = files(source), files(COPY)
    assert sorted(copied) == sorted(expected)
    assert [name for name in expected if copied[name] != expected[name]] == []
