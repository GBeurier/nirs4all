"""One replay process per module: it never trains anything."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from ._battery import ReplayProcess


@pytest.fixture(scope="module")
def replay(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ReplayProcess]:
    process = ReplayProcess(tmp_path_factory.mktemp("replay"))
    yield process
    process.close()
