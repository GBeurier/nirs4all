"""Read and write `.n4a` files through Core.

`memory_budget_bytes` is the working memory that a call authorizes, and `None` leaves the limits of
the host. It is not a limit on the size of a file. A refusal for the budget, for corruption or for a
changed file is a ``ValueError``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any, BinaryIO, Protocol


def _budget(value: int | None) -> int | None:
    """Validate a caller-declared working-memory budget; Core enforces it."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("memory_budget_bytes must be a non-negative int or None")
    if value < 0:
        raise ValueError("memory_budget_bytes must be a non-negative int or None")
    return value


class N4aMemberStream(Protocol):
    """Read-only binary stream over one member of an :class:`N4aFile`.

    It follows ``io.RawIOBase`` (``read``, ``readinto``, ``readable``), so
    ``io.BufferedReader(stream)`` works; it is not seekable. Bytes returned
    before the end are not yet verified. The call that would deliver the member's
    last byte first checks the whole member against the validated receipt and
    raises ``ValueError`` instead of returning those bytes if it does not match.
    A stream abandoned early has verified nothing: only ``verified`` is trusted.
    """

    @property
    def verified(self) -> bool:
        """``True`` only after the whole member was delivered and matched."""

    @property
    def byte_length(self) -> int:
        """Total member size in bytes."""

    @property
    def remaining(self) -> int:
        """Bytes not yet delivered."""

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` was called."""

    def read(self, size: int | None = None) -> bytes:
        """Up to ``size`` bytes; all remaining bytes when omitted or negative."""

    def readall(self) -> bytes:
        """All remaining bytes, verified."""

    def readinto(self, buffer: bytearray | memoryview) -> int:
        """Fill ``buffer`` with at most one chunk; ``0`` means a verified end."""

    def readable(self) -> bool:
        """Always ``True``."""

    def tell(self) -> int:
        """Bytes delivered so far."""

    def flush(self) -> None:
        """Do nothing on an open read-only stream; raise ``ValueError`` if closed."""

    def close(self) -> None:
        """Release the stream."""

    def __enter__(self) -> N4aMemberStream: ...

    def __exit__(self, *exc: object) -> None: ...


class N4aFile(Protocol):
    """File-backed validated owner-neutral ``.n4a`` container.

    Opening makes one sequential verified pass and keeps only the validated
    index in memory; payload stays on disk, so an archive larger than RAM can be
    inspected, streamed and copied. The file is not locked and nothing is trusted
    from the open: every read hashes the bytes it actually returns, in that one
    pass, and compares them with the validated receipt. A file that changed or
    shrank afterwards is refused with ``ValueError``. Use it as a context manager
    or call :meth:`close`; streams already opened keep their own reference.
    """

    def view(self) -> dict[str, Any]:
        """Readability report; DAG-owned members are read and verified on demand."""

    def manifest_bytes(self) -> bytes:
        """The exact manifest bytes stored in the container."""

    def artifact_member_paths(self, artifact_id: str) -> list[str]:
        """Archive paths of an artifact, ``[]`` for a reference (``KeyError`` if unknown)."""

    def member(self, path: str, *, memory_budget_bytes: int | None = None) -> bytes:
        """One member, verified to its end, materialized as ``bytes`` (``KeyError`` if absent).

        The caller pays this materialization; ``memory_budget_bytes`` overrides the
        handle's budget for this call. Prefer :meth:`open_member` or
        :meth:`copy_member_to` for large members.
        """

    def open_member(self, path: str) -> N4aMemberStream:
        """Open one member as a verified-at-EOF binary stream (``KeyError`` if absent)."""

    def copy_member_to(self, path: str, destination: BinaryIO) -> int:
        """Stream one member into ``destination.write`` and return the byte count.

        Verification happens during this single read. On ``ValueError`` the
        destination already holds unverified bytes and the caller must discard it.
        """

    def copy_archive_to(self, destination: BinaryIO) -> int:
        """Stream the exact archive bytes, checked against the container SHA-256.

        The same discard rule as :meth:`copy_member_to` applies on ``ValueError``.
        """

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` was called."""

    def close(self) -> None:
        """Release the handle; later calls raise ``ValueError``."""

    def __enter__(self) -> N4aFile: ...

    def __exit__(self, *exc: object) -> None: ...


def open_n4a_file(
    path: str | os.PathLike[str], *, memory_budget_bytes: int | None = None
) -> N4aFile:
    """Open and verify a ``.n4a`` file without loading its payload into memory.

    Core's single scanner validates the layout, manifest and every raw size,
    SHA-256 and CRC in one sequential pass and keeps only the index. There is no
    size cap: only ``memory_budget_bytes`` (Core's own working memory, ``None``
    for allocator-only limits) can refuse, and a budget below the streaming
    chunk (4096 bytes) is refused. Any container the Core reader refuses raises
    ``ValueError``; a non-file or missing path raises ``ValueError`` too.
    """
    from . import _native

    return _native.open_n4a_file(  # type: ignore[no-any-return]
        path, memory_budget_bytes=_budget(memory_budget_bytes)
    )


def write_n4a_container(
    manifest_json: str | bytes,
    members: Sequence[tuple[str, bytes]],
    *,
    memory_budget_bytes: int | None = None,
) -> bytes:
    """Write the manifest and all its members to a new container.

    Core derives member sizes and hashes. Duplicate paths, missing members and
    members absent from the manifest are refused.
    The result is materialized as ``bytes`` (admitted against the budget); use
    :func:`write_n4a_file` to write straight to disk.
    """
    from . import _native

    return _native.write_n4a_container(  # type: ignore[no-any-return]
        manifest_json,
        members,
        memory_budget_bytes=_budget(memory_budget_bytes),
    )


def write_n4a_file(
    destination: str | os.PathLike[str],
    manifest_json: str | bytes,
    members: Sequence[tuple[str, bytes | os.PathLike[str]]],
    *,
    base: N4aFile | None = None,
    memory_budget_bytes: int | None = None,
) -> dict[str, Any]:
    """Write a new container straight to ``destination`` and return its receipt.

    Each member is ``(archive_path, bytes)`` or ``(archive_path, os.PathLike)``;
    a path member is read from disk by Core, twice (digest pass, write pass),
    and never held in memory. A source that changes between the passes is
    refused. A ``str`` member is rejected as ambiguous. Semantics otherwise
    match :func:`write_n4a_container`. With ``base``, the members are replacements
    and the original file stays unchanged. Core stages the output and refuses
    an existing destination. The result is Core's final
    receipt, computed while writing and never re-read: ``container_sha256``,
    ``manifest_sha256``, ``byte_length`` and ``members``, a list of
    ``{"path", "byte_length", "sha256"}`` (raw SHA-256 hex) for every stored
    member, including those copied from ``base``.
    """
    from . import _native

    return _native.write_n4a_file(  # type: ignore[no-any-return]
        destination,
        manifest_json,
        members,
        base=base,
        memory_budget_bytes=_budget(memory_budget_bytes),
    )
