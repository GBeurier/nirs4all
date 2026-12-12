"""Optional facade for a remote nirs4all server.

The server client (``nirs4all-server[client]``) and Arena's adapters (``nirs4all-benchmarks``) are optional and
imported lazily, only when a function needs them. ``push_archive`` and ``push_results`` are store-only by default:
nothing is ingested, published or executed unless the caller asks for it explicitly. Arena score ingestion is an
explicit ``push_results(..., ingest="arena")`` opt-in; scientific evidence is adapted by Arena, never reconstructed
here. Model archives may contain fitted state and training data.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import os

__all__ = ["fetch_archive", "pull_public_scores", "pull_scores", "push_archive", "push_results"]


def _client(url: str, token: str | None, token_file: str | os.PathLike[str] | None, timeout: float) -> Any:
    try:
        from nirs4all_server.client import Client
    except ImportError as exc:
        raise ImportError(
            'The server client is not installed. Install it with: pip install "nirs4all-server[client]"'
        ) from exc
    return Client(url, token=token, token_file=token_file, timeout=timeout)


def push_archive(
    path: str | os.PathLike[str],
    url: str,
    token: str | None = None,
    *,
    token_file: str | os.PathLike[str] | None = None,
    actions: Sequence[Mapping[str, Any]] | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Upload an existing ``.n4a`` archive to a nirs4all server, byte for byte.

    Without ``actions`` the server only stores the original and asks Core to inspect it: nothing is published,
    added to Arena/Repository/Datasets or executed. With ``actions`` each listed destination action is requested
    explicitly, for example ``[{"destination": "repository", "options": {"profile": ..., ...}}]``.

    The whole archive is transmitted. It can contain training data and fitted models.

    Args:
        path: Local archive file.
        url: Server base URL (HTTPS, or loopback HTTP).
        token: Project token. Prefer the ``NIRS4ALL_PROJECT_TOKEN`` environment variable or ``token_file``;
            the exact precedence is documented in ``nirs4all_server.client.Client``.
        token_file: Private file holding the token.
        actions: Optional explicit destination actions.
        timeout: Network timeout in seconds per operation.

    Returns:
        ``{"artifact": record, "receipts": [...]}``; ``receipts`` is empty when no action was requested. A refused
        action is a receipt with ``status`` and ``code``, not an exception.
    """
    with _client(url, token, token_file, timeout) as client:
        record = client.upload(path)
        receipts: list[dict[str, Any]] = []
        if actions:
            receipts = list(client.process_actions(record["artifact_id"], actions)["receipts"])
    return {"artifact": record, "receipts": receipts}


def push_results(
    result: Any,
    url: str,
    token: str | None = None,
    *,
    token_file: str | os.PathLike[str] | None = None,
    ingest: str | None = None,
    context: dict[str, Any] | None = None,
    collection: str = "uploads",
    actions: Sequence[Mapping[str, Any]] | None = None,
    timeout: float = 600.0,
    **export_options: Any,
) -> dict[str, Any]:
    """Upload a completed result to a nirs4all server; store-only unless ingestion is requested.

    By default (``ingest=None``) the result's complete model archive is written through its public
    ``export(path, **export_options)`` method and uploaded with :func:`push_archive`: the server stores it and
    asks Core to inspect it. Nothing is ingested into Arena, published or executed unless ``actions`` lists an
    explicit destination action. The archive may contain fitted state and training data. This path needs only
    the optional server client.

    ``ingest="arena"`` is an explicit opt-in. Arena's owner adapter
    (``nirs4all_benchmarks.adapters.sdk_result.export_result_scores``, an optional soft import) writes a
    weights-free score evidence archive, and each exported evidence artifact receives an ``arena.export.v2``
    action in the private ``collection``. An explicit ``actions`` list replaces those actions; ``actions=[]``
    stores the evidence archive only. The adapter decides which results and ``context`` it accepts; its refusals
    propagate before any network client is constructed. No public-release action is implied.

    Args:
        result: An object providing ``export(path, **options)``; for ``ingest="arena"``, a result accepted by
            Arena's adapter.
        url: Server base URL.
        token: Project token (see :func:`push_archive`).
        token_file: Private file holding the token.
        ingest: ``None`` (store only) or ``"arena"`` (explicit Arena score ingestion).
        context: Arena only: explicit scientific declarations forwarded to Arena's adapter.
        collection: Arena only: private Arena collection for the default ingest actions.
        actions: Explicit destination actions. Store-only by default; with ``ingest="arena"`` they replace the
            default ingest actions.
        timeout: Network timeout in seconds per operation.
        **export_options: Store-only path: forwarded to ``result.export`` (for example ``chain_id``).

    Returns:
        Same shape as :func:`push_archive`.

    Raises:
        ImportError: The optional server client, or for ``ingest="arena"`` Arena's adapter, is not installed.
        ValueError: Unsupported ``ingest`` value, or options that do not belong to the selected path.
        TypeError: ``result`` provides no public ``export`` method on the store-only path.
    """
    if ingest not in {None, "arena"}:
        raise ValueError("unsupported_result_ingest")
    if ingest is None and (context is not None or collection != "uploads"):
        raise ValueError("arena_options_require_ingest_arena")
    if ingest == "arena" and export_options:
        raise ValueError("arena_ingest_does_not_accept_model_export_options")
    with tempfile.TemporaryDirectory(prefix="nirs4all-push-") as directory:
        target = Path(directory) / "result.n4a"
        if ingest == "arena":
            if not isinstance(collection, str) or re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", collection) is None:
                raise ValueError("invalid_arena_collection")
            try:
                from nirs4all_benchmarks.adapters.sdk_result import export_result_scores
            except ImportError as exc:
                raise ImportError("Arena ingestion requires nirs4all-benchmarks with the SDK result adapter") from exc
            evidence = export_result_scores(result, target, context=context)
            archive = Path(evidence.path)
            if actions is None:
                actions = [{"destination": "arena", "options": {"profile": "arena.export.v2",
                            "evidence_artifact_id": artifact_id, "collection": collection}}
                           for artifact_id in evidence.evidence_artifact_ids]
        else:
            export = getattr(result, "export", None)
            if not callable(export):
                raise TypeError("result must provide a public export(path) method")
            written = export(target, **export_options)
            archive = Path(written) if written is not None else target
        return push_archive(archive, url, token, token_file=token_file, actions=actions, timeout=timeout)


def fetch_archive(
    artifact_id: str,
    destination: str | os.PathLike[str],
    url: str,
    token: str | None = None,
    *,
    token_file: str | os.PathLike[str] | None = None,
    timeout: float = 600.0,
) -> Path:
    """Download an original archive to a NEW path, verified by SHA-256 and size.

    Args:
        artifact_id: Lowercase SHA-256 artifact identifier.
        destination: Path that must not exist yet.
        url: Server base URL.
        token: Project token (see :func:`push_archive`).
        token_file: Private file holding the token.
        timeout: Network timeout in seconds per operation.

    Returns:
        The destination path.
    """
    with _client(url, token, token_file, timeout) as client:
        return cast(Path, client.download_artifact(artifact_id, destination).path)


def pull_scores(
    url: str,
    token: str | None = None,
    *,
    token_file: str | os.PathLike[str] | None = None,
    timeout: float = 60.0,
    mode: str = "observations",
    execution_hash: str | None = None,
    **filters: Any,
) -> Any:
    """Read exact private observations, or explicitly selected ranked comparisons.

    Requires a token that the Arena owner accepts. A denial raises; there is no anonymous fallback.

    Args:
        url: Server base URL.
        token: Project token (see :func:`push_archive`).
        token_file: Private file holding the token.
        timeout: Network timeout in seconds per operation.
        mode: ``"observations"`` (default) enumerates every raw observation page, including unknown safety
            and historical score sets. ``"leaderboard"`` retains the owner's ranked comparison filters.
        execution_hash: Read one complete contextual run through ``arena_run``; requires observations mode.
        **filters: Owner observation or leaderboard filters, forwarded unchanged. For a raw page use
            ``Client.arena_observations(limit=..., cursor=...)`` directly.

    Returns:
        The owner's JSON reply.
    """
    if mode not in {"observations", "leaderboard"}:
        raise ValueError("unsupported_score_pull_mode")
    if execution_hash is not None and (mode != "observations" or filters):
        raise ValueError("execution_score_pull_filter_conflict")
    with _client(url, token, token_file, timeout) as client:
        if execution_hash is not None:
            return client.arena_run(execution_hash)
        if mode == "leaderboard":
            return client.arena_scores(**filters)
        return {"items": list(client.iter_arena_observations(**filters)), "next_cursor": None}


def pull_public_scores(
    url: str,
    publication_id: str,
    *,
    timeout: float = 60.0,
    ca_bundle: str | None = None,
) -> dict[str, Any]:
    """Read an explicitly selected public Arena run through its owner.

    Args:
        url: Server base URL (HTTPS, or loopback HTTP).
        publication_id: Public publication identifier, distinct from a private execution hash.
        timeout: Network timeout in seconds per operation.
        ca_bundle: Optional PEM certificate authority bundle for HTTPS.

    Returns:
        The complete owner projection unchanged, including execution status, identity,
        score contexts and unknown attestations. Scientific verification remains
        ``not_performed`` and ranking remains ``not_evaluated``.

    Raises:
        ImportError: The optional Arena public reader is unavailable.
        nirs4all_benchmarks.public_client.PublicRunError: The owner refuses the read,
            including when the optional Server public transport is unavailable.
    """
    try:
        from nirs4all_benchmarks.public_client import get_public_run
    except ImportError as exc:
        raise ImportError("Public score reads require nirs4all-benchmarks with public reader support") from exc
    return cast(dict[str, Any], get_public_run(publication_id, server_url=url, timeout=timeout, ca_bundle=ca_bundle))
