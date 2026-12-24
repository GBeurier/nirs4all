"""Stable sample identity for the nirs4all → dag-ml(-data) bridge.

The integer ``sample`` column is an internal storage key. Preserve the declared
row identity from IO when available. Otherwise mint a content-derived ID.
The resolver uses the bidirectional map to look up DAG rows by ID.

Wire ids use ``.`` separators: dag-ml-data ids validate as ``[A-Za-z0-9_.-]`` (≤128
bytes) and **reject** ``:`` (that is dag-ml's graph-id style, not a data id).

The two grains diverge for augmented rows: an augmented child gets its own
``observation_id`` (feature-level, one per stored row) while its ``sample_id`` stays the
origin's grouping key, so the origin-boundary check sees the child grouped with its base.
For a base row the grains coincide (``origin == sample``). ``mint_identity`` covers
augmented rows when run on a dataset that already holds them. Repetitions are the same
divergence (several stored rows share one ``sample_id``) and reuse this machinery.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from functools import cached_property
from numbers import Integral, Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset

_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}\Z")


def validate_data_id(wire: str) -> str:
    """Return ``wire`` if it is a legal dag-ml-data id, else raise ``ValueError``."""
    if not _ID_RE.match(wire):
        raise ValueError(f"invalid dag-ml-data id {wire!r}: must match {_ID_RE.pattern} (alnum + '_.-', no ':', ≤128 bytes)")
    return wire


@dataclass(frozen=True)
class SampleIdentity:
    """One sample's identity grains.

    ``observation_id`` is feature-level (one per stored row); ``sample_id`` is
    target-level (origin-keyed, deduped over repetitions). For the baseline they are
    equal because ``origin == sample`` and there are no repetitions.
    """

    sample_int: int
    origin_int: int
    observation_id: str
    sample_id: str
    augmented: bool


@dataclass(frozen=True)
class IdentityMap:
    """Bidirectional map between SpectroDataset ``sample`` ints and stable wire ids."""

    fingerprint: str
    identities: tuple[SampleIdentity, ...]
    _to_int: dict[str, int] = field(repr=False)
    _to_wire: dict[int, str] = field(repr=False)
    target_missing: tuple[int, ...] = ()
    """Sample ints held outside every CV universe because their selected target is missing."""

    def to_int(self, observation_id: str) -> int:
        """Map a wire ``observation_id`` back to its in-memory ``sample`` int."""
        try:
            return self._to_int[observation_id]
        except KeyError as exc:
            raise KeyError(f"unknown observation_id {observation_id!r}") from exc

    def to_wire(self, sample_int: int) -> str:
        """Map a ``sample`` int to its stable wire ``observation_id``."""
        try:
            return self._to_wire[sample_int]
        except KeyError as exc:
            raise KeyError(f"unknown sample int {sample_int!r}") from exc

    def sample_metadata(self, observation_ids: Sequence[str]) -> dict[str, list[str]]:
        """Name the rows of a prediction, and the origin of each row if one of them is augmented.

        An observed row is its own origin, as in the relation tables.
        """
        ids = list(observation_ids)
        origins = [self._origins.get(name, name) for name in ids]
        return {"physical_sample_id": ids} if origins == ids else {"physical_sample_id": ids, "origin_sample_id": origins}

    @cached_property
    def _origins(self) -> dict[str, str]:
        return {row.observation_id: row.sample_id for row in self.identities if row.augmented}

    def observation_ids(self) -> list[str]:
        """All wire observation ids, in dataset order."""
        return [identity.observation_id for identity in self.identities]


def mint_identity(dataset: SpectroDataset, *, sample_ids: Sequence[str] | None = None) -> IdentityMap:
    """Mint the stable identity map for ``dataset``.

    The per-dataset ``content_hash()`` anchors generated IDs. Declared row IDs
    survive feature transformations. Samples a run holds out for a missing target
    (:func:`~nirs4all.pipeline.dagml.target_missing.isolate_target_missing`)
    keep their ids and are carried as ``target_missing`` for fold-set declaration.
    Dense replay can supply explicit ``sample_ids`` in row order before creating
    the DAG input envelope. Independent augmented checkpoints bind their
    observed rows to the common input. Synthetic observations keep the
    fingerprint of the materialization that produced them.
    """
    fingerprint = dataset.content_hash()
    samples = dataset.index_column("sample", {})
    origins = dataset.index_column("origin", {})
    identities: list[SampleIdentity] = []
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    explicit_ids = dataset.sample_ids if isinstance(dataset, MultimodalSpectroDataset) else None
    declared: dict[int, str] = {}
    if not isinstance(dataset, MultimodalSpectroDataset) and dataset.identity_columns:
        roles = dataset.identity_columns
        role = "observation_id" if "observation_id" in roles or dataset.specimen_column else "sample_id"
        base = [sample for sample, origin in zip(samples, origins, strict=True) if sample == origin]
        for key in roles:
            for sample, value in zip(base, dataset.identity_values(key, base), strict=True):
                if key != role:
                    if not ((isinstance(value, str) and value.strip()) or (isinstance(value, Real) and math.isfinite(value))):
                        raise ValueError(f"Missing declared identity in {key} at storage row {sample}")
                    continue
                if isinstance(value, Integral) and not isinstance(value, bool):
                    value = str(value)
                if not isinstance(value, str) or not _ID_RE.fullmatch(value):
                    raise ValueError(f"Invalid declared identity in {key} at storage row {sample}")
                declared[sample] = value
        if len(set(declared.values())) != len(declared):
            raise ValueError(f"Declared {role} identity must be unique for each observation. Supply a distinct observation_id for repeated samples.")
    if sample_ids is not None:
        if explicit_ids is not None or declared:
            raise ValueError("sample_ids cannot override identities already carried by a dataset")
        if isinstance(sample_ids, (str, bytes, Mapping, Set)):
            raise ValueError("sample_ids must be an ordered sequence of row IDs")
        try:
            names = [str(name) if isinstance(name, Integral) and not isinstance(name, bool) else name for name in sample_ids]
            explicit_ids = tuple(validate_data_id(name) for name in names)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"sample_ids must contain valid string row IDs: {exc}") from exc
        if len(explicit_ids) != len(samples):
            raise ValueError(f"sample_ids length must match the {len(samples)} input rows")
        if len(set(explicit_ids)) != len(explicit_ids):
            raise ValueError("sample_ids must be unique")
    observed: Mapping[int, str] = getattr(dataset, "_dagml_observed_ids", {})

    def wire_id(sample: int) -> str:
        if explicit_ids is not None:
            return validate_data_id(explicit_ids[sample])
        if sample in declared:
            return declared[sample]
        return validate_data_id(observed.get(sample, f"{fingerprint}.s{sample}"))

    for sample_int, origin_int in zip(samples, origins, strict=True):
        observation_id = wire_id(sample_int)
        sample_id = observation_id if sample_int == origin_int else wire_id(origin_int)
        identities.append(SampleIdentity(sample_int, origin_int, observation_id, sample_id, sample_int != origin_int))
    if declared and len({row.observation_id for row in identities}) != len(identities):
        raise ValueError("Declared identity collides with an augmented observation")
    return IdentityMap(
        fingerprint=fingerprint,
        identities=tuple(identities),
        _to_int={identity.observation_id: identity.sample_int for identity in identities},
        _to_wire={identity.sample_int: identity.observation_id for identity in identities},
        target_missing=tuple(getattr(dataset, "_dagml_target_missing", ())),
    )


def mint_replay_identity(dataset: SpectroDataset, sample_ids: Sequence[str] | None) -> IdentityMap:
    """Mint the identity of rows to predict, with the names given by the caller.

    Names that cannot identify each row, such as one specimen name for two scans,
    give a warning. The rows then keep generated IDs, as they do without names.
    """
    if sample_ids is None:
        return mint_identity(dataset)
    try:
        return mint_identity(dataset, sample_ids=sample_ids)
    except ValueError as exc:
        identity = mint_identity(dataset)
        warnings.warn(f"The predicted rows keep generated IDs. {exc}", UserWarning, stacklevel=2)
        return identity
