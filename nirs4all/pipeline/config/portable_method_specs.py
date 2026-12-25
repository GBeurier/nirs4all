"""Per-method adaptations for shared n4m JSON/YAML recipes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PortableMethodSpec:
    """Python binding and parameter contract for one shared Methods recipe."""

    class_path: str
    defaults: dict[str, Any] = field(default_factory=dict)
    required: frozenset[str] = frozenset()
    validate: Callable[[dict[str, Any]], None] | None = None


def _validate_group_sparse(params: dict[str, Any]) -> None:
    components = params["n_components"]
    groups = params.get("group_assignment")
    if type(components) is not int or not 1 <= components <= 2**31 - 1:
        raise ValueError("portable n4m n_components must be a positive integer")
    if (not isinstance(groups, list) or len(groups) < 2
            or any(type(group) is not int or not 0 <= group <= 2**31 - 1
                   for group in groups)):
        raise ValueError("portable n4m group_assignment must contain at least two nonnegative int32 group IDs")


PORTABLE_METHOD_SPECS: dict[str, PortableMethodSpec] = {
    "n4m.GroupSparsePLS": PortableMethodSpec(
        class_path="n4m.estimators.regression.sparse.GroupSparsePLS",
        defaults={"n_components": 2, "keep_groups": 0, "mode": "regression", "scale": True, "max_iter": 500, "tol": 1e-6},
        required=frozenset({"group_assignment"}),
        validate=_validate_group_sparse,
    ),
}


PORTABLE_ROLE_ALIASES = {
    # Core's distance_splitter recipe identifiers resolve to Methods roles.
    # The qualified class spellings are wire values, never Python imports.
    "splitters.kennard_stone": "splitters.kennard_stone",
    "nirs4all.operators.splitters.KennardStoneSplitter": "splitters.kennard_stone",
    "nirs4all.operators.splitters.splitters.KennardStoneSplitter": "splitters.kennard_stone",
    "n4m.SPXY": "splitters.spxy",
    "splitters.spxy": "splitters.spxy",
    "n4m.AomChainScores": "aom_pop.aom_chain_scores",
    "n4m.LinearRidgeGrid": "aom_pop.linear_ridge_grid",
    "n4m.ComponentwiseBoosting": "models.ensembles.componentwise_boosting",
    "n4m.MBPLSStandardizedSIMPLS": "models.multiblock.mb_pls_standardized_simpls",
    "n4m.KernelRosipalTrejo": "models.pls.kernel_rosipal_trejo",
    "n4m.RidgePLS": "models.regularized.ridge_pls",
    "n4m.SparseSIMPLS": "models.sparse.sparse_simpls",
    "n4m.AxisUnitConversion": "preprocessing.resampling.axis_unit_conversion",
    "n4m.CorrelationWeightedSNV": "preprocessing.scatter.correlation_weighted_snv",
    "n4m.FromKubelkaMunk": "preprocessing.signal_conversion.from_kubelka_munk",
    "n4m.ReflectanceFromReferences": "preprocessing.signal_conversion.reflectance_from_references",
    "n4m.SpliceCorrection": "preprocessing.signal_conversion.splice_correction",
    "n4m.EnplsFs": "selection.enpls_fs",
    "n4m.IntervalSelect": "selection.interval_select",
    "n4m.SPA": "selection.spa",
    "n4m.SwpaPLS": "selection.swpa_pls",
}
