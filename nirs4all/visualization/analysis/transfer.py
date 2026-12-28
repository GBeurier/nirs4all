"""What preprocessings change in the geometry of some datasets. Core and Methods compute every number."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


class PreprocPCAEvaluator:
    """Compare preprocessings by the principal components of the spectra, without a target.

    Two tables answer two questions. ``df_``: does a preprocessing keep the structure of a dataset? ``cross_dataset_df_``:
    how far are two datasets, for example of two instruments, before and after it? A distance is in the unit of the
    spectra, so a preprocessing that divides all values by 10 also divides it by 10: compare preprocessings with
    values of the same size.

    Args:
        r_components: Principal components that hold the structure of a dataset.
        knn: Neighbours of the trustworthiness. A dataset needs more than twice as many samples.

    Examples:
        >>> evaluator = PreprocPCAEvaluator().fit({"A": a, "B": b}, {"SNV": {"A": snv_a, "B": snv_b}})
        >>> evaluator.df_.sort_values("trustworthiness", ascending=False)
        >>> chart("preprocessing_planes", evaluator)
    """

    def __init__(self, r_components: int = 10, knn: int = 10) -> None:
        self.r_components = r_components
        self.knn = knn

    def fit(self, raw_data: Mapping[str, Any], pp_data: Mapping[str, Mapping[str, Any]]) -> PreprocPCAEvaluator:
        """Compare ``pp_data``, ``{preprocessing: {dataset: X}}``, with ``raw_data``, ``{dataset: X}``.

        The rows of a dataset are the same samples in the same order everywhere.
        """
        from nirs4all_core._charts import compare_preprocessings

        self._comparison: dict[str, Any] = compare_preprocessings(
            {name: np.asarray(x, dtype=float) for name, x in raw_data.items()},
            {name: {dataset: np.asarray(x, dtype=float) for dataset, x in data.items()} for name, data in pp_data.items()},
            components=self.r_components,
            neighbors=self.knn,
        )
        names = {"preprocessing": "preproc", "explained_raw": "evr_raw", "explained_preprocessed": "evr_pre", "components": "r_used"}
        self.df_ = pd.DataFrame(self._comparison["measures"]).rename(columns=names)
        rows = self._comparison["distances"]
        raw = {tuple(row["datasets"]): row for row in rows if row["preprocessing"] is None}
        table = []
        for row in rows:
            if row["preprocessing"] is None:
                continue
            before = raw[tuple(row["datasets"])]
            line = {"dataset_1": row["datasets"][0], "dataset_2": row["datasets"][1], "preproc": row["preprocessing"]}
            for name, key in (("centroid_dist", "centroid"), ("spread_dist", "spread"), ("subspace_angle", "grassmann")):
                line |= {f"{name}_raw": before[key], f"{name}_pp": row[key]}
            for key in ("centroid", "spread"):
                line[f"{key}_improvement"] = 1 - row[key] / before[key] if before[key] else np.nan
            table.append(line)
        self.cross_dataset_df_ = pd.DataFrame(table)
        return self

    def get_cross_dataset_summary(self, metric: str = "centroid_improvement") -> pd.DataFrame:
        """The mean and deviation over the pairs of datasets, the best preprocessing first.

        ``metric`` is ``centroid_improvement`` or ``spread_improvement``: the part of the raw distance that is gone.
        """
        if self.cross_dataset_df_.empty:
            raise ValueError("a distance between datasets needs two datasets in raw_data and pp_data")
        groups = self.cross_dataset_df_.groupby("preproc")
        parts = {f"{name}_improv_{how}": groups[f"{name}_improvement"].agg(how) for name in ("centroid", "spread") for how in ("mean", "std")}
        parts |= {f"{name}_dist_pp": groups[f"{name}_dist_pp"].mean() for name in ("centroid", "spread")}
        return pd.DataFrame(parts).reset_index().sort_values(metric.replace("improvement", "improv_mean"), ascending=False)

    def to_dict(self) -> dict[str, Any]:
        """The numbers that the charts ``preprocessing_planes``, ``preprocessing_measures`` and ``dataset_distances`` draw."""
        return self._comparison
