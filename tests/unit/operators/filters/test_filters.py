"""The filter base class, the filter made of several filters, and the filter on a metadata column."""

import numpy as np
import pandas as pd
import pytest
from n4m import roles

from nirs4all.operators.filters import CompositeFilter, MetadataFilter, SampleFilter

X = np.random.default_rng(0).random((10, 5))


class _Keep(SampleFilter):
    """Keep the rows of these positions."""

    def __init__(self, rows, tag_name=None):
        super().__init__(tag_name=tag_name)
        self.rows = rows

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def get_mask(self, X, y=None):
        return np.isin(np.arange(len(X)), self.rows)


def test_a_filter_needs_its_get_mask():
    with pytest.raises(TypeError, match="abstract"):
        SampleFilter()  # type: ignore[abstract]


@pytest.mark.parametrize(("mode", "kept"), [("any", [2, 3]), ("all", [0, 1, 2, 3, 4, 5])])
def test_a_composite_joins_the_masks_of_its_fitted_filters(mode, kept):
    members = [_Keep([0, 1, 2, 3]), _Keep([2, 3, 4, 5])]
    composite = CompositeFilter(members, mode=mode).fit(X)
    assert all(member.fitted_ for member in members)
    assert np.flatnonzero(composite.get_mask(X)).tolist() == kept


def test_a_composite_without_a_filter_keeps_all_and_another_mode_is_refused():
    assert CompositeFilter([]).get_mask(X).all()
    with pytest.raises(ValueError, match="mode must be"):
        CompositeFilter(mode="invalid")


def test_a_composite_gives_the_metadata_to_the_filters_that_read_it():
    lot = MetadataFilter("lot", values_to_keep=[1])
    lots = {"lot": np.array([1, 2] * 5)}
    composite = CompositeFilter([CompositeFilter([lot]), _Keep([0, 1, 2, 3])])
    assert np.flatnonzero(composite.get_mask(X, metadata=lots)).tolist() == [0, 2]
    # With metadata rules only, `exclude` removes the rows before the folds.
    assert CompositeFilter([lot, CompositeFilter([lot])]).reads_metadata_only
    assert not composite.reads_metadata_only and not CompositeFilter([]).reads_metadata_only
    assert not CompositeFilter([lot, roles.YOutlierFilter()]).reads_metadata_only


QUALITY = np.array(["good", "bad", "good", None, "ugly"], dtype=object)
HEAT = np.array([20.0, 25.0, np.nan, 35.0, 40.0])


@pytest.mark.parametrize(
    ("rule", "cells", "keep"),
    [
        ({"values_to_exclude": ["bad"]}, QUALITY, [1, 0, 1, 0, 1]),
        ({"values_to_exclude": ["bad", "ugly"]}, QUALITY, [1, 0, 1, 0, 0]),
        ({"values_to_exclude": ["other"], "exclude_missing": False}, QUALITY, [1, 1, 1, 1, 1]),
        ({"values_to_exclude": []}, QUALITY, [1, 1, 1, 0, 1]),
        ({"values_to_keep": ["good"]}, QUALITY, [1, 0, 1, 0, 0]),
        ({"values_to_keep": ["good", None], "exclude_missing": False}, QUALITY, [1, 0, 1, 1, 0]),
        ({"values_to_keep": ["other"]}, QUALITY, [0, 0, 0, 0, 0]),
        ({"values_to_keep": []}, QUALITY, [0, 0, 0, 0, 0]),
        ({"condition": lambda value: value.startswith("g")}, QUALITY, [1, 0, 1, 0, 0]),
        ({"condition": lambda value: value <= 35}, HEAT, [1, 1, 0, 1, 0]),
        ({"values_to_exclude": [25]}, HEAT, [1, 0, 0, 1, 1]),
        ({"values_to_exclude": [25], "exclude_missing": False}, HEAT, [1, 0, 1, 1, 1]),
    ],
)
@pytest.mark.parametrize("table", [dict, lambda columns: pd.DataFrame(columns, dtype=object)], ids=["dict", "table"])
def test_the_rows_that_a_metadata_rule_keeps(rule, cells, keep, table):
    chosen = MetadataFilter("column", **rule)
    assert chosen.fit(X[:5]).get_mask(X[:5], metadata=table({"column": cells})).tolist() == [bool(row) for row in keep]


def test_a_metadata_rule_needs_one_criterion_and_its_column():
    with pytest.raises(ValueError, match="column must be provided"):
        MetadataFilter("", values_to_exclude=["bad"])
    with pytest.raises(ValueError, match="must be provided"):
        MetadataFilter("quality")
    with pytest.raises(ValueError, match="Only one"):
        MetadataFilter("quality", values_to_keep=["good"], values_to_exclude=["bad"])
    rule = MetadataFilter("quality", values_to_exclude=["bad"])
    with pytest.raises(ValueError, match="requires metadata"):
        rule.get_mask(X)
    with pytest.raises(KeyError, match="'quality' not found.*other"):
        rule.get_mask(X, metadata={"other": np.arange(10)})
    with pytest.raises(ValueError, match="'quality' has 3 values for 5 rows"):
        rule.get_mask(X[:5], metadata={"quality": QUALITY[:3]})
    assert isinstance(rule, SampleFilter)
