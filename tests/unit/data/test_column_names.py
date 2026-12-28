"""Names belong to the reader, even when they look like column numbers."""

import numpy as np
import pandas as pd
import pytest

from nirs4all_io import column_names, counted_columns


@pytest.mark.parametrize("table, expected, counted", [
    (pd.DataFrame([[1, 2]]), None, True),
    (pd.DataFrame([[1, 2]], columns=[0, 1]), ["0", "1"], False),
    (pd.Series([1], name="protein"), ["protein"], False),
    (pd.Series([1]), None, False),
    (np.array([[1, 2]]), None, False),
])
def test_column_names(table, expected, counted):
    assert column_names(table) == expected
    assert counted_columns(table) is counted
