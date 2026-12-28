"""Names belong to the reader, even when they look like column numbers."""

import numpy as np
import pandas as pd
import pytest

from nirs4all_io import column_names


@pytest.mark.parametrize("table, expected", [
    (pd.DataFrame([[1, 2]]), None),
    (pd.DataFrame([[1, 2]], columns=[0, 1]), ["0", "1"]),
    (pd.Series([1], name="protein"), ["protein"]),
    (pd.Series([1]), None),
    (np.array([[1, 2]]), None),
])
def test_column_names(table, expected):
    assert column_names(table) == expected
