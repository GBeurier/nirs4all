"""Each method that the migration page from 1.6 names exists in ``n4m`` and takes the parameters of the page."""

import re
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler

PAGE = Path(__file__).parents[2] / "docs/source/migration/python_1_6.md"
TODAY = [row.split(" | ")[1] for row in PAGE.read_text(encoding="utf-8").splitlines() if row.startswith("| `")]
#: The code of the column "Today" that starts with a method, up to what is done with it.
METHODS = sorted({code for cell in TODAY for code in re.findall(r"`((?:roles\.|make_pipeline\(|make_union\()[^`]*)`", cell)})


@pytest.mark.parametrize("code", METHODS)
def test_the_method_of_the_page_exists(code):
    X = np.ones((4, 8))
    code = re.sub(r"\.(fit|fit_transform|run|augment)\(.*$", "", code)
    names = {"roles": roles, "X": X, "X_train": X, "bands": X[0], "make_pipeline": make_pipeline, "make_union": make_union, "StandardScaler": StandardScaler}
    eval(code, names)


def test_the_page_names_many_methods():
    assert len(METHODS) > 100
