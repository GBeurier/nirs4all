"""Whether a library is installed, under the name that a user gives it."""

import importlib.util

import pytest

from nirs4all.utils.backend import is_available


@pytest.mark.parametrize("name,expected", [("sklearn", True), ("numpy", True), ("NumPy", True), ("a_package_that_is_not_installed", False)])
def test_an_installed_library_is_available_in_any_case(name, expected):
    assert is_available(name) is expected


@pytest.mark.parametrize("installed", ["torch", None])
def test_pytorch_and_torch_are_one_library(monkeypatch, installed):
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *rest: find("json") if name == installed else None)
    assert [is_available(name) for name in ("torch", "pytorch", "PyTorch")] == [installed is not None] * 3
