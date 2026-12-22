"""Tests of a workspace reader that keeps its revision while another process writes."""

from inspect import signature

import pytest
from nirs4all_core import open_workspace_experiment

needs_read_at_revision = pytest.mark.skipif(
    "at_revision" not in signature(open_workspace_experiment).parameters,
    reason="The installed nirs4all-core cannot read an earlier revision (no at_revision field)",
)
