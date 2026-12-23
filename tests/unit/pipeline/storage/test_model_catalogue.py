"""The host may choose how many models the catalogue reads."""


import pytest

from nirs4all.pipeline.storage.model_catalogue import read_model_catalogue
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore


def test_model_bound_is_an_optional_host_choice(tmp_path):
    with WorkspaceStore(tmp_path):
        pass
    assert read_model_catalogue(tmp_path, max_models=None) == []
    assert read_model_catalogue(tmp_path, max_models=1_000_000) == []
    with pytest.raises(ValueError, match="max_models"):
        read_model_catalogue(tmp_path, max_models=0)
