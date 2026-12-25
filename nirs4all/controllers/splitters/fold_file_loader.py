"""Fold files of a recipe. IO owns their formats and reads them."""

from __future__ import annotations

from typing import Any


def is_fold_file(split: Any) -> bool:
    """Whether the ``split`` of a step names a fold file and not a class."""
    from nirs4all_io import fold_file_format

    return isinstance(split, str) and fold_file_format(split) is not None


class FoldFileParser:
    """The extensions that ``nirs4all.config.validator`` reads. Delete it when the validator calls ``is_fold_file``."""

    SUPPORTED_EXTENSIONS = {".csv", ".json", ".yaml", ".yml", ".txt"}
