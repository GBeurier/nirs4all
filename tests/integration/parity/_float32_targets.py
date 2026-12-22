"""Reproduce the float32 regression targets behind frozen SDK 1.10.0 references.

SDK 1.10.0 stored regression targets as float32, so its archived scores and
predictions were measured on float32-rounded targets. The current SDK keeps the
float64 source values. A frozen reference is therefore compared, at its
original tolerance, with a run on a copy whose targets are rounded through
float32. The run on the original files must keep the float64 targets exactly.
"""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from nirs4all.data.config import DatasetConfigs


def _float32_cell(cell: str) -> str:
    try:
        value = float(cell)
    except ValueError:
        return cell
    return repr(float(np.float32(value)))


def float32_target_copy(path: str | Path, tmp_path: Path) -> str:
    """Copy a dataset folder with every numeric target value rounded through float32.

    Args:
        path: Dataset folder whose target files are named ``Y*``.
        tmp_path: Test temporary directory receiving the copy.

    Returns:
        The copied folder, which keeps the source folder name.
    """
    source = Path(path)
    dest = tmp_path / "float32_targets" / source.name
    shutil.copytree(source, dest)
    targets = sorted(dest.glob("Y*"))
    assert targets, f"no target files in {source}"
    for target in targets:
        gzipped = target.suffix == ".gz"
        raw = gzip.decompress(target.read_bytes()) if gzipped else target.read_bytes()
        lines = raw.decode("utf-8").splitlines()
        sep = next((sep for sep in (";", ",", "\t") if sep in lines[0]), None)
        rounded = [sep.join(map(_float32_cell, line.split(sep))) if sep else _float32_cell(line) for line in lines]
        text = ("\n".join(rounded) + ("\n" if raw.endswith(b"\n") else "")).encode("utf-8")
        target.write_bytes(gzip.compress(text, mtime=0) if gzipped else text)
    return str(dest)


def assert_float64_targets(result: Any, path: str | Path, **dataset_kwargs: Any) -> None:
    """Every recorded base-sample ``y_true`` equals the unrounded float64 source target."""
    source = DatasetConfigs(str(path), **dataset_kwargs).get_dataset_at(0)
    ids = [int(sample) for sample in source.index_column("sample", {})]
    y = np.asarray(source.y({})).reshape(len(ids), -1)
    assert y.dtype == np.float64
    assert not np.array_equal(y, y.astype(np.float32)), "the source targets must not be float32-representable"
    by_id = dict(zip(ids, y, strict=True))
    checked = 0
    for row in result.predictions.filter_predictions(load_arrays=True):
        samples = [int(sample) for sample in row["sample_indices"]]
        if not samples:  # rows without sample identities cannot be aligned
            continue
        y_true = np.asarray(row["y_true"]).reshape(len(samples), -1)
        for sample, value in zip(samples, y_true, strict=True):
            if sample in by_id:
                np.testing.assert_array_equal(value, by_id[sample], err_msg=f"{row['partition']} sample {sample}")
                checked += 1
    assert checked, "no recorded target matched a source sample"


def assert_complete_oof_rows(result: Any, path: str | Path, variants: int) -> None:
    """Every row carries its arrays, and each variant's OOF row covers the training pool and yields its score."""
    dataset = DatasetConfigs(str(path)).get_dataset_at(0)
    training = {int(sample) for sample in dataset.index_column("sample", {"partition": "train"})}
    rows = result.predictions.filter_predictions(load_arrays=True)
    assert rows
    assert all(len(row["y_true"]) == len(row["y_pred"]) == len(row["sample_indices"]) > 0 for row in rows)
    oof = [row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == "avg"]
    assert len(oof) == variants
    for row in oof:
        assert sorted(int(sample) for sample in row["sample_indices"]) == sorted(training)
        error = np.asarray(row["y_true"]).reshape(-1) - np.asarray(row["y_pred"]).reshape(-1)
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), row["val_score"], rtol=0, atol=1e-12)
