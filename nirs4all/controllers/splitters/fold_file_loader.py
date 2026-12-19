"""
Controller for loading pre-computed fold indices from files.

The parser reads previously saved or user-provided split definitions.
The controller identifies file-based split steps for DAG execution.

Supported file formats:
- CSV: nirs4all standard format (fold_0, fold_1, ... columns with sample IDs)
- CSV: Single column format (sample_id, fold columns)
- JSON: List of fold objects with train/val keys
- YAML: Same structure as JSON
- TXT: Simple index lists (one per line)

Example pipeline usage::

    pipeline = [
        MinMaxScaler(),
        {"split": "workspace/runs/my_run/folds_KFold_seed42.csv"},
        {"model": PLSRegression()}
    ]
"""

from __future__ import annotations

import contextlib
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.steps.parser import ParsedStep

class FoldFileParser:
    """Utility class for parsing fold files in various formats.

    Supports multiple fold file formats:
    - nirs4all CSV: columns `fold_0`, `fold_1`, etc. with sample IDs as rows
    - Assignment CSV: columns `sample_id`, `fold` assigning each sample to a fold
    - JSON: List of dicts with `train` and `val` (or `test`) keys
    - YAML: Same structure as JSON
    - TXT: Simple format with fold indices

    Examples:
        >>> parser = FoldFileParser()
        >>> folds = parser.parse("folds_KFold.csv")
        >>> # Returns: [(train_ids, val_ids), (train_ids, val_ids), ...]
    """

    SUPPORTED_EXTENSIONS = {'.csv', '.json', '.yaml', '.yml', '.txt'}

    def parse(
        self,
        file_path: str | Path,
        format: str | None = None
    ) -> list[tuple[list[int], list[int]]]:
        """Parse a fold file and return fold definitions.

        Args:
            file_path: Path to the fold file.
            format: Optional format hint ('csv', 'json', 'yaml', 'txt').
                   If None, format is auto-detected from extension.

        Returns:
            List of (train_indices, val_indices) tuples.

        Raises:
            FileNotFoundError: If file doesn't exist.
            ValueError: If file format is unsupported or content is invalid.
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"Fold file not found: {path}")

        # Determine format
        if format is None:
            format = self._detect_format(path)

        if format == 'csv':
            return self._parse_csv(path)
        elif format == 'json':
            return self._parse_json(path)
        elif format in ('yaml', 'yml'):
            return self._parse_yaml(path)
        elif format == 'txt':
            return self._parse_txt(path)
        else:
            raise ValueError(f"Unsupported fold file format: {format}")

    def _detect_format(self, path: Path) -> str:
        """Detect file format from extension."""
        suffix = path.suffix.lower()
        if suffix == '.csv':
            return 'csv'
        elif suffix == '.json':
            return 'json'
        elif suffix in ('.yaml', '.yml'):
            return 'yaml'
        elif suffix == '.txt':
            return 'txt'
        else:
            raise ValueError(
                f"Cannot detect fold file format for extension: {suffix}. "
                f"Supported: {self.SUPPORTED_EXTENSIONS}"
            )

    def _parse_csv(self, path: Path) -> list[tuple[list[int], list[int]]]:
        """Parse CSV fold file.

        Supports two formats:
        1. nirs4all format: fold_0, fold_1, ... columns with train sample IDs
           Validation indices are computed as complement.
        2. Assignment format: sample_id, fold columns

        Args:
            path: Path to CSV file.

        Returns:
            List of (train_indices, val_indices) tuples.
        """
        with open(path, encoding='utf-8') as f:
            reader = csv.reader(f)
            headers = next(reader)

            # Detect format based on headers
            if all(h.startswith('fold_') for h in headers):
                # nirs4all format: fold_0, fold_1, etc.
                return self._parse_csv_nirs4all_format(headers, reader)
            elif 'fold' in [h.lower() for h in headers]:
                # Assignment format: sample_id, fold
                return self._parse_csv_assignment_format(headers, list(reader))
            else:
                # Try to parse as nirs4all format anyway
                return self._parse_csv_nirs4all_format(headers, reader)

    def _parse_csv_nirs4all_format(
        self,
        headers: list[str],
        reader
    ) -> list[tuple[list[int], list[int]]]:
        """Parse nirs4all CSV format.

        Format: Each column is a fold, rows contain train sample IDs.
        Validation indices are computed as complement of all other folds.

        Example:
            fold_0,fold_1,fold_2
            0,3,6
            1,4,7
            2,5,8
        """
        n_folds = len(headers)

        # Collect train indices for each fold
        fold_train_indices: list[list[int]] = [[] for _ in range(n_folds)]

        for row in reader:
            for fold_idx, value in enumerate(row):
                if value.strip():
                    with contextlib.suppress(ValueError):
                        fold_train_indices[fold_idx].append(int(value.strip()))

        # Compute all sample IDs
        all_sample_ids = set()
        for indices in fold_train_indices:
            all_sample_ids.update(indices)

        # For each fold, validation = samples NOT in train
        folds = []
        for fold_idx in range(n_folds):
            train_ids = fold_train_indices[fold_idx]
            val_ids = [sid for sid in all_sample_ids if sid not in train_ids]
            folds.append((sorted(train_ids), sorted(val_ids)))

        return folds

    def _parse_csv_assignment_format(
        self,
        headers: list[str],
        rows: list[list[str]]
    ) -> list[tuple[list[int], list[int]]]:
        """Parse CSV with fold assignments per sample.

        Format: sample_id column and fold column.
        Each unique fold value becomes a validation fold.

        Example:
            sample_id,fold
            0,0
            1,1
            2,0
            3,1
        """
        # Find column indices
        header_lower = [h.lower() for h in headers]

        fold_col = None
        sample_col = None

        for idx, h in enumerate(header_lower):
            if h == 'fold':
                fold_col = idx
            elif h in ('sample_id', 'id', 'index', 'sample'):
                sample_col = idx

        if fold_col is None:
            raise ValueError("CSV assignment format requires 'fold' column")

        # If no sample_id column, use row index
        use_row_index = sample_col is None

        # Group samples by fold
        fold_to_samples: dict[int, list[int]] = {}

        for row_idx, row in enumerate(rows):
            fold_value = int(row[fold_col].strip())
            if use_row_index or sample_col is None:
                sample_id = row_idx
            else:
                sample_id = int(row[sample_col].strip())

            if fold_value not in fold_to_samples:
                fold_to_samples[fold_value] = []
            fold_to_samples[fold_value].append(sample_id)

        # Convert to train/val format
        # Each fold: val = samples in this fold, train = all other samples
        all_samples = set()
        for samples in fold_to_samples.values():
            all_samples.update(samples)

        folds = []
        for fold_idx in sorted(fold_to_samples.keys()):
            val_ids = fold_to_samples[fold_idx]
            train_ids = [s for s in all_samples if s not in val_ids]
            folds.append((sorted(train_ids), sorted(val_ids)))

        return folds

    def _parse_json(self, path: Path) -> list[tuple[list[int], list[int]]]:
        """Parse JSON fold file.

        Expected format:
        [
            {"train": [0, 1, 2], "val": [3, 4, 5]},
            {"train": [3, 4, 5], "val": [0, 1, 2]}
        ]
        """
        with open(path, encoding='utf-8') as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("JSON fold file must contain a list of fold objects")

        folds = []
        for fold_obj in data:
            if not isinstance(fold_obj, dict):
                raise ValueError("Each fold must be a dict with 'train' and 'val' keys")

            train = fold_obj.get('train') or []
            val = fold_obj.get('val') or fold_obj.get('test') or []

            folds.append((list(train), list(val)))

        return folds

    def _parse_yaml(self, path: Path) -> list[tuple[list[int], list[int]]]:
        """Parse YAML fold file."""
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "PyYAML is required for parsing YAML fold files. "
                "Install with: pip install pyyaml"
            ) from e

        with open(path, encoding='utf-8') as f:
            data = yaml.safe_load(f)

        if not isinstance(data, list):
            raise ValueError("YAML fold file must contain a list of fold objects")

        folds = []
        for fold_obj in data:
            if not isinstance(fold_obj, dict):
                raise ValueError("Each fold must be a dict with 'train' and 'val' keys")

            train = fold_obj.get('train') or []
            val = fold_obj.get('val') or fold_obj.get('test') or []

            folds.append((list(train), list(val)))

        return folds

    def _parse_txt(self, path: Path) -> list[tuple[list[int], list[int]]]:
        """Parse TXT fold file.

        Simple format: one fold per line, comma-separated indices.
        Odd lines are train, even lines are val.

        Example:
            0,1,2,3,4
            5,6,7,8,9
            5,6,7,8,9
            0,1,2,3,4
        """
        with open(path, encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]

        if len(lines) % 2 != 0:
            raise ValueError(
                "TXT fold file must have even number of lines "
                "(alternating train/val)"
            )

        folds = []
        for i in range(0, len(lines), 2):
            train_line = lines[i]
            val_line = lines[i + 1]

            train = [int(x.strip()) for x in train_line.split(',') if x.strip()]
            val = [int(x.strip()) for x in val_line.split(',') if x.strip()]

            folds.append((train, val))

        return folds

@register_controller
class FoldFileLoaderController(OperatorController):
    """Discover precomputed fold files for a DAG pipeline.

    This controller matches pipeline steps where the 'split' keyword is used
    with a file path (string ending in a supported extension) instead of
    a splitter object.

    Examples:
        >>> # In pipeline
        >>> {"split": "path/to/folds.csv"}
        >>> {"split": "workspace/runs/my_run/folds_KFold_seed42.csv"}
    """

    priority = 9  # Higher priority than CrossValidatorController (10)

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
        """Match steps with 'split' keyword and file path value.

        Returns True if:
        - keyword is 'split', AND
        - operator is a string (file path), AND
        - path has a supported extension (.csv, .json, .yaml, .yml, .txt)
        """
        if keyword != "split":
            return False

        if not isinstance(operator, str):
            return False

        # Check if it looks like a file path
        path = Path(operator)
        return path.suffix.lower() in FoldFileParser.SUPPORTED_EXTENSIONS

    @classmethod
    def use_multi_source(cls) -> bool:
        """Fold loading is a single-source operation."""
        return False

    @classmethod
    def supports_prediction_mode(cls) -> bool:
        """Retain the prediction-mode registry capability."""
        return True

    def execute(
        self,
        step_info: ParsedStep,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: RuntimeContext,
        source: int = -1,
        mode: str = "train",
        loaded_binaries: Any = None,
        prediction_store: Any = None
    ) -> tuple[ExecutionContext, Any]:
        """Refuse local fold-file execution."""
        raise NotImplementedError("Local fold-file execution is no longer supported. Use nirs4all.run with engine='dag-ml'.")
