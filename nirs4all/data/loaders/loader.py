# dataset_loader.py

import hashlib
import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union, cast

import numpy as np
import pandas as pd

from nirs4all.data._features.feature_constants import AssumedUnit
from nirs4all.data.bands import loaded_bands
from nirs4all.data.config_parser import parse_config

# Import the new loader system
from nirs4all.data.loaders.base import HEADER_IS_DATA, FormatNotSupportedError, LoaderRegistry, apply_na_policy, warn_about_choice
from nirs4all.data.loaders.csv_loader_new import load_csv
from nirs4all.data.signal_type import SignalType, normalize_signal_type

if TYPE_CHECKING:
    from nirs4all.data.relations import NormalizedObservationTable


def _merge_params(local_params, handler_params, global_params):
    """
    Merge parameters from local, handler, and global scopes.

    Parameters:
    - local_params (dict): Local parameters specific to the data subset.
    - handler_params (dict): Parameters specific to the handler.
    - global_params (dict): Global parameters that apply to all handlers.

    Returns:
    - dict: Merged parameters with precedence: local > handler > global.
    """
    merged_params = {} if global_params is None else global_params.copy()
    if handler_params is not None:
        merged_params.update(handler_params)
    if local_params is not None:
        merged_params.update(local_params)
    return merged_params

# Known loading parameter keys that can appear at root level of config
_LOADING_PARAM_KEYS = frozenset({
    'delimiter', 'decimal_separator', 'has_header',
    'na_policy', 'na_fill_config', 'header_unit', 'categorical_mode', 'signal_type',
    'encoding', 'keep_default_na', 'na_values', 'na_filter'
})

def _get_effective_global_params(config: dict[str, Any]) -> dict[str, Any] | None:
    """
    Get effective global params by merging root-level loading params with global_params.

    Root-level params have lowest precedence (global_params overrides them).
    This allows users to write simpler configs like:
        {"x_train": "path.csv", "delimiter": ",", "has_header": True}
    instead of:
        {"x_train": "path.csv", "global_params": {"delimiter": ",", "has_header": True}}

    Parameters:
    - config (dict): The full configuration dictionary.

    Returns:
    - dict or None: Merged params with precedence: global_params > root-level params.
    """
    # Extract known loading params from root level
    root_params = {k: v for k, v in config.items() if k in _LOADING_PARAM_KEYS}

    global_params = config.get('global_params')

    if not root_params and not global_params:
        return None

    # Merge: root_params (lowest) < global_params (higher)
    effective = root_params.copy() if root_params else {}
    if global_params:
        effective.update(global_params)

    return effective if effective else None

# Formats whose readers can leave one column out while they read.
_TEXT_TABLES = ('.csv', '.gz', '.zip', '.tar', '.tgz', '.bz2', '.xz', '.tsv', '.txt', '.xlsx', '.xls')

# Options that choose one table of a file, with the formats that know them.
_TABLE_OPTIONS = {
    'key': ('.npz',),
    'variable': ('.mat',),
    'sheet_name': ('.xlsx', '.xls'),
    'member': ('.zip', '.tar', '.tar.gz', '.tgz', '.tar.bz2', '.tar.xz'),
}

def _feature_params(config: dict[str, Any], path: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Add the target column and the table that the root of the configuration declares. More specific settings win."""
    if config.get("target_column") is not None:
        params = {"target_column": config["target_column"], **params}
    if not isinstance(path, (str, Path)):
        return params
    name = str(path).lower()
    root = {option: config[option] for option, suffixes in _TABLE_OPTIONS.items() if config.get(option) is not None and name.endswith(suffixes)}
    return {**root, **params}

def refuses_missing_targets(config: dict[str, Any], t_set: str) -> bool:
    """Whether the configuration of one partition declares ``na_policy='abort'`` for its targets."""
    params = _merge_params(config.get(f'{t_set}_y_params'), config.get(f'{t_set}_params'), _get_effective_global_params(config))
    return bool(params.get('na_policy') == 'abort')

def _load_file_with_registry(
    file_path: str | Path,
    header_unit: str = "cm-1",
    data_type: str = "x",
    **params: Any,
) -> tuple[pd.DataFrame | None, dict[str, Any], pd.Series | None, list[str], str]:
    """Load a file using the LoaderRegistry for format detection.

    This function provides automatic format detection and loading using
    the registered file loaders. It falls back to CSV loading for unknown formats.

    Args:
        file_path: Path to the file to load.
        header_unit: Unit for headers ('cm-1', 'nm', etc.).
        data_type: Type of data ('x', 'y', or 'metadata').
        **params: Additional loading parameters.

    Returns:
        Tuple of (DataFrame, report, na_mask, headers, header_unit).
    """
    if isinstance(file_path, (np.ndarray, pd.DataFrame, pd.Series)):
        # In-memory and disk inputs share positional alignment. Preserve the
        # historical array NA default; explicitly requested policies still apply.
        if isinstance(file_path, np.ndarray):
            if file_path.ndim not in (1, 2):
                raise ValueError("In-memory input must be one- or two-dimensional")
            frame = pd.DataFrame(file_path.reshape(-1, 1) if file_path.ndim == 1 else file_path)
            prefix = "feature" if data_type == "x" else "meta" if data_type == "metadata" else "target"
            frame.columns = [f"{prefix}_{i}" for i in range(frame.shape[1])]
        else:
            frame = pd.DataFrame(file_path).copy()
            frame.columns = frame.columns.astype(str)
        frame = frame.reset_index(drop=True)
        initial_shape = frame.shape
        na_mask = frame.isna().any(axis=1)
        frame, na_report = apply_na_policy(frame, params.get("na_policy", "ignore"), params.get("na_fill_config"))
        return frame, {"initial_shape": initial_shape, "na_handling": na_report}, na_mask, frame.columns.tolist(), header_unit

    path = Path(file_path) if isinstance(file_path, str) else file_path

    # Try to use the registry for format detection
    try:
        registry = LoaderRegistry.get_instance()
        loader = registry.get_loader(path)
        if path.suffix.lower() in {".parquet", ".pq"}:
            params.pop("encoding", None)
        result = loader.load(
            path,
            header_unit=header_unit,
            data_type=data_type,
            **params,
        )
        # This entrypoint aligns files positionally. Stored DataFrame index
        # labels (e.g. in Parquet) must not accidentally become join keys.
        if result.data is not None:
            if result.report.get("na_handling", {}).get("strategy") == "remove_sample" and result.na_mask is not None:
                result.data = result.data.copy()
                result.data.index = np.flatnonzero(~result.na_mask.to_numpy(dtype=bool))
            else:
                result.data = result.data.reset_index(drop=True)
        return (
            result.data,
            result.report,
            result.na_mask,
            result.headers,
            result.header_unit,
        )
    except FormatNotSupportedError:
        # Fall back to the unified CSV loader for unknown formats
        return cast(tuple[pd.DataFrame | None, dict[str, Any], pd.Series | None, list[str], str], load_csv(file_path, header_unit=header_unit, data_type=data_type, **params))
    except Exception as e:
        # On any other error, try CSV as a fallback
        try:
            return cast(tuple[pd.DataFrame | None, dict[str, Any], pd.Series | None, list[str], str], load_csv(file_path, header_unit=header_unit, data_type=data_type, **params))
        except Exception:
            # If CSV also fails, re-raise the original error
            raise e from None

def _own_name(name: str, position: int) -> bool:
    """Whether a column has a name from the file, not a number or a name that a loader made up."""
    if name in {f"feature_{position}", f"target_{position}"}:
        return False
    try:
        float(name)
    except ValueError:
        return True
    return False


def _warn_about_shared_columns(x_df: pd.DataFrame, x_path: Any, y_df: pd.DataFrame, y_path: Any) -> None:
    """Say that rows are paired by position when both files hold the same column, such as a sample name."""
    named = [name for position, name in enumerate(x_df.columns) if _own_name(name, position)]
    shared = [(name, name) for name in named if name in y_df.columns]
    # The name column can have another title in the target file: same distinct values, possibly in another order.
    numeric = [name for name in named if pd.api.types.is_numeric_dtype(x_df[name])]
    limits = x_df[numeric].agg(["min", "max"]) if numeric else x_df  # Before 3.1, pandas refuses to aggregate no column.
    for column in y_df.columns:
        values = y_df[column]
        if column in named or not pd.api.types.is_numeric_dtype(values) or len(values) != len(x_df) or not values.is_unique:
            continue
        for name in numeric:
            if tuple(limits[name]) == (values.min(), values.max()) and np.array_equal(np.sort(x_df[name]), np.sort(values)):
                shared.append((name, column))
    if not shared:
        return
    rows = x_df.index.intersection(y_df.index)
    different = max(int((x_df.loc[rows, name].astype(str).to_numpy() != y_df.loc[rows, column].astype(str).to_numpy()).sum()) for name, column in shared)
    columns = ", ".join(repr(name) if name == column else f"{name!r} ({column!r} in the targets)" for name, column in shared[:5])
    warnings.warn(
        f"{x_path if isinstance(x_path, (str, Path)) else 'X'} and {y_path if isinstance(y_path, (str, Path)) else 'Y'} both hold {columns}. "
        f"Rows are paired by position, not by this column, and it is read as a feature and as a target. Its values differ on {different} of {len(rows)} rows. "
        "If it names the samples, remove it from both files and put the rows in the same order, or load the folder with DatasetConfigs.from_io, which joins by name.",
        UserWarning, stacklevel=2,
    )


def _warn_about_source_identities(frames: list[pd.DataFrame], paths: list[Any]) -> None:
    """Say that sources are paired by position when a sample column that they share differs."""
    first = frames[0]
    for source, other in enumerate(frames[1:], start=1):
        for position, name in enumerate(first.columns):
            if not _own_name(name, position) or name not in other.columns:
                continue
            left, right = first[name].to_numpy(), other[name].to_numpy()
            # Sample numbers are whole and mostly the same in both sources. Spectral columns are not.
            if not (np.array_equal(left, np.round(left)) and np.array_equal(right, np.round(right))):
                continue
            known = set(left)
            if len(known) < 2 or len(known & set(right)) * 2 <= len(known | set(right)):
                continue
            if different := int((left != right).sum()):
                names = [str(path) if isinstance(path, (str, Path)) else f"source {index}" for index, path in ((0, paths[0]), (source, paths[source]))]
                warnings.warn(
                    f"{names[0]} and {names[1]} both hold {name!r}, and its values differ on {different} of {len(left)} rows. "
                    "The sources are paired by position, not by this column. If it names the samples, put the rows of both files in the same order.",
                    UserWarning, stacklevel=2,
                )


def _names_columns(path: Any) -> bool:
    """Whether the input names its columns. NumPy and MATLAB files hold arrays without names."""
    if isinstance(path, (str, Path)):
        return not str(path).lower().endswith(('.npy', '.npz', '.mat'))
    return isinstance(path, (pd.DataFrame, pd.Series))


def _target_from(y_df: pd.DataFrame, target_column: str, path: Any) -> pd.DataFrame:
    """Return the target column of a loaded table."""
    if target_column not in y_df.columns:
        names = [str(name) for name in y_df.columns]
        shown = ", ".join(names if len(names) <= 10 else [*names[:5], "...", *names[-5:]])
        raise ValueError(f"target_column {target_column!r} is not in {path if isinstance(path, (str, Path)) else 'the table'}. Its columns are: {shown}")
    return y_df.loc[:, [target_column]]


def _split_target(table: pd.DataFrame, y_filter: list[int], na_policy: str | None, na_fill_config: Any, report: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Take the target columns out of a table, then apply ``na_policy`` to the features alone.

    Args:
        table: The table in the column order of the file, to which ``y_filter`` refers.
        y_filter: Positions of the target columns.
        na_policy: The policy that still has to be applied, or None.
        na_fill_config: Fill configuration of the policy.
        report: The report of the loader. It receives the outcome, with column positions of the whole table.

    Returns:
        The features, the targets, and the names of the columns of the table that were kept.
    """
    names = table.columns.tolist()
    y_df = table.iloc[:, y_filter]
    x_df = table.drop(y_df.columns, axis=1)
    if na_policy is None:
        return x_df, y_df, names
    positions = [position for position, name in enumerate(names) if name not in y_df.columns]
    x_df, handling = apply_na_policy(x_df, na_policy, na_fill_config)
    removed = {positions[position]: name for position, name in handling["removed_columns"]}
    report["na_handling"] = {**handling, "removed_columns": [[position, name] for position, name in removed.items()]}
    return x_df, y_df, [name for position, name in enumerate(names) if position not in removed]


def _load_beside_x(path: Any, params: dict[str, Any], x_report: dict[str, Any], x_header_unit: str) -> tuple[pd.DataFrame | None, dict[str, Any], pd.Series | None, list[str], str]:
    """Load targets or metadata. If X has no header row, a file that is one row short has none either."""
    loaded = _load_file_with_registry(path, **params)
    rows = (loaded[1].get("initial_shape") or (None,))[0]
    if x_header_unit == "none" and x_report.get("has_header") is False and "has_header" not in params and rows == x_report["initial_shape"][0] - 1:
        return _load_file_with_registry(path, **{**params, "has_header": False})
    if x_header_unit == "none" and loaded[1].get("has_header") is False and "has_header" not in params and rows == x_report["initial_shape"][0] + 1:
        # pandas writes an array with the names 0, 1, 2... This row of names was read as a sample.
        named = _load_file_with_registry(path, **{**params, "has_header": True})
        if named[3] == [str(index) for index in range(len(named[3]))]:
            return named
    if loaded[1].get("numbered_names") and (rows != x_report["initial_shape"][0] or HEADER_IS_DATA in x_report.get("warnings", ())):
        warn_about_choice(loaded[1], path, HEADER_IS_DATA)
    return loaded


def load_XY(x_path: str, x_filter: Any, x_params: dict[str, Any], y_path: str | None, y_filter: Any, y_params: dict[str, Any], m_path: str | None = None, m_filter: Any = None, m_params: dict[str, Any] | None = None, *, row_info: dict[str, Any] | None = None, with_targets: bool = True) -> tuple[np.ndarray, np.ndarray, Any, list[str], list[str], str, SignalType | None]:
    """
    Load X, Y, and metadata from single paths. For multi-source, this will be called multiple times.

    Parameters:
    - x_path (str): Single path to X data file.
    - x_filter: Filter to apply to X data (not implemented yet).
    - x_params (dict): Parameters for loading X data, including:
        - header_unit: Unit for headers ("cm-1", "nm", "none", "text", "index")
        - signal_type: Signal type ("absorbance", "reflectance", "reflectance%", etc.)
        - delimiter, decimal_separator, has_header, na_policy, etc.
    - y_path (str): Path to the Y data file (can be None).
    - y_filter: Positions of the target columns in the Y file, or in the X file if y_path is None.
      They count the columns of the file, before a missing-value policy removes any.
    - y_params (dict): Parameters for loading Y data.
    - m_path (str): Path to metadata file (can be None).
    - m_filter: Filter to apply to metadata (not implemented yet).
    - m_params (dict): Parameters for loading metadata.
    - row_info (dict): Optional output for original row count, retained indices and spectral bands.
    - with_targets (bool): False for a further source: its ``target_column`` is only left out of X.

    A ``target_column`` in the parameters names the target. It is read from ``y_path``,
    or from the X file without ``y_path``, and it is never a feature.

    Returns:
    - tuple: (x, y, m, x_headers, m_headers, x_header_unit, x_signal_type) where:
        - x, y, m are numpy arrays/DataFrames
        - x_headers, m_headers are lists of column names
        - x_header_unit is the unit string for X headers ("cm-1", "nm", "none", "text", "index")
        - x_signal_type is the signal type (SignalType enum or None for auto-detect)

    Raises:
    - ValueError: If data is invalid or if there are inconsistencies.
    """
    if x_path is None:
        raise ValueError("Invalid x definition: x_path is None")

    x_params = x_params.copy()
    # Set default parameters
    if 'categorical_mode' not in x_params:
        x_params['categorical_mode'] = 'auto'
    if 'data_type' not in x_params:
        x_params['data_type'] = 'x'

    # Extract header_unit from params (default to cm-1)
    x_header_unit = x_params.pop('header_unit', AssumedUnit('cm-1'))

    if x_header_unit == "none":
        # No header row in X: a first row of numbers in the other files is a sample too.
        y_params = {"header_unit": "none", **(y_params or {})}
        m_params = {"header_unit": "none", **(m_params or {})}

    # Extract signal_type from params (default to None for auto-detect)
    x_signal_type_raw = x_params.pop('signal_type', None)
    x_signal_type: SignalType | None = None
    if x_signal_type_raw is not None:
        x_signal_type = normalize_signal_type(x_signal_type_raw)

    target_column = x_params.pop('target_column', None)
    y_params = dict(y_params or {})
    target_column = y_params.pop('target_column', target_column)
    m_params = {name: value for name, value in (m_params or {}).items() if name != 'target_column'}
    if target_column is not None:
        target_column = str(target_column)
        target_path = x_path if y_path is None else y_path
        if not _names_columns(target_path):
            warnings.warn(f"target_column {target_column!r} is not used: {target_path if isinstance(target_path, (str, Path)) else 'the array'} has no column names.", UserWarning, stacklevel=2)
            target_column = None
        elif isinstance(target_path, (pd.DataFrame, pd.Series)) and target_column not in pd.DataFrame(target_path).columns.astype(str):
            warnings.warn(f"target_column {target_column!r} is not used: the DataFrame has no such column.", UserWarning, stacklevel=2)
            target_column = None
        elif y_filter is not None:
            raise ValueError("Declare the target with target_column or with y_filter, not with both")
    if target_column is not None:
        if y_path is None and with_targets:
            # The same file gives the features and the target, each read by its own rules.
            y_path = x_path
            y_params = {name: value for name, value in x_params.items() if name not in ('usecols', 'data_type', 'categorical_mode')}
            y_params['header_unit'] = x_header_unit
        if isinstance(x_path, (str, Path)) and str(x_path).lower().endswith(_TEXT_TABLES) and 'usecols' not in x_params:
            x_params['usecols'] = lambda name: str(name) != target_column

    # These policies change columns. A target in the X table is taken out by position first:
    # it is never dropped or imputed, and its value never fills a band.
    column_policy = None
    if y_path is None and y_filter is not None and x_params.get('na_policy') in ('remove_feature', 'replace'):
        column_policy = x_params['na_policy']
        x_params['na_policy'] = 'ignore'

    # Load X data using format-aware loader
    try:
        x_df, x_report, x_na_mask, x_headers, x_unit = _load_file_with_registry(
            x_path, header_unit=x_header_unit, **x_params
        )
        if x_report.get("error") is not None or x_df is None:
            raise ValueError(f"Failed to load X data from {x_path}: {x_report.get('error', 'Unknown error')}")
    except Exception as e:
        raise ValueError(f"Error loading X data from {x_path}: {str(e)}") from e

    loaded_columns = x_df.columns.tolist()
    if target_column is not None and target_column in x_df.columns:
        x_df = x_df.drop(columns=target_column)

    if x_filter is not None:
        raise NotImplementedError("Auto-filtering not implemented yet")

    initial_rows = x_report["initial_shape"][0]

    # Load Y data
    if y_path is None and y_filter is None:
        # No Y data to extract - create empty Y array with same number of rows as X
        y_df = pd.DataFrame(index=x_df.index)  # Empty DataFrame with matching index
    elif y_path is None:
        # Y is a subset of X
        if not all(isinstance(i, int) for i in y_filter):
            raise ValueError("Invalid y definition: y_filter is not a list of integers")

        if x_df.shape[1] <= max(y_filter):
            raise ValueError(f"Y filter indices {y_filter} exceed X columns ({x_df.shape[1]})")

        # Extract Y from X and remove Y columns from X
        x_df, y_df, loaded_columns = _split_target(x_df, y_filter, column_policy, x_params.get('na_fill_config'), x_report)
    else:
        # Y is in a separate file
        try:
            y_params_copy = y_params.copy()
            if 'categorical_mode' not in y_params_copy:
                y_params_copy['categorical_mode'] = 'auto'
            if 'data_type' not in y_params_copy:
                y_params_copy['data_type'] = 'y'
            # Targets load losslessly, as in nirs4all-io: a missing target is
            # kept (training excludes it) unless the user asked remove_sample;
            # abort still refuses. Targets are never imputed or dropped as columns.
            if y_params_copy.get('na_policy', 'auto') not in ('abort', 'remove_sample'):
                y_params_copy['na_policy'] = 'ignore'

            y_df, y_report, y_na_mask, _, _ = _load_beside_x(y_path, y_params_copy, x_report, x_header_unit)
            if y_report.get("error") is not None or y_df is None:
                raise ValueError(f"Failed to load Y data from {y_path}: {y_report.get('error', 'Unknown error')}")
            if initial_rows != y_report["initial_shape"][0]:
                raise ValueError(f"Row count mismatch: X({initial_rows}) Y({y_report['initial_shape'][0]})")
            if target_column is not None:
                y_df = _target_from(y_df, target_column, y_path)
            # Targets fits one encoder on original training labels and reuses
            # it for held-out labels, instead of retaining file-local codes.
            for column, info in y_report.get("categorical_info", {}).items():
                if column in y_df:
                    y_df[column] = y_df[column].map(dict(enumerate(info["categories"])))
        except Exception as e:
            raise ValueError(f"Error loading Y data from {y_path}: {str(e)}") from e

        _warn_about_shared_columns(x_df, x_path, y_df, y_path)
        if y_filter is not None:
            if not all(isinstance(i, int) for i in y_filter):
                raise ValueError("Invalid y_filter: must be list of integers")
            if y_df.shape[1] <= max(y_filter):
                raise ValueError(f"Y filter indices {y_filter} exceed Y columns ({y_df.shape[1]})")
            y_df = y_df.iloc[:, y_filter]

    # Load metadata if provided
    m_df = pd.DataFrame()
    m_headers: list[str] = []
    if m_path is not None:
        try:
            if m_params is None:
                m_params = {}
            m_params_copy = m_params.copy()
            if 'categorical_mode' not in m_params_copy:
                m_params_copy['categorical_mode'] = 'preserve'  # Keep original types for metadata
            if 'data_type' not in m_params_copy:
                m_params_copy['data_type'] = 'metadata'
            # Metadata permits missing values by default, but participates in
            # joint row removal when that policy is explicitly requested.
            if m_params_copy.get('na_policy') != 'remove_sample':
                m_params_copy['na_policy'] = 'ignore'

            m_df, m_report, m_na_mask, m_headers, _ = _load_beside_x(m_path, m_params_copy, x_report, x_header_unit)

            if m_report.get("error") is not None or m_df is None:
                raise ValueError(f"Failed to load metadata from {m_path}: {m_report.get('error', 'Unknown error')}")
        except Exception as e:
            raise ValueError(f"Error loading metadata from {m_path}: {str(e)}") from e

        if m_filter is not None:
            raise NotImplementedError("Metadata filtering not implemented yet")

        if initial_rows != m_report["initial_shape"][0]:
            raise ValueError(f"Row count mismatch: X({initial_rows}) Metadata({m_report['initial_shape'][0]})")

    # Retain original row identity after independent NA removal. Pair only
    # rows present in every frame, in the original spectrum order.
    common_rows = x_df.index.intersection(y_df.index, sort=False)
    if m_path is not None:
        common_rows = common_rows.intersection(m_df.index, sort=False)
        m_df = m_df.loc[common_rows]
    x_df = x_df.loc[common_rows]
    y_df = y_df.loc[common_rows]
    if row_info is not None:
        targets = [name for name in loaded_columns if name not in x_df.columns] + ([] if target_column is None else [target_column])
        bands = loaded_bands(loaded_columns, x_report, x_header_unit, x_df, targets)
        row_info.update(initial_rows=initial_rows, indices=common_rows, frame=x_df, bands=bands)

    # Update x_headers after potential column removal (if Y was extracted from X)
    x_headers = x_df.columns.tolist()

    # Convert to numpy arrays
    try:
        x = x_df.astype(np.float32).values if not x_df.empty else np.empty((0, x_df.shape[1]), dtype=np.float32)
        y = y_df.values
        # Keep metadata as DataFrame (don't convert to numeric)
        m = m_df if not m_df.empty else None
    except Exception as e:
        raise ValueError(f"Error converting data to numpy arrays: {str(e)}") from e

    return x, y, m, x_headers, m_headers, x_unit, x_signal_type

def _audit_multisource_lengths(config: dict[str, Any], x_arrays: list[np.ndarray], *, original_lengths: list[int] | None = None) -> None:
    """Reject heterogeneous multi-source feature blocks loaded positionally.

    Compares the row count of every loaded source. Equal counts pass through
    (the legacy aligned case is unchanged). Unequal counts raise an actionable
    :class:`~nirs4all.data.relations.RelationValidationError`, tailored by
    whether a ``link_by`` key is declared on the sources.

    Args:
        config: The dataset configuration dict (carries ``_sources`` / link_by).
        x_arrays: The per-source loaded feature arrays.
        original_lengths: Row counts before NA removal, when available.
    """
    from nirs4all.data.relations import audit_source_lengths, parse_relation_config

    lengths = original_lengths if original_lengths is not None else [int(arr.shape[0]) for arr in x_arrays if hasattr(arr, "shape") and arr.ndim >= 1]
    if len(lengths) <= 1:
        return

    relation_config = parse_relation_config(config)
    link_by = relation_config.link_by if relation_config is not None else None

    # The legacy loader can only align positionally; the relation table that owns
    # heterogeneous alignment is materialised via ``materialize_relation_table`` /
    # ``RawMultiSourceDataset`` (phase N2/N3), so relation_mode stays False here and
    # unequal lengths always fail loudly with an actionable, link_by-aware hint.
    audit_source_lengths(lengths, relation_mode=False, link_by=link_by)


def materialize_relation_table(
    config: dict[str, Any],
    source_frames: dict[str, Any],
    *,
    partition: str = "train",
    target_col: str | None = None,
) -> "NormalizedObservationTable | None":
    """Materialise a :class:`NormalizedObservationTable` from per-source frames.

    This is the loader-level seam for the experimental relation pipeline
    (roadmap N2): given the per-source column frames already read from disk (or
    any ``frame[column]`` container -- pandas ``DataFrame``, dict of lists ...)
    and a declared ``repetition_spec`` / ``link_by``, it joins the sources *by
    key* into a validated relation table. Source row order is irrelevant -- only
    the ``link_by`` keys matter -- so shuffled sources are supported and
    heterogeneous sources are never aligned by accident.

    This function is intentionally **additive**: it does not change the legacy
    :func:`handle_data` return contract. Callers in the relation profile invoke
    it explicitly; legacy positional loads never reach it.

    Args:
        config: The dataset configuration dict (carries the relational fields).
        source_frames: Mapping ``source_id -> frame`` where ``frame[column]``
            yields a per-row sequence. Each source must expose the join-key
            column declared by the spec.
        partition: Partition label applied to every produced row.
        target_col: Optional column holding the per-row (sample-level) target,
            shared across sources via the join.

    Returns:
        A validated :class:`~nirs4all.data.relations.NormalizedObservationTable`,
        or ``None`` when no executable ``repetition_spec`` is declared.

    Raises:
        RelationValidationError: If the declared join is not executable (missing
            key column, divergent / non-unique ids, missing source ...).
    """
    from nirs4all.data.relations import (
        SourceObservations,
        build_relation_table,
        parse_relation_config,
    )

    relation_config = parse_relation_config(config)
    if relation_config is None or relation_config.spec is None:
        return None

    spec = relation_config.spec
    sources = []
    for source_id in sorted(source_frames):
        frame = source_frames[source_id]
        source_spec = spec.source_spec(source_id)
        # Targets are sample-level: a `link_by`-shared target may live on a single
        # source. Only extract it where the column actually exists; the join
        # propagates it to the physical sample (and thus its other sources).
        effective_target = target_col if (target_col is not None and target_col in frame) else None
        sources.append(
            SourceObservations.from_frame(
                source_id,
                frame,
                sample_col=spec.join_key,
                rep_col=source_spec.rep_col,
                target_col=effective_target,
            )
        )
    return build_relation_table(spec, sources, partition=partition)


def _reject_unloadable_relation_config(config: dict[str, Any]) -> None:
    """Refuse experimental source-aware relation configs in the legacy loader.

    The legacy positional loader concatenates per-source feature blocks by row
    position. It cannot execute the experimental source-aware relation pipeline
    (``experimental_relation_pipeline`` / ``repetition_spec`` declared together
    with multiple ``sources``): such a config exposes no top-level feature matrix,
    so the legacy path would otherwise yield a silently empty dataset (file
    configs, which keep ``sources``) or an opaque positional-alignment error
    (dict configs, which expand to a ``train_x`` list). Heterogeneous sources are
    joined by key and materialised through :class:`RawMultiSourceDataset` and the
    ``rep_fusion`` pipeline step, never through :class:`DatasetConfigs`.

    Args:
        config: The (legacy-shaped) dataset configuration dict.

    Raises:
        RelationValidationError: If the config opts into the relation pipeline
            (enabled flag or a repetition spec) and declares multiple sources.
    """
    from nirs4all.data.relations import RelationValidationError, parse_relation_config

    relation_config = parse_relation_config(config)
    if relation_config is None or not (relation_config.enabled or relation_config.spec is not None):
        return
    declares_sources = (
        (isinstance(config.get("sources"), list) and len(config["sources"]) > 0)
        or bool(config.get("_sources"))
        or isinstance(config.get("train_x"), list)
        or isinstance(config.get("test_x"), list)
    )
    if not declares_sources:
        return
    raise RelationValidationError(
        "This dataset opts into the experimental source-aware relation pipeline "
        "(experimental_relation_pipeline / repetition_spec) with multiple 'sources', which the legacy "
        "loader cannot materialise: it would align heterogeneous sources by row position or load nothing "
        "at all. Build the relation staging (RawMultiSourceDataset) and materialise a declared "
        "representation with the 'rep_fusion' pipeline step instead of loading this schema through "
        "DatasetConfigs.",
        code="REL-E023",
    )



def _reject_unsupported_positional_options(config: dict[str, Any]) -> None:
    """Reject declarations this loader cannot execute, before caching or mutation.

    Config folds are not materialized here; callers may set validated folds on
    a loaded SpectroDataset, or use a pipeline splitter/FoldFileLoader.
    Key joins remain available through the explicit relation materialization API.
    """
    if config.get("partition") is not None or config.get("partitions") is not None:
        raise ValueError(
            "Dataset-config partition rules are not supported by the positional loader. "
            "Supply separate train_x/train_y and test_x/test_y inputs, or materialize the partitions with IO."
        )
    if config.get("folds") is not None:
        raise ValueError("Dataset-config folds are not supported by the positional loader. Use dataset.set_folds() after loading, or a pipeline splitter/FoldFileLoader.")
    for key in ("shared_targets", "shared_metadata", "targets", "metadata"):
        definitions = config.get(key)
        if not definitions:
            continue
        definitions = definitions if isinstance(definitions, list) else [definitions]
        partitions: set[str] = set()
        for definition in definitions:
            if not isinstance(definition, dict):
                continue
            for option in ("columns", "rows", "link_by"):
                if definition.get(option) is not None:
                    raise ValueError(f"{key}.{option} is not supported by the positional dataset loader. Use explicit inputs or the relation materialization API.")
            for partition in ([definition["partition"]] if definition.get("partition") else ["train", "test"]):
                if partition in partitions:
                    raise ValueError(f"Multiple {key} files for partition '{partition}' are not supported by the positional dataset loader")
                partitions.add(partition)
    for key in ("_sources", "sources", "_variations", "variations", "files"):
        for definition in config.get(key) or []:
            if not isinstance(definition, dict):
                continue
            for item in [definition, *(definition.get("files") or [])]:
                if isinstance(item, dict):
                    for option in ("columns", "rows", "link_by"):
                        if item.get(option) is not None:
                            raise ValueError(f"{key}.{option} is not supported by the positional dataset loader. Use the relation materialization API for key joins.")
    for key, name in (("y", "targets"), ("group", "metadata")):
        files = config.get(f"train_{key}"), config.get(f"test_{key}")
        if not all(isinstance(value, (str, Path)) for value in files) or str(files[0]) != str(files[1]):
            continue
        spectra = config.get("train_x"), config.get("test_x")
        if all(value is not None for value in spectra) and str(spectra[0]) != str(spectra[1]):
            raise ValueError(
                f"The training rows and the test rows both read their {name} from {files[0]}, from its first row. "
                f"Give one {name} file for each: [{{'path': ..., 'partition': 'train'}}, {{'path': ..., 'partition': 'test'}}]."
            )

def handle_data(config, t_set, *, bands=None):
    """
    Handle data loading for a given dataset type (train, test).
    Supports both single-source and multi-source datasets.

    Parameters:
    - config (dict): Data configuration dictionary.
    - t_set (str): The dataset type ('train', 'test').
    - bands (list[SourceBands]): Optional output for the spectral bands of each source, with those that a missing-value policy removed.

    Returns:
    - tuple: (x, y, m, x_headers, m_headers, x_header_unit, x_signal_type) where:
        - x is numpy array or list of arrays
        - y is numpy array
        - m is DataFrame or None (metadata)
        - x_headers is list of column names or list of lists for multi-source
        - m_headers is list of metadata column names
        - x_header_unit is string or list of strings for multi-source ("cm-1", "nm", "none", "text", "index")
        - x_signal_type is SignalType or list of SignalType for multi-source (None for auto-detect)
    """
    if config is None:
        raise ValueError(f"Configuration for {t_set} dataset is None")

    if not isinstance(config, dict):
        raise ValueError(f"Invalid config type for {t_set}: {type(config)}")

    # Experimental source-aware relation configs are not loadable by the legacy
    # positional loader; fail loudly instead of returning an empty dataset.
    _reject_unloadable_relation_config(config)
    _reject_unsupported_positional_options(config)

    # Get effective global params (includes root-level loading params)
    effective_global_params = _get_effective_global_params(config)

    # Get paths
    x_path = config.get(f'{t_set}_x')
    y_path = config.get(f'{t_set}_y')
    m_path = config.get(f'{t_set}_group')  # Metadata uses 'group' key

    x_filter = config.get(f'{t_set}_x_filter')
    y_filter = config.get(f'{t_set}_y_filter')
    m_filter = config.get(f'{t_set}_group_filter')

    # Handle multi-source X data
    if isinstance(x_path, list):
        if not x_path:
            raise ValueError("Feature sources must be a nonempty list")
        declared_params = config.get(f'{t_set}_x_params')
        if isinstance(declared_params, list) and len(declared_params) != len(x_path):
            raise ValueError("Per-source parameter count must match feature source count")
        x_arrays = []
        headers_arrays = []
        header_units = []
        signal_types = []
        source_rows: list[dict[str, Any]] = []
        y_array = None
        m_data = None
        m_headers = []

        # Check if we have per-source params
        x_params_config = config.get(f'{t_set}_x_params')

        for i, single_x_path in enumerate(x_path):
            # Determine params for this source
            if isinstance(x_params_config, list) and i < len(x_params_config):
                # Per-source params provided
                source_x_params = _merge_params(x_params_config[i], config.get(f'{t_set}_params'), effective_global_params)
            elif isinstance(x_params_config, dict):
                # Check if dict contains list of units or signal_types for multi-source
                source_params = x_params_config.copy()

                # Handle header_unit list
                if 'header_unit' in x_params_config and isinstance(x_params_config['header_unit'], list):
                    if i < len(x_params_config['header_unit']):
                        source_params['header_unit'] = x_params_config['header_unit'][i]
                    else:
                        source_params['header_unit'] = AssumedUnit("cm-1")

                # Handle signal_type list
                if 'signal_type' in x_params_config and isinstance(x_params_config['signal_type'], list):
                    if i < len(x_params_config['signal_type']):
                        source_params['signal_type'] = x_params_config['signal_type'][i]
                    else:
                        source_params['signal_type'] = None

                source_x_params = _merge_params(source_params, config.get(f'{t_set}_params'), effective_global_params)
            else:
                # No params or unsupported format
                source_x_params = _merge_params(None, config.get(f'{t_set}_params'), effective_global_params)

            source_x_params = _feature_params(config, single_x_path, source_x_params)
            y_params = _merge_params(config.get(f'{t_set}_y_params'), config.get(f'{t_set}_params'), effective_global_params)
            m_params = _merge_params(config.get(f'{t_set}_group_params'), config.get(f'{t_set}_params'), effective_global_params)

            try:
                row_info: dict[str, Any] = {}
                # For multi-source, only the first source should handle Y and metadata extraction
                if i == 0:
                    x_single, y_array, m_data, x_headers, m_headers, x_unit, x_sig_type = load_XY(
                        single_x_path, x_filter, source_x_params,
                        y_path, y_filter, y_params,
                        m_path, m_filter, m_params, row_info=row_info
                    )
                else:
                    # For additional sources, don't extract Y or metadata
                    x_single, _, _, x_headers, _, x_unit, x_sig_type = load_XY(
                        single_x_path, x_filter, source_x_params,
                        None, None, y_params,
                        None, None, None, row_info=row_info, with_targets=False
                    )

                x_arrays.append(x_single)
                headers_arrays.append(x_headers)
                header_units.append(x_unit)
                signal_types.append(x_sig_type)
                source_rows.append(row_info)
            except Exception as e:
                raise ValueError(f"Error loading X source {i} from {single_x_path}: {str(e)}") from e

        # Guardrail (roadmap N0): multi-source feature blocks are concatenated by
        # row position downstream, which only holds when every source has the
        # same number of rows. Heterogeneous repetitions (e.g. MIR=2N/RAMAN=3N)
        # must be joined via a declared relation plan (experimental, phase N3),
        # not loaded by accident as positionally-aligned sources.
        # Original lengths must agree before NA filtering. Then remove the
        # union of missing rows from every source and shared targets/metadata.
        _audit_multisource_lengths(config, x_arrays, original_lengths=[rows["initial_rows"] for rows in source_rows])
        common_rows = source_rows[0]["indices"]
        for rows in source_rows[1:]:
            common_rows = common_rows.intersection(rows["indices"], sort=False)
        for i, rows in enumerate(source_rows):
            positions = rows["indices"].get_indexer(common_rows)
            x_arrays[i] = x_arrays[i][positions]
            if i == 0:
                if y_array is not None:
                    y_array = y_array[positions]
                if m_data is not None:
                    m_data = m_data.iloc[positions]
        _warn_about_source_identities([rows["frame"].loc[common_rows] for rows in source_rows], x_path)
        if bands is not None:
            bands.extend(rows["bands"] for rows in source_rows)

        return x_arrays, y_array, m_data, headers_arrays, m_headers, header_units, signal_types
    else:
        # Single source
        x_params = _feature_params(config, x_path, _merge_params(config.get(f'{t_set}_x_params'), config.get(f'{t_set}_params'), effective_global_params))
        y_params = _merge_params(config.get(f'{t_set}_y_params'), config.get(f'{t_set}_params'), effective_global_params)
        m_params = _merge_params(config.get(f'{t_set}_group_params'), config.get(f'{t_set}_params'), effective_global_params)
        single_row_info = {}
        loaded = load_XY(x_path, x_filter, x_params, y_path, y_filter, y_params, m_path, m_filter, m_params, row_info=single_row_info)
        if bands is not None:
            bands.append(single_row_info["bands"])
        return loaded
