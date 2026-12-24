# Dataset Configuration Troubleshooting Guide

This guide helps diagnose and resolve common issues when loading NIRS datasets.

## Messages of `nirs4all.run`

| Message | Cause | Solution |
|------|-------------|----------|
| `NA values detected and na_policy is 'abort'` | A cell is empty or is not a number. The delimiter or the decimal separator is often wrong: the message then says which ones the file seems to use | Declare `delimiter` and `decimal_separator` ([scenario 1](#scenario-1-european-csv-format)). For cells that are really empty, see {ref}`handle-missing-values` |
| `Target array contains only NaN values. The dataset has no target` | No target is declared | Add `train_y`, or `target_column` for a column of the feature file |
| `target_column '...' is not in ...` | The name of the column is wrong | Use one of the names that the message lists |
| `Row count mismatch: X(...) Y(...)` | The spectra and the targets have different numbers of rows | Look for missing rows, and check `has_header` for both files |
| `Folder does not exist: ...` or `File does not exist: ...` | A path given to `run` or `predict`, or in the configuration, is wrong | Check the path. A relative path starts at the folder where Python runs |
| `The training rows and the test rows both read their targets from ...` | One targets file is declared for the training rows and the test rows | Give one file for each, with `train_y` and `test_y` |

## Messages of `nirs4all dataset validate`

`validate` reads the configuration without a run.

| Code | Meaning |
|------|-------------|
| `E100` | The structure of the configuration is wrong. The text after the code says what is missing |
| `E900` | Unexpected error while the configuration is read |
| `FILE_NOT_FOUND` | Warning: a file of the configuration does not exist |
| `UNKNOWN_KEY` | Warning: a run ignores this key. Look for a typing error, and compare with {doc}`/reference/configuration` |

**Example - no data source:**
```yaml
# Error: No data source specified. Provide train_x, test_x, files, or sources.
name: my_dataset
```

```yaml
# Fixed
name: my_dataset
train_x: data/spectra.csv
train_y: data/targets.csv
```

---

## Common Scenarios

### Scenario 1: European CSV Format

European CSV files use semicolons as delimiters and commas as decimal separators. The
default is a semicolon and a decimal point:

```yaml
global_params:
  delimiter: ";"
  decimal_separator: ","
```

### Scenario 2: Wavelength Headers with Units

Headers can contain units (e.g., "1100 nm", "4000 cm-1"). Declare the unit:

```yaml
global_params:
  header_unit: nm       # or cm-1
```

### Scenario 3: Sample Replicates

When each sample has several measurements, name the metadata column that identifies the
sample. All measurements of a sample then stay in the same fold, and the scores are also
given for each sample:

```yaml
train_m: data/metadata.csv
repetition: sample_id
aggregate_method: mean
aggregate_exclude_outliers: true
```

All measurements of a sample must be in the training files, or all in the test files.

### Scenario 4: Rows in a Different Order

`train_x`, `train_y` and `train_m` are joined by position: row 1 with row 1. Sort the
files in the same order before the run. To join files by a sample column, see
{doc}`/user_guide/data/heterogeneous_repetitions`.

---

## Validation Workflow

Use the CLI to validate configurations before running pipelines:

```bash
# Validate configuration syntax
nirs4all dataset validate config.yaml

# Inspect data with auto-detection
nirs4all dataset inspect data.csv --detect

# Export normalized configuration
nirs4all dataset export config.yaml -o normalized.yaml

# Compare configurations
nirs4all dataset diff config1.yaml config2.yaml
```

---

## Getting Diagnostic Reports

For a report that a script can read, ask for JSON:

```bash
nirs4all dataset validate config.yaml --format json
```

To see what nirs4all has loaded, print the dataset:

```python
from nirs4all.data import DatasetConfigs

print(DatasetConfigs("config.yaml").get_dataset_at(0))
```

---

## FAQ

**Q: My file loads but wavelengths are wrong**
A: Check `header_unit` matches your data. Use `nirs4all dataset inspect file.csv --detect` to see detected parameters.

**Q: `inspect --detect` finds the right delimiter, but the run does not**
A: `run` does not detect the format. Copy the detected values to `global_params`.

**Q: Aggregation removes too many samples**
A: Remove `aggregate_exclude_outliers`.
