# Test Dataset Configurations

This folder contains 35 YAML configurations. Categories A–F exercise 24 successful loads and seven explicit refusals by `DatasetConfigs`, using synthetic files in `../../sample_datasets/`. Category G contains four experimental heterogeneous repetition contracts backed by `../../sample_data/heterogeneous/`.

## Overview

| Category | Count | Description |
|----------|-------|-------------|
| A | 5 | File format & delimiter variations |
| B | 5 | Loading parameters (headers, signal types) |
| C | 5 | File structure variations |
| D | 5 | Partition & split strategies |
| E | 6 | Multi-source & aggregation |
| F | 5 | Task types & feature variations |
| G | 4 | Experimental source-aware repetitions |

---

## Category A: File Format & Delimiters

Basic CSV parsing variations.

| Config | Key Options | Description |
|--------|-------------|-------------|
| `A01_csv_semicolon` | `delimiter: ";"` | Standard semicolon-delimited CSV (default) |
| `A02_csv_comma` | `delimiter: ","` | Comma-delimited CSV |
| `A03_csv_tab` | `delimiter: "\t"` | Tab-separated values (.tsv) |
| `A04_csv_pipe` | `delimiter: "\|"` | Pipe-delimited CSV |
| `A05_csv_european` | `delimiter: ";"`, `decimal_separator: ","` | European format (semicolon + comma decimal) |

---

## Category B: Loading Parameters

Header units, signal types, and encoding options.

| Config | Key Options | Description |
|--------|-------------|-------------|
| `B01_no_header` | `has_header: false`, `header_unit: "index"` | Headerless files with numeric column indices |
| `B02_wavenumber` | `header_unit: "cm-1"` | Wavenumber headers (cm⁻¹) |
| `B03_wavelength` | `header_unit: "nm"`, `signal_type: "absorbance"` | Wavelength headers with absorbance signal |
| `B04_reflectance` | `signal_type: "reflectance%"` | Reflectance percentage signal type |
| `B05_encoding_skiprows` | `encoding: "latin-1"`, `skiprows: 2` | Skip two blank lines before the header |

---

## Category C: File Structures

Different ways to organize dataset files.

| Config | Key Options | Description |
|--------|-------------|-------------|
| `C01_legacy_separate` | `train_x`, `train_y`, `test_x`, `test_y` | Legacy format with separate train/test X/Y files |
| `C02_combined_single` | Single file + `partition.column` | Expected refusal of a dataset-level partition rule |
| `C03_standard_folder` | `Xcal.csv`, `Ycal.csv`, `Xval.csv`, `Yval.csv` | Standard nirs4all folder structure |
| `C04_with_metadata` | `train_group`, `test_group` | Includes metadata/group files |
| `C05_compressed` | `.csv.gz` extension | Gzip-compressed CSV files |

---

## Category D: Partition Strategies

These configurations check explicit refusals by the positional loader.

| Config | Key Options | Description |
|--------|-------------|-------------|
| `D01_column_partition` | `partition.column: partition` | Split based on column values (train/test) |
| `D02_percentage_partition` | `partition.train: 80%`, `partition.shuffle: true` | Random 80/20 split |
| `D03_index_partition` | `partition.train`, `partition.test` | Explicit row indices for train/test |
| `D04_stratified_partition` | `partition.train: 70%`, `partition.stratify: target` | Stratified 70/30 split |
| `D05_custom_folds` | `folds: [...]` | Predefined cross-validation fold assignments |

For C02 and D01–D04 the loader rejects the top-level `partition` rule. Materialize the requested split first and supply separate train/test X and y files. Dropping the rule would risk training on test rows. For D05, load the separate files without `folds`, then attach the validated training indices with `dataset.set_folds()` or use a pipeline splitter.

---

## Category E: Multi-Source & Aggregation

Multi-instrument datasets and sample aggregation.

| Config | Key Options | Description |
|--------|-------------|-------------|
| `E01_dual_source` | `sources: [NIR, MIR]` | Two spectral sources (NIR + MIR) |
| `E02_nir_markers` | `sources: [NIR, markers]` | NIR spectra + auxiliary marker features |
| `E03_shared_targets` | `shared_targets` entries with `path` and `partition` | Both sources share one target file per partition |
| `E04_aggregate_mean` | `repetition: sample_id`, `repetition_method: mean` | Mean aggregation across repeated scans |
| `E05_aggregate_outliers` | `repetition_exclude_outliers: true` | Mean aggregation with outlier exclusion enabled |
| `E06_repeated_classification` | `repetition: sample_id`, `repetition_method: vote` | Three-class voting across repeated scans |

E01–E03 use the same row order in every source, target and metadata file within a partition. Only metadata contains `sample_id`. E01 and E02 supply `train_y` and `test_y` directly.

E04–E06 contain three independently noisy scans per specimen. Each `sample_id` has one target and belongs to exactly one partition. E04 and E05 each contain 16 training specimens and 4 test specimens (48 and 12 scans). E06 contains 48 training specimens and 12 test specimens (144 and 36 scans). The dominant constituent determines the class.

### Multi-Source File Naming

Multi-source datasets use prefixed filenames:
```
E01_dual_source/
├── NIR_train.csv      # Source 1: NIR training spectra
├── NIR_test.csv       # Source 1: NIR test spectra
├── MIR_train.csv      # Source 2: MIR training spectra
├── MIR_test.csv       # Source 2: MIR test spectra
├── Y_train.csv        # Shared targets (training)
├── Y_test.csv         # Shared targets (test)
├── metadata_train.csv # Training metadata
└── metadata_test.csv  # Test metadata
```

---

## Category F: Task Types & Variations

Different ML task types and feature variation modes.

| Config | Key Options | Description |
|--------|-------------|-------------|
| `F01_regression` | `task_type: "regression"` | Continuous target prediction |
| `F02_binary_class` | `task_type: "binary_classification"` | Two-class classification |
| `F03_multiclass` | `task_type: "multiclass_classification"` | Multi-class classification (5 classes) |
| `F04_variations_separate` | `variation_mode: "separate"` | Expected refusal of multiple independent variations in one document |
| `F05_variations_concat` | `variation_mode: "concat"` | Concatenate raw and SNV features into 400 columns |

### Feature Variations

For independent runs, provide one config per variation. For concatenation, F05 uses this structure.

```yaml
variations:
  - name: raw
    description: Raw spectral data
    train_x: X_raw_train.csv
    test_x: X_raw_test.csv
  - name: snv
    description: SNV preprocessed spectra
    train_x: X_snv_train.csv
    test_x: X_snv_test.csv
    preprocessing_applied:
      - type: SNV
        description: Standard Normal Variate
variation_mode: concat
```

---

## Category G: Experimental Source-Aware Repetitions

Relation-contract examples for heterogeneous multisource repetitions. They opt into
`experimental_relation_pipeline: true`, reference `sample_data/heterogeneous/`, and are
validated by relation-table smoke tests.

| Config | Key Options | Description |
|--------|-------------|-------------|
| `G01_heterogeneous_per_source_aggregate` | `per_source_aggregate`, `fit_influence: uniform_rows` | MIR=2, RAMAN=3, NIRS=2 pre-aggregation contract |
| `G02_heterogeneous_late_fusion` | `per_source_observation`, `meta_features.meta_row_domain: sample` | Source-level branches with sample-aligned meta features |
| `G03_heterogeneous_cartesian_full` | `cartesian_full`, `max_combos_per_sample: 12` | Full feature-level combo contract with sample reducers |
| `G04_heterogeneous_missing_source` | `missing_source_policy: impute_declared` | Declared missing-source policy and mask/pad representation |

---

## Usage

### Loading with nirs4all

Run from `examples/` so that paths starting with `sample_datasets/` resolve correctly.

```python
from nirs4all.data import DatasetConfigs

# Load a specific config
configs = DatasetConfigs("sample_configs/datasets/A01_csv_semicolon.yaml")
dataset = configs.get_dataset_at(0)

print(f"Samples: {dataset.num_samples}")
print(f"Features: {dataset.num_features}")
```

### Verification

From the SDK repository root, verify A–F and run the separate Category G tests.

```bash
python -m examples.scripts.verify_test_datasets --verbose
python -m pytest tests/unit/data/test_config_loading.py -k heterogeneous
```

The verifier checks finite X and y values in both partitions, one target column, 48 training rows and 12 test rows (144 and 36 for E06), and 200 features (400 for F05). It reports the seven expected `ValueError` cases separately. An unexpected load or a different error fails verification. Only the four Category G relation contracts are skipped.

To generate new A–F data without overwriting the checked-in fixtures, use a fresh output directory. Each dataset's random stream depends on its name and the seed. Older data generated with process-dependent seeds can differ from a fresh run.

```bash
output=$(mktemp -d)
python -m examples.scripts.generate_test_datasets --seed 42 --output-dir "$output"
python -m examples.scripts.verify_test_datasets --configs-dir "$output/sample_configs/datasets"
```

## Schema Reference

See [DatasetConfigSchema](../../../nirs4all/data/schema/config.py) and the [positional loader](../../../nirs4all/data/loaders/loader.py).
