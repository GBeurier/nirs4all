# Regression pipeline samples

These recipes exercise the Python SDK on the single-source regression data
in `examples/sample_data/regression.yaml`. The loader accepts JSON and YAML.
Some steps require Python controllers. Importing the recipe in an editor
does not establish that it can run on a different host.

| Sample | What to check |
| --- | --- |
| [01](01_basic_regression.yaml) | Compare a fixed PLS model with an integer grid on three shuffled folds. The trial budget covers a subset of the grid. |
| [02](02_feature_augmentation.json) | Generate alternative views with `_or_`, `pick` and `count`. |
| [03](03_sample_augmentation.yaml) | Augment training samples while keeping original validation rows. |
| [04](04_branching_basic.json) | Train several estimators along named preprocessing branches. |
| [05](05_stacking_merge.yaml) | Stack within each branch. Join one PLS, two forest and all three Ridge branch predictions with the PLS branch features. Compare two terminal learners on identical folds. |
| [06](06_generator_syntax.json) | Sample two preprocessing choices and compare 17 estimator settings per choice. |
| [07](07_concat_transform.yaml) | Concatenate transformed views along the feature axis. |
| [08](08_complex_finetune.json) | Tune classical estimators and NICON using grid, random and TPE searches. The sigmoid network uses a scaled response. Requires TensorFlow. |
| [09](09_filters_splits.yaml) | Apply fold-local sample filters and retain validation identities. Use the commented SPXY option to replace KFold. |
| [10](10_complete_all_features.json) | Run two protocols, one with SPXY and sample augmentation and one with nested stacking and tuning. |

## Split and fit scope

Put a split before preprocessing to design it on the original spectra.
Put it after SNV to design it on normalized spectra. A split between
SNV and a scaler sees SNV alone. A fitted transform used for split design
is fitted again on each training fold when preparing model inputs.
SPXY intentionally uses calibration targets as well as spectra for split
design. Keep the external test partition separate.

In sample 09, either YOutlierFilter or SpectralQualityFilter can exclude
a training row. Both models retain the same validation IDs through
`keep_in_oof: true`.

In sample 10, the first protocol holds out 20% with SPXY before adding
two augmented rows per training sample. The second uses three folds.
It combines 20 PCA and 15 SVD features with five out-of-fold predictions.
The two final estimators see the same 40 columns. Compare their validation
scores with each other. The SPXY score measures a different population.
This sample does not train a single stack on augmented rows.

`nirs4all.run()` takes the path of samples 01 to 09. Sample 10 holds a list of two
pipelines, and the path of such a file is refused. Give the list instead:
`nirs4all.run(json.load(open("10_complete_all_features.json"))["pipeline"], dataset)`.

## Run from the repository root

```bash
cd examples/pipeline_samples
python test_all_pipelines.py -p 05_stacking
python test_all_pipelines.py -q
python test_all_pipelines.py -v 2
```

Quick mode reduces work and skips sample 08. The full launcher also
skips sample 08 if TensorFlow is unavailable. Check the per-recipe output
when verifying coverage. To check an editor round trip, compare the
exported step order, parameters and branch selectors with the source
before running the exported recipe.
