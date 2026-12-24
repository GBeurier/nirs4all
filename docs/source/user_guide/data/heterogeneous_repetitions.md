# Heterogeneous Source Repetitions

This page describes the experimental relation pipeline for datasets where each
physical sample has a different number of spectral repetitions per source, for
example `MIR=2`, `RAMAN=3`, and `NIRS=2`.

The legacy `repetition=` option still describes one repetition axis shared by
the loaded feature matrix. It is the right choice when every source is already
aligned row by row. Source-aware repetitions are different: each source has its
own observation table, and nirs4all must first resolve the physical sample key
before building an aligned feature representation.

## Required Blocks

Use `experimental_relation_pipeline: true` to make the relation contract
explicit. The public YAML blocks are:

```yaml
experimental_relation_pipeline: true

repetition_spec:
  sample_id: sample_id
  link_by: sample_id
  target_level: physical_sample
  rep_order: exchangeable
  strict_cardinality: true
  missing_repetition_policy: strict
  missing_source_policy: strict
  sources:
    MIR: {rep_col: rep, expected: 2}
    RAMAN: {rep_col: rep, expected: 3}
    NIRS: {rep_col: rep, expected: 2}

representations:
  - name: per_source_aggregate
    stage: raw_before_preprocessing
    unit_level: sample

reducers:
  - role: score
    axis: unit
    input_level: observation
    output_level: sample
    method: mean

fit_influence:
  mode: auto

meta_features:
  meta_row_domain: sample
  alignment_key: physical_sample_id

refit_slots:
  - slot_id: best_sample
    mode: refit_one
    selection_level: sample
```

The schema preserves these blocks and passes them to the relation helpers. The
loader refuses ambiguous heterogeneous multisource inputs that would otherwise
be treated as positionally aligned features.

## Representation Choices

`per_source_aggregate` reduces each source to a fixed-width sample-level feature
view before normal model training. This is the simplest deployable default and
corresponds to modeling `f(E[x])`.

`per_source_observation` keeps source observations separate and is useful before
late prediction fusion. Branch predictions must then be aligned by
`physical_sample_id`, not by row position.

`cartesian_full` and `cartesian_mc` create derived combo observations. They are
valid when feature-level interactions across sources matter, but require a
bounded `CombinationPlan`, grouped CV by `physical_sample_id` and sample-level
scoring. In the training, every derived row counts 1, see
[Fit Influence](#fit-influence).

`stack_fixed` requires stable ordered repetitions. Use `stack_padded_masked`
when prediction may have missing repetitions or sources and the model can handle
mask/padding features.

## Fit Influence

Fit influence is how much each physical sample counts when the model learns. It
is separate from prediction reduction. By default, every training row has
weight 1. A sample with six combinations counts six times as much as a sample with one.
Folds, final model and trials of a search all do this.

The dataset keys `fit_influence` and `strict_weight_support` have no effect: a
run does not read them, and a warning says so. `FitInfluencePolicy` and
`resolve_fit_influence` only compute weights for your own code.

To give each sample the same total weight, use one of these two ways:

- **A weight column.** Add a metadata column with 1 / number of rows of the
  sample, and declare it on `n4m.roles.WeightedPLS`:

  ```python
  import numpy as np
  from n4m import roles
  from sklearn.model_selection import KFold

  dataset = result.to_spectro_dataset("combinations")  # The materialized table.
  names, row, count = np.unique(result.sample_ids, return_inverse=True, return_counts=True)
  dataset.add_metadata_column("weight", (1 / count[row]).tolist())

  model = {"model": roles.WeightedPLS(n_components=5), "fit_inputs": {"sample_weight": "weight"}}
  nirs4all.run([KFold(5), model], dataset)
  ```

  Use the model alone, after other steps, or after `{"merge": "features"}`. A
  stack, a merge of predictions and a `MetaModel` do not read the column and
  refuse it. `retrain` with `mode="full"` from an `.n4a` file reads the column of
  the new data; the other forms of `retrain` refuse. A scikit-learn model cannot
  read a column.
- **Independent units.** Declare `independent_unit_ids` in a `MultimodalDataset`.
  A run then gives each row the weight 1 / number of rows of its unit, also with
  a scikit-learn model that accepts `sample_weight`. See
  [Multimodal data](multimodal.md).

Reducers still define how predictions are reduced back to the sample level for
scoring, ranking, final prediction, and export.
For `axis: fold`, `axis: model`, and `axis: metric`, the reducer is still a
grouped reduction: nirs4all supplies the appropriate output key, such as
`physical_sample_id`, and applies the declared method within each key.

## Stacking And Missing Sources

For production late fusion, prefer `meta_row_domain: sample`. It gives the meta
model one row per physical sample and keeps missing-source behavior explicit via
`missing_prediction_policy`.

`meta_row_domain: combo` is experimental. It requires an explicit final reducer
from `combo` to `sample`, strict OOF alignment, and a declared fit influence
policy. Validation-final profiles reject `reuse_oof` because it is optimistic.

## Replay And Explainability

Relation-aware runs must carry a `relation_replay_manifest` in exported `.n4a`
bundles. The manifest records staging, representation, reducer, missingness,
stacking, and fit-influence contracts with fingerprints. `BundleLoader` exposes
the loaded manifest as `loader.relation_replay_manifest`.

`RunResult` has the properties `relation_replay_manifest`,
`relation_replay_manifests` and `relation_materialization_manifest`, but a run
does not fill them yet: they are `None` or empty. `PredictResult` carries relation
metadata in `metadata` and exposes the same `relation_replay_manifest`,
`relation_materialization_manifest`, `feature_lineage`, `lineage_warning`, and
`get_feature_lineage(...)` accessors after workspace-chain, bundle, or session
prediction.

When explanations are computed on aggregated or derived features, use
`ExplainResult.explanation_level` and `ExplainResult.feature_lineage` to keep the
scientific meaning visible. A feature aggregated from MIR repetitions should not
be presented as if it were a raw wavelength from one observation.
Use `ExplainResult.get_feature_lineage("MIR:1000")` to inspect the source-level
provenance for one explained feature.
For `stack_padded_masked`, model-space headers include both value columns and
presence-mask columns such as `mask:MIR:1000`. The lineage keeps the source as
`MIR` and marks the mask column with `feature_role: presence_mask`.
For bundle replay, the materialization fingerprint describes the saved model's
feature-space contract; if a freshly materialized dataset carries its own
relation manifest, that dataset manifest takes precedence.

## Minimal Examples

For a step-by-step walkthrough that reads the shipped CSV fixtures, builds a
`RawMultiSourceDataset`, materializes `per_source_aggregate` and
`cartesian_full`, and trains a model on the result, see
{doc}`heterogeneous_repetitions_tutorial`.

See:

- `examples/configs/datasets/heterogeneous_repetitions_per_source_aggregate.yaml`
- `examples/configs/datasets/heterogeneous_repetitions_late_fusion.yaml`
- `examples/configs/datasets/heterogeneous_repetitions_cartesian_full.yaml`
- `examples/configs/datasets/heterogeneous_repetitions_missing_source.yaml`

Sample-config mirrors are also available for test-dataset discovery:

- `examples/sample_configs/datasets/G01_heterogeneous_per_source_aggregate.yaml`
- `examples/sample_configs/datasets/G02_heterogeneous_late_fusion.yaml`
- `examples/sample_configs/datasets/G03_heterogeneous_cartesian_full.yaml`
- `examples/sample_configs/datasets/G04_heterogeneous_missing_source.yaml`
