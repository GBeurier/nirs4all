# Scientific guarantees of a run

This page says what happens to your samples during a run: which rows fit what,
how the scores are computed, how the best model is chosen, what the test rows are
used for, and what a saved archive contains.

It applies to the runs that DAG-ML executes. Examples are `nirs4all.run` in Python,
`nirs4all_run_pipeline` in R, and `runPipeline` in Node.js and MATLAB/Octave. The
portable runner (`run_portable_pipeline`) works in a simpler way, described
[at the end](#the-portable-runner).

<!-- Evidence is cited in comments after each statement. Paths starting with
dag-ml/ are relative to https://github.com/GBeurier/dag-ml, paths starting with
nirs4all/ to https://github.com/GBeurier/nirs4all, other paths to this repository.
SRC = dag-ml/crates/dag-ml-core/src. -->

## Words used on this page

| Word | Meaning |
| --- | --- |
| Fold | One split of the training data into rows that fit and rows that validate. |
| Out-of-fold (OOF) prediction | The prediction of a row by a model that did not see it. |
| Candidate | One complete pipeline with fixed parameters. |
| Refit | The last fit of the winning candidate, on all training rows. |
| Test rows | Rows you declared as test. They are outside the folds. |

## Which rows fit what

| Step | Rows used to fit |
| --- | --- |
| Preprocessing, feature selection and model, in fold *k* | Training rows of fold *k* |
| Target scaling, in fold *k* | Training rows of fold *k* |
| Second-level model of a stack | OOF predictions of the first-level models |
| Final refit of the whole pipeline | All training rows |
| Any fit | Never the test rows |

<!-- fold fits: SRC/runtime/tests/data_views.rs campaign_data_bindings_create_fold_train_views -->
<!-- refit: SRC/runtime/tests/data_views.rs campaign_refit_data_bindings_create_full_train_views -->
<!-- test rows separate: SRC/runtime/tests/data_views.rs data_edge_keeps_attested_external_test_separate_from_fit_and_validation, refit_issues_an_attested_external_test_companion_view -->
<!-- same fits in Python, R, Octave and Node when test values change: tests/parity/workflows/fit_scope.py (cases heldout, grouped, target_refit) -->
<!-- stacking: SRC/runtime/tests/oof_edges.rs, SRC/oof.rs rejects_train_predictions_as_training_features -->

Every step is fitted again in every fold. A scaler is never fitted once on the
whole dataset and shared between the folds.

A few details:

- **Groups.** With a group splitter, all rows of a group stay on the same side of
  each fold.
  <!-- SRC/fold.rs group_kfold_keeps_groups_out_of_train_validation_overlap -->
- **Repeated scans.** When you declare which scans belong to the same specimen
  (`repetition` in Python, `origin_ids` in a Core request), they stay on the same
  side of each fold. Folds that you give yourself are refused if they separate
  them. Without this declaration, the scans of one leaf can be in training and in
  validation, and the score is too good. The library cannot guess it.
  With the Core functions (R, MATLAB/Octave, JavaScript, `nirs4all_core`), you can
  declare groups, specimens and origins together. Rows that share any of them stay on
  the same side of every fold, also in the inner folds of a stack. If a group holds
  samples A and B, and B and C come from one specimen, then A, B and C stay together.
  The default folds are refused for such data. Give `fold_ids`, a list of `folds`, or a splitter that
  keeps the rows together. `run` and `tune` accept no folds, so they refuse data in
  which rows share a specimen or an origin: use a pipeline.
  <!-- nirs4all-core 19b74ee: bindings/python/tests/test_route_validity.py test_declared_folds_follow_every_relation, test_stack_meta_model_sees_only_nested_oof; bindings/rust/nirs4all/tests/methods_native_linear_pipeline.rs declared_groups_do_not_hide_a_unit -->
  <!-- tests/parity/workflows/fit_scope.py case grouped, refusals cross_fold and cross_test; probe of nirs4all.run with KFold(3) on 12 leaves x 4 scans: 0 shared leaves per fold with repetition, 12 without -->
- **Augmented rows.** They are made from training rows only and never validate or
  give OOF predictions. An augmented copy cannot be on the other side of the fold
  from its original.
  <!-- SRC/relation.rs augmentation_origin_cannot_cross_train_validation_boundary; SRC/runtime/tests/sample_exclusion.rs cv_augmented_train_predictions_are_fold_declared_and_never_oof -->
- **Excluded rows.** An exclusion filter removes rows from the fits. These rows
  are still predicted and scored in validation, so a filter cannot improve the
  score by hiding difficult samples.
  <!-- SRC/runtime/tests/sample_exclusion.rs fit_view_spec_drops_excluded_samples_while_validation_keeps_them -->
- **Missing targets.** A row without a target does not train, does not validate and
  is not scored. It can still be predicted.
  <!-- SRC/runtime/tests/sample_exclusion.rs target_missing_samples_never_train_validate_or_score_but_stay_predictable -->
- **Fitting outside the training rows.** Unsupervised steps can use more rows only
  when the recipe asks for it explicitly. The choice is recorded with the run.
  <!-- SRC/runtime/tests/data_views.rs all_observations_fit_scope_is_explicit_and_visible_in_cv_and_refit_views, campaign_data_bindings_require_unsafe_flags_for_full_train_cv_views -->

## How out-of-fold predictions are assembled

Rows are joined by sample identity, never by position.
<!-- SRC/oof.rs aligns_oof_by_sample_id_not_position; SRC/aggregation.rs reduce_predictions_across_folds -->

The validation score of a candidate is computed once, on all OOF predictions
together. It is not the mean of the fold scores. The two values are close, but not
equal.
<!-- SRC/runtime/tests/native_scoring.rs cross_fold_validation_reports_scores_the_oof_average -->

When a row is validated several times, for example with repeated or shuffled
splits, its predictions are averaged first. For classes, the mean of the class
probabilities decides. The folds vote when the model gives no probabilities.
A row that is never validated has no out-of-fold prediction and is not in the score.
<!-- SRC/aggregation.rs cross_fold_reduction_concats_disjoint_and_averages_shared; SRC/oof.rs producer_oof_coverage_resampled_allows_multiply_validated_sample; SRC/metrics.rs reduce_classification_folds -->

In a stack, the second-level model needs an OOF prediction for every training row.
If some are missing, the refit is refused, unless the recipe says to skip it.
<!-- SRC/runtime/tests/oof_edges.rs requires_oof_prediction_edge_refit_rejects_incomplete_oof_coverage, requires_oof_prediction_edge_refit_skips_incomplete_oof_when_explicit -->

The result tables contain these rows:

| `fold_id` | What it is |
| --- | --- |
| `0`, `1`, ... | One fold model. |
| `avg` in validation | The assembled OOF predictions. Its score chooses the winner. |
| `avg` in training | The mean of all fold models on the training rows. Most of these models were fitted on the row, so this is not a validation score. |
| `avg` in test | The mean of the fold models on the test rows. |
| `w_avg` in test | The same mean, weighted by the validation score of each fold model. For an error such as RMSE, the weight is one divided by the error. |
| `final` | The refitted model, which is the one you export. |

<!-- avg in training: probe of nirs4all.run, KFold(4) and Ridge on 40 rows, against the mean of four direct scikit-learn fits: 3e-7 -->
<!-- avg and w_avg on test: SRC/metrics.rs cross_fold_test_reports, validation_score_weights -->

## How the winner is chosen

1. Every candidate runs on the same folds.
2. Candidates are ranked on their validation score. The default metric is RMSE for
   regression and balanced accuracy for classification.
3. The best one wins and is fitted again. The others are not, unless you ask to
   refit more than one.

<!-- SRC/runtime/tests/variant_selection.rs select_best_variant_by_cv_picks_lowest_oof_rmse_variant, select_best_variant_by_cv_picks_highest_accuracy_variant -->

A candidate without a finite score cannot win: the ranking is refused. Scores that
come from different sets of validation rows are not compared.
<!-- SRC/selection.rs select_candidate; nirs4all/nirs4all/workspace/store.py query_top_chains, IncomparableValidationError -->

**Equal scores.** The choice is always the same for the same recipe, but the rule
depends on how you wrote the candidates:

- separate models, or alternatives listed in `_or_`: the first one you declared;
- a tuning study: the earliest trial;
- a parameter grid of one model, or the candidates of `run_pipeline`: the order of an
  internal identifier, which is not the order of your list.

If two settings can give exactly the same score, for example class counts on a small
dataset, compare their scores yourself and pick the simpler one.
<!-- declared order: nirs4all/nirs4all/pipeline/dagml/result.py _select_operator_candidate. identifier and trial order: SRC/selection.rs compare_scores, test selects_lowest_metric_with_deterministic_tie_break -->

When there is no validation, there is no winner. A comparison of several models
without folds reports each model and selects none.
<!-- SRC/runtime/tests/variant_selection.rs select_best_variant_by_cv_no_targets_returns_none; nirs4all/tests/integration/pipeline/test_merge_strategies.py -->

The validation score of a winner is optimistic, because the same rows were used to
choose it. Report the test score, or use nested cross-validation.

## What the refit uses

The refit fits every step of the winning pipeline again on all training rows, with
the winning parameters. With a declared validation holdout, it uses the training
rows only, and the holdout rows stay out.

After a splitter that makes one single split, such as Kennard-Stone, the refit of a DSL
recipe uses all training rows. `refit_scope: holdout_train` keeps the reserved rows out of
the refit. A list of `steps`, the older form of `run_pipeline`, always keeps them out.
<!-- probe, 40 rows, test_size 0.25: nirs4all.run with ShuffleSplit(1) or Kennard-Stone fits 30 then 40 rows; nirs4all_core.run_pipeline with splitters.kennard_stone fits 30 then 30 -->
<!-- SRC/runtime/tests/nested_stacking.rs holdout_refit_readers_keep_holdout_rows_out_of_every_refit_fit; nirs4all/docs/source/user_guide/data/loading_data.md "Declare a Validation Holdout" -->

With `refit=False`, or with its equivalent in the other languages, there is no
final model to export.

## What the test rows are used for

Test rows are predicted and scored after the fits. They are used for nothing else.
Changing the test targets changes the test score. It does not change the winner,
its parameters or its predictions.
<!-- tests/parity/workflows/fit_scope.py case heldout, compare(): selected variant and refit state are identical -->

## What an archive guarantees

A `.n4a` file is a sealed container. Core checks the size and the SHA-256 of each
member before it is used. A changed, truncated or incomplete file is refused.
<!-- bindings/rust/nirs4all/tests/n4a_owned.rs valid_size_corruption_refuses_at_crc_then_at_raw_sha_with_repaired_crc; n4a_unbounded.rs truncated_file_refuses_and_verified_reader_reports_eof; n4a_exchange.rs tampered_bytes_future_schema_and_hostile_manifests_are_refused -->

- **Prediction never fits.** The archive contains the fitted state of the refit.
  Prediction applies it.
  <!-- docs/PARITY.md, native .n4a actions and native snapshot exchange with FIT disabled -->
- **Rows keep their identity.** Reordering the new samples reorders the predictions
  and nothing else, for models that treat each row alone.
  <!-- bindings/python/tests/test_methods_fit_scopes.py test_replay_permutation_only_moves_predictions_and_keeps_native_source_pointer -->
- **Retraining is a new run.** It fits the recipe on the data you give. The old
  archive does not change.
- **A transfer has no score.** `mode: transfer` keeps the fitted preprocessing and fits
  the model on all the rows you give. Keep other samples to test it.
  <!-- bindings/rust/nirs4all/tests/n4a_transfer.rs, conformance/scenarios/host.transfer.*.yaml -->
- **Reading is not executing.** Every SDK can list the contents of an archive. To
  predict, the SDK must support its model. A scikit-learn model needs Python, and an
  R model needs R. See the [archive compatibility page](N4A_COMPATIBILITY.md).

An archive does not prove who wrote it. Archives with Python or R objects can run
code when they are loaded, so open only the ones you trust. The checks also cannot
tell you that the model is good for your new samples.

## What is refused

A run stops with an error instead of giving a doubtful result in these cases:

| Situation | Evidence |
| --- | --- |
| A sample is in training and in validation of the same fold | <!-- SRC/fold.rs fold_validation_rejects_overlap --> `fold_validation_rejects_overlap` |
| An inner fold of a nested validation contains rows of the outer validation | <!-- SRC/fold.rs --> `nested_cv_validation_refuses_inner_sample_from_outer_validation` |
| Predictions on training rows are used as features of another model | <!-- SRC/oof.rs --> `rejects_train_predictions_as_training_features` |
| The same row has two different targets in the validation data | <!-- SRC/runtime/tests/native_scoring.rs --> `combine_validation_targets_rejects_conflicting_ground_truth` |
| OOF predictions of different candidates are mixed | <!-- SRC/runtime/tests/native_scoring.rs --> `cross_fold_validation_reports_rejects_cross_variant_mixed_oof` |
| New samples have the same identity as calibration samples | <!-- nirs4all/tests/unit/api/test_calibrate.py --> `test_public_calibrate_rejects_prediction_calibration_sample_overlap` |

The names are automated tests. The first five are in
[DAG-ML](https://github.com/GBeurier/dag-ml), the last one is in the Python SDK.

## Prediction intervals

Split conformal intervals use the errors on calibration rows. With *n* rows and a
coverage *c*, the half-width is the error of rank *ceil((n + 1) c)*. If this rank is
larger than *n*, the interval is infinite. This means that there are too few
calibration rows.
<!-- dag-ml SRC/conformal.rs exact_rank_matches_frozen_standard_coverages, unbounded_metrics_keep_coverage_and_tag_measurements_unavailable -->

The coverage holds on average, for samples that resemble the calibration samples.
Calibration rows must not have been used to train the model. When you calibrate a
native archive from its own training record, an overlap is refused. When you give
arrays of targets and predictions, the library cannot know which rows trained the
model, so this check is yours.

`calibrate_predictions` in Python, and the same function in Rust, Octave and Node.js,
takes the predictions of any model with the name of each sample:

- Repeated scans of one sample are not independent. A sample gives one error, the
  largest of its scans, and *n* counts samples. An interval then covers all the scans of
  a new sample together. With `unit`, *n* counts plots or another unit that you name.
- With `group_by`, each group has its own rank and its own half-width. A group that is
  too small for the coverage is refused, or has infinite intervals if you ask for them. A
  new row of a group without calibration is refused.
- With `classes`, the result is a set of classes. The score of a class is the total
  probability of the classes that are more probable (Romano, Sesia and Candès, 2020). The
  most probable class is always in the set, so a set can cover more than you ask.
- Augmented copies are refused. If you give the training samples of the model, an overlap
  gives a warning with its size, and the guarantee is marked `invalidated`. If you do not
  give them, a warning says that nobody checked it.
<!-- bindings/rust/nirs4all/tests/conformal_rows.rs calibration_by_sample_keeps_its_promise_and_calibration_by_scan_does_not, each_group_has_its_own_rank, rows_that_trained_the_model_invalidate_the_guarantee -->
<!-- bindings/rust/nirs4all/tests/methods_artifact_facet_actions.rs owner_derived_context_refuses_physical_and_origin_training_overlap; nirs4all/nirs4all/api/calibrate.py takes arrays without a training record -->

A robustness report (`pipeline_robustness`) measures the model and its intervals on changed
spectra. With `matched_recalibration` and `structural_refit`, the calibration rows have the same
change as the evaluated rows, each with its own draw, and the coverage above holds. With
`clean_frozen`, the calibration saw unchanged spectra. The report then gives the coverage that
it measured, and marks the guarantee `invalidated`.
<!-- nirs4all_core tests/test_pipeline_robustness.py test_each_mode_against_numpy_and_sklearn, test_noise_is_relative_seeded_and_new_for_each_row -->

## The portable runner

`run_portable_pipeline` in `nirs4all_core`, `nirs4all_run_portable_pipeline` in R,
`runPortablePipeline` in MATLAB/Octave and `runBrowserPortablePipeline` in JavaScript
execute a short list of Methods steps, the same way in every language. They use one
split, for example Kennard-Stone or SPXY, or no split at all.

- With a split, candidates are compared on the reserved rows. That score has chosen
  the winner, so it is not an independent test score.
- Without a split, the model is fitted and scored on the same rows. The result says
  `scope = "training"`.
- With equal scores, the first candidate wins.

<!-- docs/PARITY.md "Portable execution and split order"; ties: SRC/runtime/single_holdout_tests.rs ordinal_enumeration_ties_and_selected_closure_are_exact, v2_maximizes_native_accuracy_and_keeps_the_first_ordinal_tie -->

## What the library cannot check

- That repeated measurements of one object are declared as such.
- That test rows were not used in an earlier study to choose the recipe.
- That new samples resemble the training samples.
- That a custom component in Python or R uses only the rows it receives.

[How the SDKs are tested](SDK_TESTING.md) describes the tests behind this page.
