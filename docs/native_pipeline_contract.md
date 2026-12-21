# Native pipeline JSON contract

Python `run_pipeline`, R `nirs4all_run_pipeline`, Node `runPipeline`, and MATLAB/Octave `runPipeline` transport a public dataset plus a recipe to the native Core CLI. A recipe contains ordered `steps` (method_id, declared role, parameter map) and `candidates` (final model parameter maps). Native Methods resolves catalog identities and DAG executes fold training, OOF selection, full refit, and cold prediction. Transformer and selector state is fitted within each training fold.

The finite qualified CPU corpus starts with raw PLS and standard_scale→Ridge, including complete multiple targets and declared grouped folds. Native catalog classifier dispatch is available; classification corpus and browser generic pipelines are qualified separately. Classification labels outside exact f32 integer representation are refused by IO rather than rounded.

For a single-response stack, use `run_pipeline(dataset, stack=recipe)` in
Python or `runPipeline(dataset, { stack: recipe })` in Node. The stack recipe
contains `method_id`, ordered `bases`, `inner_folds` and `ridge_lambda`.
For example, the following recipe fits two native Ridge bases with distinct
penalties:

```json
{
  "method_id": "models.ensembles.moment_stack",
  "bases": [
    {"method_id": "models.regularized.ridge", "role": "regressor", "params": {"alpha": 0.25}},
    {"method_id": "models.regularized.ridge", "role": "regressor", "params": {"alpha": 16.0}}
  ],
  "inner_folds": 2,
  "ridge_lambda": 0.75
}
```

DAG builds the inner out-of-fold features within each outer training pool.
Methods fits the meta-model to those predictions and persists three refitted
states for this recipe. The resulting `nirs4all.native-stack.v1` JSON supports
the same `NativePipeline` export, load and predict operations. Supply any
recipe-specific fit inputs as `operands=` in Python or `{ operands }` in
Node's options. Retraining takes fresh operands when the recipe needs them.
Both façades refuse requests that supply a stack together with a linear
pipeline. The Core CLI validates the stack recipe and its fit inputs.

Dependent origins and groups require explicitly declared folds. Native IO/DAG validate identity and reject group or origin overlap. Prediction provides explicit fresh sample IDs and executes PREDICT from captured N4ME states without fitting.

Export writes an atomic, non-overwriting JSON file. Its schema is `nirs4all.native-pipeline.v1`, version 1, containing exact config, native TrainingOutcome and portable Package V2. The config is checked against signed campaign recipe metadata; package fingerprints, refit artifact families and outcome links are native-validated before load/export/predict. R, Node and MATLAB preserve package JSON bytes so uint64 fingerprints are never rounded through host JSON numbers. This envelope has its own JSON transport; generic Archive V2/V3 export is a separate qualification profile.

The Node API currently requires a native CLI host; it refuses browser execution. Python, R and MATLAB bindings contain no numerical learning implementation. Arbitrary SDK Python estimators and arbitrary DL weights are outside this contract.

Explicit Methods library paths supplied at training or loading are retained by the in-memory CPU facades for prediction and retraining. A per-call path overrides that runtime. Exported native model JSON contains no host library path; a new host supplies its own runtime when loading.

The new [native n4a actions](n4a_native_actions.md) compose the typed pipeline
producer into canonical containers on a separate byte-facing path. Only that
producer adds reserved schema/relation metadata before owner fingerprinting.
For an admitted numeric IO-backed canonical record that mixes train and test
rows, the complete record is stored unchanged while training, folds, selection
and refit use only the train rows; held-out rows serve prediction only. This is
the admitted canonical contract; qualification stays per profile, operation,
artifact and platform. This transport path scopes the record by the same
contract or refuses it, and no further claim is made for it. See
[native n4a actions](n4a_native_actions.md).
The existing `nirs4all.native-pipeline.v1` request/transport path is retained;
byte-equivalence and runtime qualification remain explicit controller gates.
