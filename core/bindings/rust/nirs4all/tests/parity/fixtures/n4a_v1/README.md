# Packaged n4a V1 owner fixtures

DAG-ML 0.13 exported the training outcome and predictor package with execution
bundle V3. Core 0.11 wrote all six containers. The fitted N4MM bytes, predictions
and two-fold OOF scores are unchanged. The model owns the fitted state once,
as a separate member. The result-only container can be copied and opened, but
validating its outcome requires the state supplied by the model in the combined
container.

`tests/n4a_owner_roundtrip.rs` checks the recipe, dataset, model, result, score
and combined containers against `files` and `containers` in `PROVENANCE.json`.
It checks exact member bytes, ownership, manifest bytes, identities, links,
container lengths and hashes. The combined container has nine members.
`tests/n4a_owner_semantic.rs` checks owner validation and missing states.

## Original training and replay

The source hashes, dependencies and qualification in `PROVENANCE.json` describe
the original fit and fresh-process replay. The recorded receipt is
`_implementation/2026-11-03-ecosystem-consolidation/phase2a-c-qualification/runs/final-cohort-03/receipt.json`.
It covers the original export. Re-exporting the fitted state did not repeat
training or that qualification.

IO normalized a float32 toy dataset. Core supplied the request and DAG-ML
trained the model. A fresh process checked the state with Methods and replayed
the predictor without targets on the training features. This was an in-sample
prediction check. The dataset identity covers raw bytes only. The links
`dataset_of` and `evaluates` remain unverified.
