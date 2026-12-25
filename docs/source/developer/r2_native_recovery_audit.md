# R2 recovery audit: native backend

```{note}
Historical record of the work before version 1.1, translated from French. The
present version has no `legacy` engine and no `allow_legacy_fallback` argument:
see {doc}`architecture`.
```

This document sets the method for recovering the historical R2 work before any
cutover of the default engine. It is a porting record: it does not declare that
R2 is ready.

## Starting point

The audit was made from `main` at commit `25a4d652` (`feat(native): close
R2 API safety boundaries (#111)`). The available product reference is the root
roadmap [`Roadmap.md`](../../../Roadmap.md). The identifiers `API-001` to
`API-005`, `DAG-001` and `HPO-001` are kept in this audit as historical porting
markers; they do not refer to sections of that roadmap.

The default is still `legacy`. The `dag-ml` path can be selected and is
fail-closed by default; a legacy rollback explicitly requires
`allow_legacy_fallback=True`. This boundary must not be reversed before all
declared R2 capabilities have native evidence.

## Cycle evidence integrated after the historical audit

Batch #122 (merge `0f612509`) adds local evidence for the strict Methods subset
that was already declared: the result exposes a live witness, bound to the
`dag_ml.TrainingResult` facade, that observes the callback-free call
`dag_ml.execute_methods_training`. This witness is deliberately not serializable
and can no longer be used after `close()`/`detach()`; the signed outcome and the
portable package remain the only durable evidence, and allow the Archive V2
export after that closure.

At the historical time of batch #122, the `methods-installed.yml` CI installed
the published wheels `dag-ml==0.3.19` and `nirs4all-methods==1.0.13`, removed
`N4M_LIB_PATH`, then checked the real cycle claim → close → Archive V2. This
evidence strengthens the form `run(..., engine="native")` that was already
supported; it does not make R2 complete, does not change the `legacy` default and
does not justify any engine switch.

## Method

For each candidate branch, use `git range-diff` against its merge base with
`main`, then classify each change:

1. already absorbed or replaced;
2. portable after adaptation to the current contracts;
3. obsolete or dangerous, to be reimplemented from the current API.

A mass cherry-pick is forbidden. The old R2 branches have diverged from the
Archive, conformal, HPO, package and identity contracts. Each recovery must be a
small batch, with parity evidence or an explicit capability refusal.

## Results

| Historical source | State in `main` | Decision |
| --- | --- | --- |
| `codex/r2-native-public-cycle` | The Methods sessions, run/predict with identities, the export and the inter-engine refusals are already integrated through train #66 and later hardening. | Do not cherry-pick; extend the current surfaces. |
| `codex/r2-native-public-api` | Its explicit-fallback fixes are already present, in a stricter and instrumented form. | Do not cherry-pick. |
| `codex/r2-native-retrain` and `codex/r2-native-conformal` | The selected refit, the V3 packages and the identity-bound calibration have evolved since their prototypes. | Take only the test scenarios that are not covered, on the current V2/V3 contracts. |
| `refactor/W82-cutover-strict`, `W83-export-no-legacy`, `W98-full-parity-gate` | They contain multi-source/stacking lowering extensions and parity gates, but diverge strongly and assume old artifacts/workspaces. | Extract the evidence per capability; do not merge the branch. |
| `rc/v1-full-refactor-python` | Historical consolidation branch, useful as an inventory of scenarios but not as a code base. | Use it to complete the R2 matrix and the differential tests. |

## R2 porting order in the library

1. Define the public capability matrix: each form of `run`, `predict`,
   `session`, `retrain`, `explain` and `generate` is native, an explicit plugin
   or refused before data are consumed.
2. Close the product-cycle gaps around the lowering that was already extended:
   native persistence/workspace, fingerprinted cache, out-of-process hydration
   and export without legacy retraining.
3. Add the differential scenarios of the historical branches only when they
   exercise these current contracts (variants, CV/OOF, multi-source, stacking,
   HPO, conformal and refit).
4. Switch the default to `dag-ml` only when the matrix is green and the legacy
   rollback stays opt-in, visible and measured.

Studio and Web are not part of this batch: they will consume the stabilized R2
contract after the library cycle is closed.
