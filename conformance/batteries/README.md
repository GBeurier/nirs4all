# Node batteries: shared contract v0

One rule: a node that an SDK admits gives the same result when it is

1. called **directly** through the Methods binding of that language,
2. run **inside a pipeline** of the SDK,
3. **replayed** from the saved `.n4a` in a fresh process.

The declaration is data. Each SDK writes one generic test per role that reads
it. No per-node test code is needed, and none should be added.

| File | Content | Edited by |
| --- | --- | --- |
| `nodes.v0.json` | Every Methods pipeline node, its cases and its owner refusals | `generate_nodes.py` only |
| `fixtures/<fixture id>.json` | Small numeric data | `generate_nodes.py` only |
| `hosts/<host>.json` | Refusals and tolerances of one SDK (`python`, `r`, `octave`, `node`, `rust`) | The author of that SDK battery |

`generate_nodes.py --check` fails when the first two are stale. Its sources are
the compiled Methods manifest (roles, inputs, parameters, defaults) and one
table of values for the parameters that Methods requires without a default.
The other hosts do not run it: they only read the JSON.

## `nodes.v0.json`

`nodes[]`, sorted by Methods ID:

| Field | Meaning |
| --- | --- |
| `id` | Methods ID. A recipe names the node `n4m:<id>` |
| `roles`, `node_kinds`, `capabilities`, `inputs`, `required_when`, `state_format` | Copied from the manifest |
| `parameters[]` | `name`, `type`, `default`, `required`, `min`, `max`, `choices`, `active_when`. A `null` default means "unset" |
| `refusals[]` | The first case without one required input or parameter: every direct binding must refuse with this Methods `status` and `detail` |
| `cases[]` | What to run |

`excluded[]` lists the generic procedures (diagnostics, metrics, utilities).
The manifest gives them no pipeline node kind.

A case:

| Field | Meaning |
| --- | --- |
| `id` | `<node id>#<role>[.<variant>]`, stable |
| `role` | `transform` (transformers and selectors), `filter`, `augmenter`, `splitter`, `regressor`, `classifier`, `multi_source` |
| `fixture` | Fixture ID |
| `parameters` | Values that differ from the defaults, or have no default |
| `inputs` | Methods fit input -> fixture field. Subset per-row fields with the rows of the fit |
| `compare` | Outputs of the direct call that must agree |
| `direct.outcome` | `run`, or `refused` with the Methods `status` and `detail` |

Variants: `multitarget` (three targets), `binary` and `multiclass` labels,
`weights`, `repetitions`, `active` and `options`. The defaults of a few nodes
return their input unchanged; `active` sets values for which the node does
something. `options` gives a node one set of values other than its defaults, and
its direct result differs from the default case: a parameter that an SDK drops
or replaces by the default makes the case fail.

Two fields need a rule: `feature_groups` is the block number of each column
(`blocks` `[4, 4, 4]` gives 0,0,0,0,1,1,1,1,2,2,2,2); `target_domain` is
`x_target`, row for row the same samples as `x`.

## Fixtures

60 rows (48 `train`, 12 `test`), 12 columns. Every number is a multiple of
2^-12, so it is exact in decimal JSON, in float64 and in the float32 feature
storage of some SDKs: a difference is never a rounding of the input. Fields: `sample_ids`
(strings, deliberately not in lexical order), `partition`, `fold` (validation
fold 0..3 of a training row, `null` for a test row), `axis` (nm), `x`, and,
when present, `y` (vector or rows of targets), `labels` (strings or the
non-contiguous integers 1, 2, 5), `groups`, `physical_sample`, `repetition`,
`blocks` with `source_ids`, `sample_weight`, `x_target`, `outliers`.

## Direct call: pass the declared defaults

Call the lowest public Methods API of the language with **every declared
default given explicitly**, plus `parameters`. Skip `null` defaults and
defaults whose `active_when` does not hold. Never skip a value of the case: a
preset can read a parameter that `active_when` names for `procedure` only
(`selection.ga`, `selection.spa`). Build the pipeline node with
`parameters` only. The two then agree only if the SDK applies the declared
defaults.

## Pipelines

The downstream model is `downstream.regression` (Methods ridge). Folds come
from the fixture unless the node is a splitter.

| Role | Pipeline | Reference, composed from direct calls |
| --- | --- | --- |
| `transform` | node, downstream | Per fold: fit the node on the fold training rows, transform, fit the downstream model, predict the validation rows |
| `multi_source` | node, downstream if it transforms. Two forms: `sources` (three dataset sources) and `blocks` (one table and `fit_inputs: {"blocks": [4, 4, 4]}`) | The same, with `blocks` |
| `regressor`, `classifier` | node | Per fold: fit on the fold training rows, predict the validation rows |
| `filter` | exclude node, downstream | The keep mask selects training rows only |
| `augmenter` | training-only augmentation, downstream | One child per training row, in the training rows of a fold only when its parent is there. See below |
| `splitter` | node, downstream | The folds of the pipeline equal the direct folds, by sample ID |

An SDK draws augmented rows either once on all training rows, before the folds,
or once per fold. State which in `augmentation_scope` and compose the reference
the same way. If the SDK draws before the folds, also check that a child does
not depend on the other rows: change some rows, and the children of the
unchanged rows must stay the same. If the SDK stores features as float32, round
the children of the reference to float32 as well.

Compare for every case:

- out-of-fold predictions, joined **by sample ID**, never by position;
- the refit on all 48 training rows, predicting the 12 test rows;
- the archive: export, load in a **new process**, predict the 12 test rows.

`predict` is always compared. If an SDK does not expose another item of
`compare` (mask, fold list, transformed rows), the downstream predictions check
it: they change when it changes.

Methods against Methods is compared **exactly** (all bits). A tolerance needs an
entry with its cause in `hosts/<host>.json`.

## `hosts/<host>.json`

```json
{
  "schema": "nirs4all.node-battery-host.v0",
  "host": "python",
  "augmentation_scope": "once, before the folds",
  "refusals": {
    "<case id>": {"stage": "pipeline", "message": "<exact substring>", "kind": "scope", "reason": "<one sentence>"}
  },
  "defects": {
    "<case id>": "<a case that runs with a wrong result: one sentence>"
  },
  "tolerances": {
    "<case id>": {"rtol": 1e-12, "atol": 0, "reason": "<cause>"}
  }
}
```

The two forms of a `multi_source` case have the keys `<case id>@sources` and
`<case id>@blocks`. An augmenter without a `variation_scope` parameter also runs
with one call for all rows; that case has the key `<case id>@batch`. A tolerance for a whole role has the key `role:<role>`.

`hosts/r.json` gives a list of refusals for each case, and names the stages of the
archive `n4a` and `n4a-replay`. Its kind `owner limit` is a refusal that comes
from an owner library and not from the SDK.

`stage` is `direct`, `pipeline`, `export` or `replay`. `kind` is `scope` (the
SDK states that it does not support this) or `defect` (it should run, or the
result is wrong; also in the report of the agent). A declared refusal is still
executed. If the case starts to run, the test fails, so the entry must go. A
case with a `defect` entry is never counted as a pass.

## Negative controls

Each battery proves that it fails for: a fit that includes held-out rows,
shuffled row identities, a wrong default parameter, and an archive with another
fitted state.

## Copies

The pack is maintained here. Two repositories keep byte copies, because their
tests must run without this directory:

| Copy | Content | Checked by |
| --- | --- | --- |
| `nirs4all/tests/batteries/pack/` | `nodes.v0.json`, `fixtures/`, `hosts/python.json` | `nirs4all/tests/batteries/test_pack_copy.py` |
| `nirs4all-r/tests/testthat/battery_refusals.json` | `hosts/r.json` | `conformance.yml` of `nirs4all-r` |

Copy again after `generate_nodes.py --write` or a change of a host file. The R
tests read the node list from `NIRS4ALL_NODE_BATTERIES`, the Octave, Node and Rust
tests from `NIRS4ALL_NODE_BATTERY`.

After a full Python run with `--junitxml`, `generate_status.py
<nirs4all repository> <junit.xml>` writes `hosts/python-status.tsv`, the status of every
case. That file is local output; do not commit it.

The Rust runner writes the same table, `<out>/rust-status.tsv`, for an existing
folder `<out>`. A text after it selects cases by a part of their ID. A full run takes
about eight minutes with `--release`, and much longer without.

```sh
N4M_LIBRARY_PATH=<libn4m> cargo test --release -p nirs4all --test node_battery -- <out>
```
