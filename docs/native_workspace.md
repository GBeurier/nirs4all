# Native project history

This experimental local CPU profile provides one project per new directory.
Use it for explicit retention of complete `nirs4all.native-multimodal.v1`
exports, closed `nirs4all.experiment.v2` directories, linked DAG training
outcomes and predictor packages, standalone regression predictions, and
immutable host result documents.
Treat the directory as private. Work on a trusted local filesystem. No worker, interpreter
selection, package installation or Methods library is required for inspection.
Start a new directory for each Core project. Keep earlier workspace
directories intact and use their original software to read them.
Core has no workspace migration, copy or restore operation for SDK stores.

## A round trip

Use an installed Core build with the `workspace` command. Start with the
[public multimodal inputs](native_multimodal_contract.md) and an explicit
run ID. Each call opens and closes the catalog.

```python
from nirs4all_core import native_workspace, run_multimodal

native_workspace("fruit", "create", project_id="fruit")
native_workspace("fruit", "save_recipe", recipe_id="ridge.1",
                 pipeline=pipeline, source_policies=policies)
model = run_multimodal(data, pipeline, policies, run_id="batch.1")
model.export("first.json")
native_workspace("fruit", "append", recipe_id="ridge.1",
                 run_id="batch.1", artifact="first.json")
```

In R, use `nirs4all_native_workspace("fruit", "list", read_only = TRUE)`.
For a second append use `nirs4all_run_multimodal` with a distinct run ID and
`nirs4all_native_multimodal_export` followed by the same fields in a named
list. In Octave, use the installed ZIP and CLI.

```matlab
[view, raw] = nirs4all.nativeWorkspace('fruit', 'query', ...
    struct('run_id', 'batch.1'), 'readOnly', true);
disp(view.result.targets(1).score_set)
```

The [Node reader](../examples/adapters/read-workspace.mjs) and
[Go reader](../examples/adapters/read-workspace.go) use only the CLI
and their standard libraries. Set `NIRS4ALL_CORE_CLI` to the executable
or put it on PATH. The optional second argument selects one run.
For an imported DAG training pair, append `--plan` after the run ID
to group the required installations without probing or starting workers.

```sh
node examples/adapters/read-workspace.mjs fruit
node examples/adapters/read-workspace.mjs fruit batch.1
go run examples/adapters/read-workspace.go fruit batch.1
go run examples/adapters/read-workspace.go fruit batch.1 --revision 2
go run examples/adapters/read-workspace.go lab run:mixed --plan
node examples/adapters/read-workspace.mjs lab run:mixed --plan
```

For a closed experiment, the Go reader returns the exact Core query receipt
through stdout without opening fitted state. Pass `--revision REVISION` with
the inspected catalog revision to reject a stale read.

Keep the original JSON for lossless exchange. R exposes it as
`attr(response, "native_json")`. Octave exposes the second output. Re-encoding
decoded host arrays can change singleton dimensions and integer precision.
The Octave facade also accepts exact operation JSON as its third argument.
Include a `name` that matches the second argument. Workspace options such as
`readOnly` and `methodsLibrary` are supplied separately. To request a catalog
revision, use `expected_revision` in the structured fields form.

```matlab
[view, raw] = nirs4all.nativeWorkspace('fruit', 'query', ...
    '{"name":"query","run_id":"batch.1"}', 'readOnly', true);
```

### Node and browser access

The npm package exposes the same local CLI in Node. Pass a trusted operation
object or its exact JSON text. The latter preserves numeric types in recipes
and large integers in imported owner records. Catalog access defaults to
read-only. Use `{ readOnly: false }` for a write. Export and predict
can have effects outside the catalog even during read-only access. Choose
local paths and actions in the host, never from untrusted input.

```js
import { nativeWorkspace, nativeWorkspaceCapabilities } from 'nirs4all';

const caps = await nativeWorkspaceCapabilities();
if (!caps.operations.query?.read_only) throw new Error('Read-only query required');
const view = await nativeWorkspace('fruit', { name: 'list' });
const receipt = await nativeWorkspace('fruit', { name: 'query', run_id: 'batch.1' },
  { expectedRevision: view.revision });
const exact = receipt.toNativeJSON();
```

Set `cli` in the options to select a local Core executable. Pass
`methodsLibrary` explicitly when predicting. A browser can open the members
of a closed experiment extracted by `export_run` with `openExperiment`,
or the index and members of a native `.n4w` snapshot with `openWorkspace`.
The WASM readers validate the supplied projection and do not open a
live SQLite catalog. An explicit prediction call uses Methods. See
[workspace and browser transport](WORKSPACE_BROWSER_TRANSPORT.md).

## Discover workspace operations

Run `nirs4all-core-archive workspace-capabilities` without any project,
input file or Methods library. Python and R expose
`native_workspace_capabilities()` and `nirs4all_native_workspace_capabilities()`.
In Octave use `nirs4all.nativeWorkspaceCapabilities()`.

The response schema is `nirs4all.native-workspace-capabilities.v1`.
Check `request_schema` against the request version you implement. Look up
the operation by name in `operations`. Its `read_only` flag means Core
accepts the operation with a read-only catalog. An export may write a new
file and prediction still needs a compatible runtime. Discovery describes
the selected build without probing any workspace, environment or model.

## Command contract

Run `nirs4all-core-archive workspace --workspace DIR --input request.json`.
An optional `--output` names a new file. A successful response contains
`schema`, stable `workspace_id`, `project_id`, integer `revision` and `result`.
Failure returns a nonzero exit and a diagnostic on stderr. A missing reply
does not establish rollback. List the catalog before deciding whether to retry.

```json
{"schema":"nirs4all.native-workspace.v1","read_only":true,"operation":{"name":"list"}}
```

Two optional fields next to `operation` select a revision:

- `expected_revision` is a precondition for reads and writes. The request
  fails with `revision_conflict` when the catalog has another revision.
- `at_revision` is for reads. Core answers from the catalog as it was at that
  revision, without later entries, and reports that revision. The request
  fails with `revision_conflict` when a run was removed since then. Core
  refuses the field for writes, `backup` and `pack`, and together with
  `expected_revision`. Core builds before 0.11 do not have it.

The Python `open_workspace` handle requires its own revision for each read.
`open_workspace(path, snapshot=True)` reads with `at_revision` instead, so
another process can write while you read. In JavaScript, pass `atRevision` to
`nativeWorkspace` or `openWorkspaceExperiment`.

| Operation | Fields and semantics |
| --- | --- |
| create | `project_id`. Starts at revision zero. By default, requires a new directory under an existing parent. Set `allow_existing_directory=true` to initialize a directory allocated by the host. Core reserves `objects/` and `catalog.sqlite` without replacing either name and leaves unrelated files alone. |
| register_dataset | `dataset_id`, `artifact` and optional boolean `retain`. Read an IO public dataset JSON file. By default only the IO content fingerprint is registered. |
| verify_dataset | `dataset_id` and `artifact`. Match a supplied dataset to a registered identity, including after relocation. |
| export_dataset | `dataset_id` and `destination`. Extract an explicitly retained original into a new file. |
| save_recipe | `recipe_id` and `pipeline`, or `from_run`, the ID of a stored run. Optional `category`, `description`, `tags` and `replace`. See [Named recipes](#named-recipes). `source_policies` makes it the typed recipe of a multimodal run, which `append` needs. |
| find_runs | Optional `dataset`. List the runs by date with their name, `status` (`finished` or `failed`), dates, datasets, models and metrics, or their error. |
| find_recipes | Optional `category`, `tags` and `text`. List the named recipes without their steps. |
| read_recipe | `recipe_id`. Return a named recipe with its description. |
| remove_recipe | `recipe_id`. Remove a named recipe. Its name is free again. |
| append | `run_id`, `recipe_id`, local `artifact` path and optional `dataset_id`. Core checks the package, DAG outcomes, ordered per-target run IDs and recipe. The original bytes are copied by SHA-256. |
| import_experiment | `artifact`, a closed experiment directory. Core validates the DAG results and optional model before retaining the original members. |
| record_failed_run | `run_id` and `error`, optional `recipe` (its name), `dataset`, `started_at` and `completed_at`. List a run that ended with an error. The option `workspace` of a run does it. |
| merge | `source`, the folder of another workspace. See [Merge two workspaces](#merge-two-workspaces). |
| import_host_experiment | `artifact` and `workspace_id`. Publish a closed experiment and its opaque host REFIT in one revision. Optional `inventories` keep the measured installations. |
| import_training | `outcome`, `package` and `requirements`, optional `workspace_id`, `inventories`, `binding` and `training_request`. Retain a linked DAG training outcome and predictor package under the run ID supplied by DAG. |
| runtime_inventory | `installation`. Measure host-supplied local components without launching them. |
| plan_installations | `run_id`. Group retained predictor requirements without inspecting or running local software. |
| verify_installations | `run_id`, `installations`. Match explicit installations to a retained training pair. With `report_changes`, list the differences instead of refusing them. |
| identity | Return the schema, workspace ID, project ID and revision with a null result. No receipt enumeration or artifact reads. |
| list | Read a consistent catalog revision including recipes, run references, unavailable host requirements and standalone prediction summaries. By default, this reads metadata only. Pass `verify_objects: true` to check the SHA-256 of every object referenced by that same revision before returning the catalog. |
| query | `run_id`. Return the results of an experiment, the score set for an imported training pair, or the verified multimodal projection provenance and per-target DAG evidence including folds, training influence, OOF predictions, truth masks and score sets. With `arrays: false`, the prediction rows of an experiment keep their scores, links and shapes and leave out the values of each sample. A list of run IDs returns a list with the results of each run; a run with score links then also has `score_summaries`, the result of `query_score_summaries`. |
| query_observations | `run_id` and optional block selectors. Read the selected variant’s OOF averages and CV ensembles from an imported training pair. |
| query_predictions | Ordered `run_ids` and positive `limit`, optional `filters` and `cursor`. Read a page of complete dense prediction blocks from imported experiments. |
| append_prediction | `prediction_id` and `prediction`, optional `bounds` and `annotation`. Retain an immutable standalone regression result and return its catalog summary. |
| read_prediction | `prediction_id`. Verify and return a standalone result with its derived intervals and optional annotation. |
| read_predictions | Optional `prediction_id`. Return all matching standalone results in publication order from one revision. A missing ID gives an empty array. A damaged selected object fails the read. |
| append_record | `profile`, `record_id`, `fingerprint`, `payload_json` and optional `references`. Store a host result and return its catalog summary. |
| read_record | `profile` and `record_id`. Verify and return the four original fields. An absent pair returns JSON null. |
| read_records | `profile`, optional nonnegative `offset` and `limit`. Verify and return that profile's records, newest first, from one revision. No match gives an empty array. A damaged selected object fails the read. |
| register | `artifact_id`, `controller`, `requirements`. Record an unavailable external prediction dependency. Each node has a unique `node`, a `runtime` identifier and a lowercase `lock_sha256` reference. Optionally retain opaque state as described below. |
| verify_objects | Check the SHA-256 of every referenced object at one revision. Return `object_count` and `total_bytes` by distinct digest. |
| remove_run | Retire one `run_id`, finished or failed, from the specified `workspace_id`. Requires the current `expected_revision`. |
| retire_referenced_runs | Publish a host record and retire all runs named by its typed references in a single transaction. Requires `expected_workspace_id` and `expected_revision`. |
| backup | `destination`. Copy the committed revision to a new directory outside the project. |
| pack | `destination`. Export a pinned committed revision as a stored `.n4w` ZIP outside the source workspace. Returns the archive SHA-256. |
| unpack | `archive`. Verify and publish a native `.n4w` archive at the absent directory named by `--workspace`. |
| export_run | `run_id`, `destination`. Extract the unchanged multimodal JSON or DAG predictor package to a new file, or the experiment to a new directory. Returns the run reference. |
| export_model | `run_id`, `destination`. Write the `.n4a` file of the model of a run to a new path. |
| export_training | `run_id`, `destination`. Export one imported DAG training pair, its score set and its retained receipt to a new directory. Returns the receipt. |
| export_state | `artifact_id`, `destination`. Extract verified opaque bytes into a new file outside the project. |
| predict | `artifact_id` (the native run ID or external identifier), `prediction_id`, target-free `dataset`. External dependencies refuse with `unavailable_controller` before dispatch. Native replay requires explicit local `--methods-library` and passes through the usual native validator. |
| predict_matrix | `run_id`, numeric `x` rows and ordered `sample_ids`; `metadata` for a recipe with a branch by metadata. A model that reads several sources, or the repetitions of a sample, needs `dataset` in their place. Read-only replay for a closed experiment with its retained model. Requires local `--methods-library`, and the host of each operator that Methods does not have. Returns ordered `y_pred` rows, `shape`, `sample_ids`, `intervals`, `metadata`, and `model_name`. |

All catalog entry IDs share one namespace. Use ASCII letters, digits,
period, underscore, colon and hyphen. Repeating an identical write returns
the original revision. A different entry at that ID fails with
`identity_conflict`. Reusing a different run's export fails with
`run_identity_mismatch`. Reads use a read-only SQLite connection.
`read_only` additionally rejects mutation before opening a directory.

### Keep every run

The option `workspace` of a run names a folder. Core creates the workspace when the folder has
none. Each run of a DSL recipe is stored when it ends.

```python
from nirs4all_core import native_workspace, run_pipeline

run_pipeline(dataset, recipe, workspace="fruit")
native_workspace("fruit", "find_runs", read_only=True)["result"]
```

It is `'workspace', 'fruit'` in Octave, `{ workspace: 'fruit' }` in JavaScript and the field
`workspace` of the record of `pipeline-run`. `find_runs` shows the name, the status and the
dates of each run. A run that ended with an error has the status `failed` and its error. It has
no result, so no ranking reads it, and `list` has it in `failed_runs`, apart from `runs`. When
a run with the same ID finishes later, for example from its checkpoint, only the finished run
is listed.

### Named recipes

A workspace keeps recipes under a name. A recipe is a list of steps, a mapping with the list
`pipeline`, or a recipe with its `schema`. `read_recipe` gives the form that every language
runs. Core checks the form of the recipe and not its operators: use `recipe-check` before.

```python
native_workspace("fruit", "save_recipe", recipe_id="snv.pls", pipeline=[
    {"class": "n4m:preprocessing.scatter.snv"},
    {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 10}}},
], category="regression", tags=["reference"], description="The first model to try")
native_workspace("fruit", "save_recipe", recipe_id="best", from_run="run:12")
found = native_workspace("fruit", "find_recipes", tags=["reference"])["result"]
recipe = native_workspace("fruit", "read_recipe", recipe_id=found[0]["recipe_id"])["result"]
run_pipeline(dataset, recipe["pipeline"], workspace="fruit")
```

`find_recipes` keeps the recipes of one `category` that have at least one of the `tags`. `text`
is a part of the name, the category, the description or a tag, in any case. A name that is
taken is refused; `replace=True` puts the new recipe in its place. `from_run` reads the recipe
of a stored run and keeps the ID of that run.

### Retain a host study or report

Use an explicit profile for a JSON result produced by another library.
For example, the Python SDK writes `nirs4all.python.tuning-result.v1`
when a host objective finishes. The record can be read without Python or
the optimizer. Its scores describe that original objective, including
failed trials. Recording a study does not establish that a later refit
succeeded.

```python
from nirs4all_core import native_workspace

identity = {"profile": "example.study.v1", "record_id": "étude:1"}
text = '{"trials":[{"number":0,"loss":0.12300}]}'
native_workspace("fruit", "append_record", **identity,
                 fingerprint="study:001", payload_json=text)
record = native_workspace("fruit", "read_record", read_only=True, **identity)
assert record["result"]["payload_json"] == text
```

The profile and fingerprint follow the ASCII identifier rules. The record
ID is a nonempty UTF-8 string without a NUL or surrounding whitespace.
Core derives its catalog key from the profile and exact ID, so two profiles
can use the same label. Send the JSON object as a string to retain number
spellings, large integers, Unicode escapes and key order across hosts.
Changing even whitespace gives a different object at the same ID.

Use `read_records` to load a profile's history in one call. Each result
item is identical to the `read_record` result for the same ID.

```python
page = native_workspace("fruit", "read_records", read_only=True,
                        profile="example.study.v1", offset=0, limit=20)
for record in page["result"]:
    print(record["record_id"], record["fingerprint"])
```

Core filters by profile, orders by descending catalog revision, then
applies `offset` (default zero) and `limit`. An omitted or null `limit`
returns all remaining records, and zero returns none. The profile is
always validated. Objects outside the page are not opened, so use
`verify_objects` to check the whole project. A catalog entry whose key
does not match its profile and ID fails the read when the scan reaches it.
The limit counts records and does not bound their size in bytes. For
consistent paging, pass the first response's `revision` as
`at_revision` in later requests. Check for `read_records` in the
workspace capabilities before use, since older Core builds refuse it.

`list` includes the `records` summaries in publication order when present.
The SHA-256 covers the complete stored envelope. The host declares the
fingerprint and must verify it when interpreting a result. Core checks
the stored bytes and identity and treats all payload fields as inert.
It never interprets a label as run membership or executes a stored path.
Use `verify_objects` and `backup` as for other retained objects.

To link a host result to a run, a retained IO dataset or another record, supply a `references`
array. Each entry must resolve to the declared digest in the transaction
that publishes the result. A run reference can select either member of a
complementary experiment pair. A record reference uses the envelope hash
from the catalog, including the original spelling of `payload_json`.

```python
references = [
    dict(kind="run", run_id=run["run_id"], sha256=run["sha256"]),
    dict(kind="dataset", dataset_id=data["dataset_id"], sha256=data["sha256"]),
    dict(kind="record", profile=note["profile"], record_id=note["record_id"],
         sha256=note["sha256"]),
]
```

For a dataset, the digest covers the exact IO JSON bytes. A fingerprint-only
registration cannot satisfy the reference. To retain the input and result
together, include `artifact=str(input_path)` in the dataset reference on
the write request. Core checks the digest, validates the dataset through IO
and publishes the dataset and record in one catalog transaction. A refused
dependency leaves both entries unpublished. The stored reference contains
only the kind, dataset ID and digest. Use `export_dataset` to retrieve the
bytes after moving the workspace. Reusing the same ID requires identical
content and retention. The producer owns any assertion that this input
was used for a particular fit or prediction.

`import_experiment` and `import_host_experiment` also accept one complete
record in `companion`. Its references must include the imported run and the
SHA-256 of its `experiment.json`. Core publishes both entries in a single
transaction. The new run and record share the next revision. The response
includes the companion summary, and retrying an identical publication
returns the original revision. Attaching a new record to an existing run
uses the next revision. Failure to
resolve any reference leaves neither new entry visible. Without a companion
the result is null and the revision identifies the run entry.

The same requests accept `unscored_prediction`, for rows whose target is
missing. It names the output of the refitted model by `producer_node` and
`producer_port`. Core refuses another output, a run without a refit, and a
sample that a stored row already names. DAG-ML does not score the refit of
a stack on its training rows. With a single split, the fold rows name only
some of the training samples, so Core cannot detect an overlap with the
others.

Use Core 0.11 or later for a new project or a project containing host
records. The private catalog layout in new projects permits a run and a
record at the same revision. Core 0.11 also reads and writes single entries
in the original native catalog layout. It refuses joint publication there
with `companion_requires_joint_publication_layout`. Opening a project never
upgrades its layout. Core 0.10 refuses the new layout and cannot produce a
complete backup of a project containing records.

### Store standalone classification predictions

Pass `profile="dag-ml.standalone-classification-prediction.v1"` to
`append_prediction`. The fitted vocabulary determines the meaning of class
IDs. Keep classes that are absent from this prediction cohort. The example
uses the original public names and a probability matrix in a different
column order.

```python
classification = {
    "schema_version": 1,
    "target_name": "crop",
    "sample_labels": ["lot.B", "lot.A"],
    "vocabulary": {
        "schema_version": 1,
        "class_labels": [0, 1, 2],
        "label_names": ["barley", "oat", "wheat"],
    },
    "predicted_class_ids": [2, 0],
    "probabilities": {
        "class_ids": [2, 0, 1],
        "values": [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]],
    },
}
native_workspace("fruit", "append_prediction", prediction_id="crop.1",
                 profile="dag-ml.standalone-classification-prediction.v1",
                 prediction=classification)
```

Decisions are declared independently of probabilities. A host may apply a
specific decision threshold. Optional `observed_class_ids` supply one
observation per row. Optional probabilities must cover the entire class
axis exactly once with valid distributions. Classification refuses
regression intervals. The vocabulary uses sorted, distinct strings or
signed 64-bit integers. Use a lossless JSON transport for large integer
labels. Check the catalog's `profile` before interpreting a stored block.

Both standalone profiles accept an optional `input_dataset` containing a
public IO Dataset record. IO validates the axes, masks, sources and sample
identities. The row count must match the predictions. If `sample_labels`
are supplied, their order must match the dataset sample IDs exactly.
Otherwise correspondence is declared by the host in row order. Dataset
IDs never become prediction labels implicitly. The object digest covers
the attachment. The scientific result fingerprint covers only the DAG
result. Both survive backup and snapshot transfer without a fitted model.

### Store standalone regression predictions

Use the `dag-ml.standalone-regression-prediction.v1` profile for regression
values already computed by a host. A standalone result can be read from a
workspace or its backup without any training run, predictor package or runtime.

The `prediction` block has `schema_version: 1` and a nonempty rectangular
`points` matrix of finite binary64 values, one row per sample and one column
per target. Optional `sample_labels` and `target_names` follow the row and
column order respectively. Each supplied label must be nonempty, trimmed and
free of NUL characters. Uniqueness is byte-exact within each list, with no Unicode
normalization. Sample labels are display labels within this result.

Omit `calibration` for points alone. To retain split-conformal intervals, declare
`authority: "host_declared"`, `method: "split_absolute_residual"`,
`unit: "physical_sample"` and
`interval_arithmetic: "binary64_point_minus_plus_radius"`. Provide a
`source` with a profile and lowercase SHA-256 fingerprint, the
`calibration_sample_count`, `multi_target_policy`, `small_sample_policy` and
the ordered `quantiles`. Coverages are strictly increasing and lie in (0, 1).
Each quantile supplies `coverage` and `radii`. Use one nonnegative finite
radius per target for `marginal`, or one shared radius for `joint_max`.
Use positive zero for a zero radius. Finite radii must be nondecreasing across
coverages and equal at the same rank.
DAG-ML derives the finite-sample rank. If the rank exceeds the calibration
count, the `unbounded` policy requires explicit `"radii": null` and the
`error` policy refuses the result. The host declares the calibration evidence.
Core and DAG-ML check the structure and arithmetic.

The optional append field `bounds` supplies one interval per coverage for
comparison. Each interval has `coverage` and `bounds`, where the latter is
either `null` for unbounded coverage or an object containing `lower` and
`upper` matrices shaped like `points`. Supplied endpoints must match the
binary64 subtraction and addition bit for bit, including the sign of zero.
Read derives `result.intervals` in coverage order. Points-only results return
an empty interval list. A host may attach an inert `annotation` consisting of
a `profile` and a `payload` object.

The `result.predictions` array from `list` contains prediction summaries,
including `prediction_id`, `profile`, `result_fingerprint`, `sha256`,
`sample_count`, `target_count`, `coverages` and `validation_level`.
The result fingerprint identifies numeric content, treating both signs of zero
as equal. The catalog SHA-256 identifies the stored bytes. Keep exact operation
JSON when a host encoder would change the sign of zero or reshape arrays.
`verify_objects` covers the stored result.

A single `read_predictions` request captures the selected object references
at one revision and releases the SQL lock before verifying their bytes. The
response contains full results, including any host annotation. A backup can
therefore include calibration scores or sample identifiers stored by the host.

Run this example from the repository root with a Core CLI that reports the
standalone operations. The shared fixture provides two targets and both finite
and unbounded coverages.

```python
import json
from pathlib import Path

from nirs4all_core import native_workspace

fixture = json.loads(
    Path("tests/parity/fixtures/standalone_prediction.json").read_text(encoding="utf-8")
)
native_workspace("predictions", "create", project_id="predictions")
native_workspace(
    "predictions", "append_prediction", prediction_id=fixture["prediction_id"],
    prediction=fixture["prediction"], bounds=fixture["bounds"],
)
result = native_workspace(
    "predictions", "read_prediction", prediction_id=fixture["prediction_id"], read_only=True
)["result"]
batch = native_workspace("predictions", "read_predictions", read_only=True)
assert batch["result"] == [result]
assert result["prediction"]["sample_labels"][0] == "Thé vert n° 12"
assert result["intervals"][0]["bounds"]["upper"][0][0] == 0.30000000000000004
assert result["intervals"][1]["bounds"] is None
```

### Register and relocate a dataset

Use the IO public dataset document supplied to `run_multimodal`. Keep the
file yourself or explicitly ask Core to retain the original. Registration
does not persist its path or load any Methods library.

```python
native_workspace("fruit", "register_dataset", dataset_id="harvest.1",
                 artifact="harvest.json")
native_workspace("fruit", "verify_dataset", dataset_id="harvest.1",
                 artifact="relocated/harvest.json", read_only=True)
native_workspace("fruit", "append", recipe_id="ridge.1", dataset_id="harvest.1",
                 run_id="batch.2", artifact="second.json")
```

The example assumes that `second.json` is the export of run `batch.2`
trained on the registered data. The optional link is immutable. Core
checks the IO content fingerprint against the run's projection provenance
before publication. Changes to values, labels, masks or identities can
invalidate this check. JSON indentation does not. Use a new dataset ID
when the content changes. Historical runs without this link remain readable.

With `retain=True`, `list` also reports the SHA-256 of the original file.
Backups contain these verified bytes and `export_dataset` returns them
unchanged. This choice may include private data. A reference-only entry
refuses export with `dataset_not_retained`. The catalog does not locate
files or authorize training. A successful `verify_dataset` checks the
supplied bytes at the time of the request.

### Pin the workspace identity and revision

To act on the history you inspected, take `workspace_id` and `revision`
from `list`. Pass them as top-level `expected_workspace_id` and
`expected_revision` on the same workspace path. Use a nonnegative,
exactly representable revision integer. JSON null is invalid for either
precondition. `create` and `unpack` require an absent project and reject
preconditions.

```json
{"schema":"nirs4all.native-workspace.v1","expected_workspace_id":"b7f829094328c103268b8b4577a33569","expected_revision":2,"read_only":true,"operation":{"name":"query","run_id":"batch.1"}}
```

The [workspace handles](workspace-session-bridge.md) send both
preconditions on each operation. In direct R and Octave calls, set
`expected_workspace_id` and `expected_revision` in the named fields.
The clients move them to the request root. An identity mismatch returns
`workspace_identity_mismatch`. Revisions are local to the directory being
read or changed. Restored copies with divergent writes do not reconcile.

Reads check their pinned snapshot before performing the operation, including
before creating any export or backup destination. Writers validate
and stage objects first, then compare the revision inside the short SQLite
write transaction before inserting any rows or accepting an identical retry.
A mismatch returns `revision_conflict` with no catalog change. Staging can
leave unreferenced objects. Core never retries a conflict automatically.

After a conflict or missing reply, list the catalog again and check whether
the intended entry is already present. If the change is still appropriate,
retry with the newly observed revision. An identical write returns the
original entry revision, which may be older than the current catalog.
An experiment import can publish multiple entries at once. Always read
the current revision instead of inferring it by adding one.

The SQLite catalog indexes immutable files under `objects/`. Publication
flushes the validated bytes and directory before committing the reference.
An interrupted writer can leave an unreferenced file. No automatic cleanup
policy is implied. Move the entire closed directory together. Scores and
prediction order come directly from DAG. Join each truth and prediction
by unit ID and respect `validity_masks`. The dense native results V2 row
does not carry these masks, so this profile keeps the complete original
envelope. Core refuses dense projection and validation when any target
cell is unobserved, including in a candidate OOF or ensemble block. An
absent mask or a mask with every cell observed permits dense projection.
No SQL score table or reconstructed metric is involved.

This is a local pilot. It does not import untrusted catalogs, run external
controllers, recover missing dependencies, support concurrent network
storage, or provide general cross-run ranking, migration or incremental backups.

## Retire a run and compact a copy

Back up the project before retiring a run. Check the workspace identity,
revision and run ID together. For example, after reviewing the listing
in `view`, issue the following request.

```python
receipt = native_workspace("fruit", "remove_run", run_id="batch.1",
                           workspace_id=view["workspace_id"],
                           expected_revision=view["revision"])
```

Core retires both retention choices of an experiment together. Recipes and
host records remain available. Historical references retain their digests.
Check `removed_runs` before following a reference to a retired run.
The catalog reserves the retired ID and lists the receipt in
`result.removed_runs`, including the original digest and removal revision.

For a closed group, use `retire_referenced_runs` with the same record fields
as `append_record`. Include at least one typed record reference, typically
the group header and its completion record. Include one typed run reference
per remaining member. A group with no active members can still be retired.
Core checks the referenced digests, rejects duplicate run IDs and dataset
references, and reserves every retired ID. Each run receipt carries the same
`removed_revision` as the new marker. The response includes `record` and
`retired_count`, counting each run once even if two retention choices exist.

The host determines group membership and closure at the pinned revision.
Use a stable marker ID. A stale revision or a conflicting marker aborts the
whole operation. After a lost response, reopen and inspect that marker
before deciding whether to submit another request. References from other
host records remain historical evidence and may point to a retired run.
An identical retry with the current revision returns that receipt.
Core 0.10 and older refuse to list a catalog that holds this entry kind.

Existing readers can finish using the immutable files. To obtain a smaller
project, back up the new revision to a fresh destination and run
`verify_objects` on the copy. The copy keeps shared objects and retirement
receipts. The source directory and earlier backups still contain the
original bytes. Retirement does not securely erase data.

## Merge two workspaces

`merge` copies the runs, recipes, datasets, predictions and records of another workspace that
this one does not have. The other workspace does not change. Everything that one revision of
the other workspace holds stays together in one new revision.

```python
receipt = native_workspace("fruit", "merge", source="second")["result"]
receipt["copied"]    # {"run": 3, "recipe": 1}
receipt["left_out"]  # [{"kind": "recipe", "id": "best", "reason": "this workspace has ..."}]
```

An entry stays out when this workspace has another content under its name, or when its run was
removed here. The entries that cite it stay out too. A second merge copies nothing.

## Transfer a native run

A single run can move to a different project by its existing owner
profile. The exported JSON includes training evidence and fitted state.
Keep it private. The recipient supplies the matching typed recipe and
uses `append` for full validation. A second identical append is idempotent.
This example continues from the first run above.

```python
entry = native_workspace("fruit", "export_run", run_id="batch.1",
                         destination="selected.json", read_only=True)["result"]
recipes = native_workspace("fruit", "list", read_only=True)["result"]["recipes"]
recipe = next(item for item in recipes if item["recipe_id"] == entry["recipe_id"])
native_workspace("second", "create", project_id="second")
native_workspace("second", "save_recipe", **recipe)
native_workspace("second", "append", recipe_id=entry["recipe_id"],
                 run_id=entry["run_id"], artifact="selected.json")
```

This preserves the original run ID and bytes. It does not merge projects,
copy unrelated requirements or convert the export into an `.n4a` archive.

## Retain a DAG training outcome and predictor package

Use the two original JSON files from a completed DAG training run.
For training against an existing project, read its identity before training.
Pass the returned `workspace_id` inside the `import_training` operation and
`expected_revision` at the request root. Core checks the immutable ID of
the opened catalog before staging any object and uses that same connection
to commit. A different project at the same path and revision returns
`workspace_identity_mismatch`. Keep the project directory in place while
Core is using it.
This operation also supports runs whose predictors require different
hosts. For a Python and R graph with exactly two predictor nodes, supply
the SHA-256 digests of the respective environment locks.

```python
requirements = [
    dict(node="model:compat.0", runtime="python", lock_sha256=python_lock_sha256),
    dict(node="model:r", runtime="r", lock_sha256=r_lock_sha256),
]
entry = native_workspace("fruit", "import_training", outcome="outcome.json",
                         package="package.json", requirements=requirements)["result"]
scores = native_workspace("fruit", "query", run_id=entry["run_id"],
                          read_only=True)["result"]["score_set"]
native_workspace("fruit", "export_run", run_id=entry["run_id"],
                 destination="retained-package.json", read_only=True)
```

DAG validates both roots and their linkage. Core requires one declaration
per `predictor_node_ids` entry, including any predictor transforms. Missing
or extra nodes fail with `predictor_requirements_mismatch`. The usual
identifier and lowercase digest rules apply. Declaration order is immaterial.
Runtime names and lock digests are host assertions. Import never installs
or authenticates those environments. On a trusted POSIX host you can
[prepare an offline Python installation](python_provider.md) separately.
On Linux you can also [restore a private R library](r_provider.md).

`list` exposes the receipt in `runs` under `dagml.portable_predictor_package`.
It includes the original run ID, selection scope, fingerprints, requirements
and member references. The `controllers` map records DAG controller IDs
and versions by predictor node separately from host runtime assertions.
The main digest covers the original package.
Backup retains the exact outcome and package bytes and DAG's separate
score facet. `query` verifies only that facet and preserves the original
score scopes, selected variant, selection output and outcome fingerprint.
It works without reading fitted state and does not check the current
availability of either root. `export_run` checks
the package digest and writes the package alone. It can contain private
fitted state. Workspace `predict` refuses with `unavailable_controller`,
and `query_predictions` requires a closed experiment.

### Inspect a mixed run without loading its models

`query_observations` reads one independently checksummed object. At
import, Core records the selected variant's DAG `oof_averages` followed
by its `ensemble_averages`. The two arrays exclude trial variants and final
refit predictions. Core preserves unit levels, order, truth masks and the
separate `avg` and `w_avg` blocks. It never recalculates a prediction.

```python
view = native_workspace(
    "fruit", "query_observations", read_only=True, run_id=entry["run_id"],
    producer_node="model:r", partition="validation", fold_id="avg",
    unit={"level": "sample", "id": "sample.23.13"}, target_name="y",
)["result"]
for block in view["blocks"]:
    predictions, truth = block["predictions"], block["y_true"]
    assert predictions["unit_ids"] == truth["unit_ids"]
```

All selectors are optional and must match together. You can also specify
`producer_port`. A `unit` combines its ID with `sample`, `target` or `group`.
Selectors return **whole blocks** including other units and targets.
Treat them as private. Match by unit and target, and check
`y_true.validity_masks` before using any value. An empty list means no
retained block matched. The response includes the run ID, outcome
fingerprint, selected variant ID and selection output ID.

A pre-release entry without this object returns `observations_not_retained`.
Export the original pair and import it into a fresh project to derive the
view. Its new receipt includes the observation digest. Score queries and
export of the original project stay available.

### Transfer one training run to a fresh project

For later explicit retraining, pass `training_request="training.json"`
on the original import. DAG validates the original signed JSON before
Core compares its fingerprint with the outcome. A different valid request
fails with `training_request_mismatch`. The catalog records a digest and
the owner's schema version. Backups and training exports retain the exact
request bytes. Keep them private because the request can contain metadata
and data identities.

The request describes the original training campaign. A caller must still
supply the corresponding input data, bindings, relations and influence
evidence, obtain local approvals and explicitly start a new training run.
This option never runs a controller. Without it, the two roots retain only
the request fingerprint and Core cannot recover the original request.

Use `export_training` for a run retained by `import_training`. Choose a new
directory outside the source workspace. Core checks all retained member digests
before publishing the directory. A missing or corrupt object fails the export.
The operation accepts `read_only` and leaves the source revision unchanged.

The directory contains the original `outcome.json`, `package.json` and
`score_set.json` bytes. It also contains `observations.json` and
`training_request.json` when retained.
Its `receipt.json` is the same path-free catalog
entry returned by the operation, including the node requirements and any
retained inventories. Keep the directory private because the package can
contain fitted state. Core neither loads controllers nor exports local
installation paths in the receipt.

```python
import json
from pathlib import Path

native_workspace("fruit", "export_training", run_id=entry["run_id"],
                 destination="transfer", read_only=True)
receipt = json.loads(Path("transfer/receipt.json").read_bytes())
request = "transfer/training_request.json" if "training_request" in receipt["members"] else None
native_workspace("fresh", "create", project_id="fresh")
copied = native_workspace("fresh", "import_training",
                          outcome="transfer/outcome.json",
                          package="transfer/package.json",
                          training_request=request,
                          binding=receipt.get("binding"),
                          requirements=receipt["requirements"],
                          inventories=receipt.get("inventories"))["result"]
assert copied["outcome_fingerprint"] == receipt["outcome_fingerprint"]
assert copied["sha256"] == receipt["sha256"]
assert "observations" in copied["members"]
```

Reimport uses the two DAG roots and the declarations in the receipt.
DAG derives the score facet again from the pair. Core also derives the
observation blocks again. Both files are available for independent
inspection. Neither operation requires a local controller installation.

### Bind installations before training

Use the original signed DAG request file. Supply a separate, trusted
`nirs4all.runtime-bind-training.v1` document containing `requirements`
(one node, runtime and independently approved inventory digest per node)
and `installations` (one private candidate per distinct runtime and digest).
DAG validates the request and projects all training nodes. Core checks
coverage, rejects conflicting assignments within a controller and measures
the local files without launching workers. Training may require more
nodes than the exported predictor.

```python
from nirs4all_core import bind_training_runtimes

binding = bind_training_runtimes("training.json", {
    "schema": "nirs4all.runtime-bind-training.v1",
    "requirements": approved_requirements,
    "installations": candidates,
})
assert binding["training_request_fingerprint"] == approved_request_fingerprint
for node, index in binding["installation_indices"].items():
    print(node, binding["controllers"][node]["controller_id"], index)
```

The same operation is available as `runtime-bind-training --training-request
training.json --input local.json`, `nirs4all_bind_training_runtimes` in R and
`nirs4all.bindTrainingRuntimes` in Octave. The response schema is
`nirs4all.training-bindings.v1`. Its indices are zero-based in every host.
The measured `inventories` follow candidate order. Use the indices only
with that same array and immutable installations. The receipt carries no
executable paths. The host still approves launchers and must check
controller versions, capabilities and codecs before use.

Pass the complete response as `binding` to `import_training` to retain
the preflight alongside the outcome. Core checks the request fingerprint,
controller identities and versions, training coverage, inventory digests,
indices and predictor subset before publishing any objects. This records
the host's declaration. It cannot attest which processes actually ran.
Imports without a binding remain readable and make no preflight claim.

```python
entry = native_workspace(
    "fruit", "import_training", outcome="outcome.json", package="package.json",
    binding=binding, requirements=predictor_requirements,
    inventories=predictor_inventories,
)["result"]
```

The top-level requirements and optional inventories cover only predictor
nodes. These inventories can include approved resolutions for restoration.
Use `verify_installations` on this subset before replay. An exported
`receipt.json` includes the full training binding when supplied.

### Inspect and restore a managed run

Call `plan_installations` with `read_only=True` and the run ID. It groups
predictor nodes by runtime and inventory digest, including upstream
transforms. One controller cannot bind to conflicting installations.
Each target lists its nodes, runtime, lock digest, recorded OS and
architecture if known, retained resolution if any and one status.

| Status | Meaning |
| --- | --- |
| `attachment_required` | No managed resolution was retained. Supply an independently verified installation. |
| `incompatible_target` | The recorded OS or architecture differs from this Core build. |
| `unsupported_provider` | The provider is unavailable on this platform. |
| `approval_required` | The host can review the resolution and supply trusted local inputs. |

Inspection runs no tools and makes no availability claim. For a fully
managed run, use a separate, explicit `runtime-restore` command. This can
execute code. Pin the workspace ID, catalog revision and run ID. Approve
both digests for every installation from independent trusted records.
Keep local paths and the resulting receipt private.

```python
from nirs4all_core import native_workspace, restore_runtimes

plan = native_workspace("fruit", "plan_installations", read_only=True,
                        run_id=entry["run_id"])
# Review plan["result"]["targets"] and the packages before proceeding.
request = dict(
    schema="nirs4all.runtime-restore.v1", workspace_id=plan["workspace_id"],
    expected_revision=plan["revision"], run_id=entry["run_id"],
    approvals=[
        dict(lock_sha256=python_lock_sha256, resolution_sha256=python_resolution_sha256,
             source=dict(runtime="python", python=python_path, uv=uv_path,
                         wheelhouse=approved_wheels)),
        dict(lock_sha256=r_lock_sha256, resolution_sha256=r_resolution_sha256,
             source=dict(runtime="r", bundle=approved_r_distribution)),
    ],
)
reply = restore_runtimes("fruit", request, destination="private-cache")
checked = native_workspace(
    "fruit", "verify_installations", run_id=entry["run_id"], read_only=True,
    expected_revision=reply["revision"],
    installations=[item["installation"] for item in reply["prepared"]],
)
```

The same request works with `nirs4all_restore_runtimes` in R and
`nirs4all.restoreRuntimes` in Octave. In the CLI use
`runtime-restore --workspace fruit --input approved.json --destination private-cache`.
Use a private existing directory outside the project. Python requires
the [offline Python provider](python_provider.md) and R requires the
[Linux R provider](r_provider.md). Multiple versions can coexist.

Core closes the read transaction and validates the full approval set
before starting any provider. Order is independent of the approval list.
Each installation commits separately. If a later provider fails, earlier
verified generations remain reusable and the workspace stays unchanged.
For a mix of attached and managed installations, prepare each managed
dependency explicitly and pass the combined list to `verify_installations`.
Check the package and controller bindings separately before any execution.

### Measure and match local installations

Before training, select the exact executable and immutable files or trees
that the host will use. For example, given the absolute paths to Python
and a private package directory, measure one installation as follows.

```python
python_spec = dict(runtime="python", executable=python_path,
                   components=[dict(id="package", path=package_path)])
inventory = native_workspace("fruit", "runtime_inventory", read_only=True,
                             installation=python_spec)["result"]
python_lock_sha256 = inventory["lock_sha256"]
```

Measure the R installation separately and supply the two digests to
`import_training` above. A host without an existing project can run
`nirs4all-core-archive runtime-inventory --input spec.json` with the
installation object alone. To retain the exact locks for offline inspection, pass the complete
results as `inventories=[python_inventory, r_inventory]` in the same
`import_training` request. Core checks schema, component IDs, digests and
coverage before publication. The catalog and backup preserve these
inventories in digest order. Omit the field for external lock references
or older runs that only declare requirements. The original entry is
immutable. No installation paths are stored.

```python
checked = native_workspace("fruit", "verify_installations", read_only=True,
                           run_id=entry["run_id"],
                           installations=[r_spec, python_spec])["result"]
assert checked["installation_indices"] == {"model:compat.0": 1, "model:r": 0}
```

Supply one installation per distinct runtime and lock pair. Multiple
installations can share a runtime name. The response maps predictor node
IDs to **zero-based** indices in the supplied array, with the controller
identities and original package digest. Missing coverage, changed content,
duplicates and conflicting locks for one controller ID fail. Keep the raw
JSON when a host rewrites map keys. Verification only reads the catalog
and supplied paths. Use `export_run` to check the package bytes separately.

To open a model after an update, a host can ask what changed. Give the
installation and its components an optional `version` text, such as
`"numpy 2.4.6"`. The inventory returns these texts in `versions`. They are
outside the lock and its digest. Pass the inventory in `inventories` at import,
then call `verify_installations` with `report_changes=True`. An installation of
the same runtime with other content is then accepted, and `changes` lists each
difference with `id`, `status` (`changed`, `missing` or `added`) and the
`trained` and `installed` versions. The ID of the executable is the runtime
name, and `platform` stands for the OS and architecture. The host decides
whether to load the model. Without retained inventories, or when several
retained installations of one runtime differ, the call still fails with
`runtime_inventory_mismatch`.

The path-free `nirs4all.local-inventory.v1` lock includes the Core build's
OS and architecture, runtime name, executable fingerprint and component
fingerprints by unique ID. Hash the compact UTF-8 JSON of the lock with
keys sorted recursively and no whitespace using SHA-256. Files hash
`file` followed by a zero byte and the contents. Directories hash
`directory` followed by a zero byte and the entries in UTF-8 name order.
Each entry contributes its name length in bytes (unsigned 64-bit big
endian), name and raw 32-byte child digest. Absolute component roots may
resolve through links. Nested links, special files and non-UTF-8 names
are refused. Permissions and timestamps are outside this inventory.

Use stable local trees. For Python select the package directories directly,
avoid virtual environment links and keep bytecode caches elsewhere.
Any extra file changes the digest. The host chooses the coverage, including
the interpreter, libraries, dependencies and extensions that matter for its
profile. Inventory measurement does not discover imports, authenticate the publisher, install
packages, isolate mutable paths or grant execution permission. Measure at
preparation or explicit admission, outside fold and prediction loops.

## Import a closed experiment

Use the original directory produced by the experiment writer. The source
must be closed during import. The project filesystem must support hard
links within the local object directory. Core validates a private staged
copy through `open_experiment_results` before publishing a run. Repeating
an identical import preserves the revision.

```python
native_workspace("fruit", "import_experiment", artifact="experiment")
entry = native_workspace("fruit", "list")["result"]["runs"][-1]
view = native_workspace("fruit", "query", run_id=entry["run_id"])["result"]
native_workspace("fruit", "export_run", run_id=entry["run_id"],
                 destination="restored-experiment", read_only=True)
```

In Python, the live project reader provides the same `Experiment`
inspection methods as a closed directory.

```python
from nirs4all_core import native_workspace, open_workspace_experiment

snapshot = native_workspace("fruit", "list", read_only=True)
run_id = snapshot["result"]["runs"][-1]["run_id"]
experiment = open_workspace_experiment(
    "fruit", run_id, expected_revision=snapshot["revision"]
)
summary = experiment.summary()
scores = experiment.compare()
predictions = experiment.predictions()
```

`experiment.view` holds the manifest, the score set and the prediction rows
that the DAG-ML reader gives for the stored files. The workspace identity and observed
revision are available as `workspace_id` and `workspace_revision`.
A stale `expected_revision` raises the Core revision conflict. The query
leaves the catalog unchanged and uses no fitted state. To replay a model,
follow the run profile's explicit export or prediction route.

For this profile, the catalog digest covers `experiment.json`. Its
`members` inventory retains the original result triple, index and optional
archive by digest. Query checks the digests of the triple and reads it with
the DAG-ML reader. Dataset and task display labels remain unattested. A missing model
is valid history. Use `predict_matrix` for direct, read-only replay of a
retained Methods model. The dataset operation `predict` has a separate
contract and returns `model_not_retained` or `export_experiment_for_replay`
for these experiments. The directory alone
contains no source SDK run UUID, project memberships or SDK sidecars.

The profile name fixes the format of the stored files:

> v2 is a triple that the DAG-ML results reader of 1.11 accepts, without
> compression. Anything else takes a new profile name.

A reader ignores an optional field that it does not know at the top level of
`experiment.json`, and refuses it anywhere else. `list` names a run of another
profile in `unsupported`, and the other runs stay readable. Core 0.10 wrote
`nirs4all.experiment.v1`, which also held the results as `result_view.json`.
Core 0.11 does not read it.

An experiment with and without its fitted model can share the same run
when the entire result triple matches byte for byte.
Both directories must pass normal admission. The first index stays in
`runs`, the complementary index appears in `experiment_variants`, and
the catalog retains both inventories through backup. A changed result
or a second different model still returns `identity_conflict`.

For `predict_matrix` and Python's `workspace.experiment(run_id)`, Core
selects the sole retained model in a complementary pair in either import
order. A host-owned state still requires an appropriate host runtime.

If both exist, `export_run` requires `experiment_sha256` to select the
original index explicitly. This prevents accidentally sharing fitted
state. To export just the results from a paired run, use

```python
catalog = native_workspace("fruit", "list", read_only=True)["result"]
choices = catalog["runs"] + catalog.get("experiment_variants", [])
selected = next(item for item in choices
                if item["run_id"] == run_id and not item["model_retained"])
native_workspace("fruit", "export_run", run_id=run_id, destination="results-only",
                 experiment_sha256=selected["sha256"], read_only=True)
```

### Retain a fitted host model with its scores

A host publishing a single fitted predictor can put a `host_refit` object
in the DAG results manifest. It contains `codec`, `sha256`, `controller_id`,
`controller_version` and a single `requirement` with `node`, `runtime` and
`lock_sha256`. With linked results the requirement identifies a producer of
the selected variant with a measured full-training or held-out output.
The host writes the exact bytes beside
`experiment.json` as `host_state`. This form excludes a second native model.

```python
project = native_workspace("fruit", "identity", read_only=True)
native_workspace("fruit", "import_host_experiment", artifact="host-run",
                 workspace_id=project["workspace_id"],
                 expected_revision=project["revision"])
```

Core verifies the result files and the digest of the opaque state before
committing one run. The catalog reports `model_retained=true` and
`validation_level=native_results_and_opaque_host_bytes`. Both backup and
`export_run` include the fitted bytes. Treat these exports as private.
`import_experiment` refuses this profile to prevent losing the state.

For a package with several independently replayable fitted outputs, use
`host_refit` with `codec`, `sha256` and an `outputs` list. Keep the package
in a single `host_state` file. Each list item carries an `output_binding_id`,
`artifact_id`, `variant_id`, `producer_port`, `controller_id`,
`controller_version` and `requirement`. Its node, port and variant must
identify a linked final training or held-out measurement. At least one
output must belong to the selected variant. A list needs at least two
outputs with distinct binding IDs, artifact IDs and measurement identities.
Several ranks can reuse a producer if they agree on the controller, version
and runtime requirement. The catalog lists that producer once. The host
checks the bindings against the package before loading any fitted state.
When appending a prediction from that package, include the selected
`output_binding_id` alongside `run_id` and `sha256` in `source_run`.
Core checks that identity in the transaction that appends the prediction.
Single-output models keep the original two-field source reference.

In linked predictions with partially observed targets, the manifest uses
`dag-ml.score-links.v2`. When a row has a `y_true_mask`, reshape it with
`y_true_shape` in row-major order. A false bit denotes an absent target.
The zero at that position in `y_true` is a storage placeholder. The same
row can contain an observed zero with a true bit. Use the linked report
for measurements and preserve the mask when exporting raw values.

A stack fitted without a held-out partition may have no terminal REFIT
prediction. In that case the DAG manifest can supply a
`dag-ml.refit-lineage.v1` record under `refit_lineage`. It links one
actual artifact to the controller, selected variant and measured validation
folds. The catalog reports `native_results_and_unmeasured_host_refit`.
The validation rows remain out-of-fold measurements. No terminal score or
prediction is created. The lineage run ID belongs to the underlying execution,
may be reused by an engine, and is separate from the workspace run ID.
Pin the workspace identity, revision and experiment digest for replay.

Queries require no controller. Use `plan_installations` and
`verify_installations` before explicit replay in a trusted host.
Core does not deserialize the state or attest that it implements the
reported model. A matching file digest alone cannot establish trust in
the publisher or grant permission to execute the model.

### Page prediction blocks across closed experiments

Select one or more distinct native run IDs from `list`. Each must identify
an imported `nirs4all.experiment.v2`. A pair of model retention choices
contributes its common predictions once. The request order determines
the run order. Within each run, the reader preserves DAG file order.

```python
request = dict(run_ids=["dense.2", "dense.1"], limit=2,
               filters={"partition": "validation", "target_name": "y"})
while True:
    reply = native_workspace("fruit", "query_predictions", read_only=True, **request)
    page = reply["result"]
    for block in page["rows"]:
        row = block["prediction"]
        print(block["run_id"], block["row_index"], row["variant_id"],
              row["model_name"], row["fold_id"], row["y_pred_shape"])
    if page["next_cursor"] is None:
        break
    request["cursor"] = page["next_cursor"]
```

`limit` counts whole DAG V2 prediction blocks. Each `row_index` is the
zero-based position in the original run before filtering. The optional
`filters` object combines exact string matches on `variant_id`, `model_name`
(the producer node for Core training), `partition`, `fold_id` and
`refit_context`. An empty fold ID matches the stored empty string.
`sample_id` and `target_name` select blocks containing the supplied ID
or name. **All samples and targets in a matching block are returned.**
An empty result has empty `rows` and a null `next_cursor`. A matching label
or ID across runs establishes neither alignment nor score comparability.
Core does no joining, aggregation, ranking or selection.

Pass the cursor back unchanged with the same run order and filters.
The page size may change. A different catalog revision returns
`stale_prediction_cursor` unless an explicit `expected_revision` check
already failed with `revision_conflict`. Restart from the first page to read one
consistent revision. A different workspace, selection or altered
position fails cursor validation.

Core verifies the stored experiment index and stages the three
digest-checked result files in a private temporary directory for
`dag_ml_results::read_native_results`. It does not open the fitted model.
The DAG reader loads one complete run at a time,
including on continuation within a run. A page may scan ahead to find
the next matching block. The block count imposes no bound on bytes,
memory, or the number of files read. Core verifies the files of each
run reached by the scan.

This profile requires explicit nonempty sample IDs, distinct nonempty
target names, variant, producer and partition. Predictions have shape
`[sample_count, target_width]` or, for a single target, `[sample_count]`.
The reader preserves the original rank. Any truth array must match the
prediction shape. Optional weights must align with the samples. When the scan reaches a run, Core checks every
block before applying filters or pagination. One block with probabilities,
missing identity or unsupported shapes refuses the entire run, even if
the requested page would omit that block. Querying a multimodal append returns
`unsupported_prediction_profile`. Use `query` for its masked evidence.

## Private backup and opaque state

Use `native_workspace("fruit", "verify_objects", read_only=True)` to check
the objects a backup would copy without creating a destination. Core reads
the catalog at the returned revision and releases the SQLite transaction
before checking the bytes. Each distinct digest contributes once to
`result.object_count` and `result.total_bytes`. These totals exclude the
catalog and unreferenced files. Verification and backup ignore staged
objects and refuse missing, corrupt or symlinked members. Neither operation
decodes opaque state or tests replay.

Use a new local directory with an existing parent. The backup has the same
workspace ID and revision. Open the copy directly to restore it. Keep one
active copy per identity. There is no reconciliation of divergent writes.

```python
native_workspace("fruit", "backup", destination="saved", read_only=True)
native_workspace("saved", "list", read_only=True)
```

SQLite copies the catalog at one committed revision. Core then releases
the read transaction and streams only referenced immutable objects, checking
their SHA-256 before publication. A missing or corrupt object fails the
copy. Writers may stage or append while the backup copies objects.
A backup directory is private, including retained fitted states. Use
`pack` for the whole-project archive and `unpack` to restore one.
See the [stored ZIP layout and validation](WORKSPACE_BROWSER_TRANSPORT.md).
Manage local runtime installations and execution authorization separately.

To retain an unavailable controller's original bytes, supply this optional
`state` field to `register` alongside the requirements. Use the actual
expected digest from the producer. The input path is local to this request.

```python
state = {"artifact": "refit.bin", "codec": "example.v1", "sha256": expected_digest}
native_workspace("fruit", "register", artifact_id="custom",
                 controller="lab.regressor", requirements=requirements, state=state)
native_workspace("fruit", "export_state", artifact_id="custom",
                 destination="restored.bin", read_only=True)
```

The catalog carries just the codec identifier and digest for the state.
Core never decodes these bytes, even if a matching runtime is installed.
Only the originating host can decide whether to trust and load them.
The copy operations permit a read-only source and refuse existing
destinations. An external reference without retained state returns
`missing_state` on extraction.

## Qualification

Use the [shared installed journey](https://github.com/GBeurier/nirs4all-core/blob/main/tests/parity/workflows/README.md).
The separate Python tests in `bindings/python/tests/test_native_workspace.py`
exercise interruption, idempotency, forged scores and damaged objects.
