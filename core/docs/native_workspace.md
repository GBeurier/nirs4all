# Native project history

A workspace is a folder that keeps runs with their scores, predictions and models, named recipes,
predictions, and the records of other programs. Treat the folder as private, and work on a trusted
local file system. To look into it, you need neither a worker nor the library of Methods.

## A round trip

The option `workspace_path` of a run names the folder, and `workspace` runs one operation on it. Each
call opens and closes the catalog.

```python
import nirs4all
from nirs4all import workspace

result = nirs4all.run(recipe, dataset, name="ridge", workspace_path="fruit")
runs = workspace("fruit", "find_runs", read_only=True)
workspace("fruit", "export_model", run=runs[0]["run_id"], destination="ridge.n4a")
```

To read the scores, the predictions and the models, use [`open_workspace`](workspace-session-bridge.md): its `results` has all
the questions on results. The operations of this page are those of the catalog.

In R, use `nirs4all_workspace("fruit", "list", read_only = TRUE)`.
In Octave and MATLAB, the fields of an operation are pairs of a name and a value:

```matlab
runs = nirs4all.workspace('fruit', 'find_runs', 'read_only', true);
[view, text] = nirs4all.workspace('fruit', 'find_runs', 'run', runs(1).run_id, 'read_only', true);
```

The [Node reader](../examples/adapters/read-workspace.mjs) and
[Go reader](../examples/adapters/read-workspace.go) use only the CLI
and their standard libraries. Set `NIRS4ALL_CORE_CLI` to the executable
or put it on PATH. The optional second argument selects one run.

```sh
node examples/adapters/read-workspace.mjs fruit
node examples/adapters/read-workspace.mjs fruit batch.1
go run examples/adapters/read-workspace.go fruit batch.1
go run examples/adapters/read-workspace.go fruit batch.1 --revision 2
```

The Go reader writes the exact answer of Core to stdout. Pass `--revision REVISION` with
the inspected catalog revision to reject a stale read.

Keep the original JSON for lossless exchange. R exposes it as
`attr(response, "native_json")`. Octave exposes the second output, and JavaScript
`native_json(answer)`. Re-encoding decoded host arrays can change singleton
dimensions and integer precision. In every language, `expected_revision` refuses a
workspace that has changed since you read it.

### Node and browser access

In Node, `workspace(path, operation, fields)` runs an operation. Its fields have the names of the
[command contract](#command-contract) in snake_case. A recipe given as JSON text keeps its exact numbers.
Choose the paths in the program, never from an input that you do not trust.

```js
import { workspace, native_json } from 'nirs4all';

const [run] = await workspace('fruit', 'find_runs', { read_only: true });
const view = await workspace('fruit', 'find_runs', { run: run.run_id, read_only: true });
const exact = native_json(view);
```

A page cannot open a workspace, which is a folder. It reads a `.zip` file of results with `open_results(bytes)`. See
[workspace and browser transport](WORKSPACE_BROWSER_TRANSPORT.md).

## Discover workspace operations

Run `nirs4all-core-archive workspace-capabilities` without any project,
input file or Methods library. Python and R expose
`nirs4all.command("workspace-capabilities")` and `nirs4all_command("workspace-capabilities")`.
In JavaScript use `command('workspace-capabilities')`, and in Octave
`nirs4all.command('workspace-capabilities')`.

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
  `expected_revision`.

The Python `open_workspace` handle requires its own revision for each read.
`open_workspace(path, snapshot=True)` reads with `at_revision` instead, so
another process can write while you read. In JavaScript, pass `at_revision` to
`workspace`.

| Operation | Fields and semantics |
| --- | --- |
| create | `project_id` and optional `folders`, folders of results to add: the workspace appears with all of them or not at all. Starts at revision zero. By default, requires a new directory under an existing parent. Set `allow_existing_directory=true` to initialize a directory allocated by the host. Core reserves `objects/` and `catalog.sqlite` without replacing either name and leaves unrelated files alone. |
| register_dataset | `dataset_id`, `artifact` and optional boolean `retain`. Read an IO public dataset JSON file. By default only the IO content fingerprint is registered. |
| verify_dataset | `dataset_id` and `artifact`. Match a supplied dataset to a registered identity, including after relocation. |
| export_dataset | `dataset_id` and `destination`. Extract an explicitly retained original into a new file. |
| save_recipe | `recipe_id` and `pipeline`, or `from_run`, the ID of a stored run. Optional `category`, `description`, `tags` and `replace`. See [Named recipes](#named-recipes). |
| find_runs | Optional `run`, `dataset`, `project` (one or several), `status` (`finished` or `failed`), `started` with the days `min` and `max`, and `order`, `newest` (default) or `best`. List the runs with their name, dates, dataset, project, best model with its score, and number of models, or their error. |
| set_project | `run`, one or several, and `project`. Put these runs in a project. A null takes them out. |
| projects | List the projects with the number of their runs. |
| rename_project | `old` and `new`. |
| find_recipes | Optional `category`, `tags` and `text`. List the named recipes without their steps. |
| read_recipe | `recipe_id`. Return a named recipe with its description. |
| remove_recipe | `recipe_id`. Remove a named recipe. Its name is free again. |
| add | `folder`, a folder of results that `run` or `save` wrote, with one or several runs, and an optional `record`. Every run of the folder is added, or none. See [Move one run](#move-one-run). |
| record_failed_run | `run_id` and `error`, optional `recipe` (its name), `dataset`, `started`, `completed` and `trials`, the finished trials of its search. List a run that ended with an error. The option `workspace_path` of a run does it. |
| merge | `source`, the folder of another workspace, and optional `dataset`, to copy only what was made on these datasets. See [Merge two workspaces](#merge-two-workspaces). |
| identity | Return the schema, workspace ID, project ID and revision with a null result. No receipt enumeration or artifact reads. |
| list | Read a consistent catalog revision including recipes, run references, unavailable host requirements and saved predictions. By default, this reads metadata only. Pass `verify_objects: true` to check the SHA-256 of every object referenced by that same revision before returning the catalog. |
| save_predictions | `predictions`, a name, `folder`, a folder of results with the predictions of one model, and optional `metadata`. Keep the predictions of new samples. |
| saved_predictions | List the saved predictions. |
| append_record | `profile`, `record_id`, `fingerprint`, `payload_json` and optional `references`. Store a host result and return its catalog summary. |
| read_record | `profile` and `record_id`. Verify and return the four original fields. An absent pair returns JSON null. |
| read_records | `profile`, optional nonnegative `offset` and `limit`. Verify and return that profile's records, newest first, from one revision. No match gives an empty array. A damaged selected object fails the read. |
| register | `artifact_id`, `controller`, `requirements`. Record an unavailable external prediction dependency. Each node has a unique `node`, a `runtime` identifier and a lowercase `lock_sha256` reference. Optionally retain opaque state as described below. |
| verify_objects | Check the SHA-256 of every referenced object at one revision. Return `object_count` and `total_bytes` by distinct digest. |
| remove_run | Retire `run`, one or several, finished or failed. Optional `workspace_id`. Requires the current `expected_revision`. |
| remove_predictions | `run`, `models` (one or several) and optional `dry_run`. Delete the predictions and the files of these models, and keep their scores. The answer has the number of `bytes`. With `dry_run=true`, only count them. |
| retire_referenced_runs | Publish a host record and retire all runs named by its typed references in a single transaction. Requires `expected_workspace_id` and `expected_revision`. |
| backup | `destination`. Copy the committed revision to a new directory outside the project. |
| pack | `destination`. Export a pinned committed revision as a stored `.n4w` ZIP outside the source workspace. Returns the archive SHA-256. |
| unpack | `archive`. Verify and publish a native `.n4w` archive at the absent directory named by `--workspace`. |
| export_run | `run`, `destination`. Write the folder of results of a run to a new directory. Returns the entry of the run. |
| export_model | `run`, `destination`, optional `model` and `contents`. Write a model of a run, the best one by default, to a new `.n4a` file. See [`.n4a` files](n4a_native_actions.md). |
| export_state | `artifact_id`, `destination`. Extract verified opaque bytes into a new file outside the project. |
| predict_matrix | `run`, numeric `x` rows, optional `model` and ordered `sample_ids`; `metadata` for a recipe with a branch by metadata. A model that reads several sources, or the repetitions of a sample, needs `dataset` in their place. Predicts with a model of the run, the best one by default. Requires local `--methods-library`, and the host of each operator that Methods does not have. Returns ordered `y_pred` rows, `shape`, `sample_ids`, `intervals`, `metadata`, and `model_name`. |

All catalog entry IDs share one namespace. Use ASCII letters, digits,
period, underscore, colon and hyphen. Repeating an identical write returns
the original revision. A different entry at that ID fails with
`identity_conflict`. Reads use a read-only SQLite connection.
`read_only` additionally rejects mutation before opening a directory.

### Keep every run

The option `workspace_path` of a run names a folder. Core creates the workspace when the folder has
none. Each run of a DSL recipe is stored when it ends.

```python
import nirs4all
from nirs4all import workspace

result = nirs4all.run(recipe, dataset, workspace_path="fruit")
workspace("fruit", "find_runs", read_only=True)
```

It is `'workspace_path', 'fruit'` in Octave, `{ workspace_path: 'fruit' }` in JavaScript and the field
`workspace` of the record of `run`. `find_runs` shows the name, the status and the
dates of each run. A run that ended with an error has the status `failed`, its error, and in `trials` the finished trials of `tuning`. It has
no result, so no ranking reads it, and `list` has it in `failed_runs`, apart from `runs`. When
a run with the same ID finishes later, for example from its checkpoint, only the finished run
is listed.

### Named recipes

A workspace keeps recipes under a name. A recipe is a list of steps, a mapping with the list
`pipeline`, or a recipe with its `schema`. `read_recipe` gives the form that every language
runs. Core checks the form of the recipe and not its operators: use `recipe-check` before.

```python
workspace("fruit", "save_recipe", recipe_id="snv.pls", pipeline=[
    {"class": "n4m:preprocessing.scatter.snv"},
    {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 10}}},
], category="regression", tags=["reference"], description="The first model to try")
workspace("fruit", "save_recipe", recipe_id="best", from_run=result.best.run)
found = workspace("fruit", "find_recipes", tags=["reference"])
recipe = workspace("fruit", "read_recipe", recipe_id=found[0]["recipe_id"])
nirs4all.run(recipe["pipeline"], dataset, workspace_path="fruit")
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
from nirs4all import workspace

identity = {"profile": "example.study.v1", "record_id": "étude:1"}
text = '{"trials":[{"number":0,"loss":0.12300}]}'
workspace("fruit", "append_record", **identity,
                 fingerprint="study:001", payload_json=text)
record = workspace("fruit", "read_record", read_only=True, **identity)
assert record["payload_json"] == text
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
page = workspace("fruit", "read_records", read_only=True,
                        profile="example.study.v1", offset=0, limit=20)
for record in page:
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
that publishes the result. The digest of a run is the `sha256` of its entry. A record reference uses the envelope hash
from the catalog, with the original spelling of `payload_json`. Here `run_entry`, `dataset_entry` and `note` are catalog entries.

```python
references = [
    dict(kind="run", run_id=run_entry["run_id"], sha256=run_entry["sha256"]),
    dict(kind="dataset", dataset_id=dataset_entry["dataset_id"], sha256=dataset_entry["sha256"]),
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

`add` also accepts one complete record in `record`. Its references must include an added run
and the `sha256` of its entry, which is the SHA-256 of the file `run.json` of the run. Core publishes the runs and the
record in a single transaction, and the response has both in `runs` and `record`. Failure to resolve any reference leaves
no new entry visible. Retrying an identical publication returns the original revision.

Open a workspace of an earlier version with the version that wrote it. Use a new directory for new runs.

### Keep predictions of new samples

`save_predictions` keeps the predictions of one model under a name. In a language, give the answer of `predict`, or
predictions that another program made:

```python
from nirs4all import open_workspace, predictions

with open_workspace("fruit") as project:
    project.save_predictions(result.best.predict(X_new, sample_ids=names), "harvest 2027")
    other = predictions(values, sample_ids=names, name="instrument software")
    project.save_predictions(other, "harvest 2027, instrument")
    print(project.saved_predictions())
    again = project.load_predictions("harvest 2027")
```

They are not runs: no ranking of models reads them.

### Register and relocate a dataset

Use the JSON document of a dataset (`to_dict` in Python). Keep the
file yourself or explicitly ask Core to retain the original. Registration
does not persist its path or load any Methods library.

```python
workspace("fruit", "register_dataset", dataset_id="harvest.1",
                 artifact="harvest.json")
workspace("fruit", "verify_dataset", dataset_id="harvest.1",
                 artifact="relocated/harvest.json", read_only=True)
```

`verify_dataset` compares the content: a change of a value, a label, a mask or a name is found, and
the indentation of the JSON does not count. Use a new dataset ID when the content changes.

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
{"schema":"nirs4all.native-workspace.v1","expected_workspace_id":"b7f829094328c103268b8b4577a33569","expected_revision":2,"read_only":true,"operation":{"name":"find_runs","run":"batch.1"}}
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
Adding a folder can publish multiple entries at once. Always read
the current revision instead of inferring it by adding one.

The SQLite catalog indexes immutable files under `objects/`. Publication
flushes the validated bytes and directory before committing the reference.
An interrupted writer can leave an unreferenced file, which `backup` does not copy.
Move the entire closed directory together. Scores come directly from DAG-ML.

A workspace does not import untrusted catalogs, run external controllers, recover missing dependencies, or support
several programs that write over a network disk.

## Retire a run and compact a copy

Back up the project before retiring a run. Check the workspace identity,
revision and run ID together before removing the run.

```python
from nirs4all import open_workspace, workspace

view = open_workspace("fruit")
receipt = workspace("fruit", "remove_run", run="batch.2",
                           workspace_id=view.workspace_id,
                           expected_revision=view.revision)
```

Recipes and host records remain available, with the digests that they cite.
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
`retired_count`, the number of these runs.

The host determines group membership and closure at the pinned revision.
Use a stable marker ID. A stale revision or a conflicting marker aborts the
whole operation. After a lost response, reopen and inspect that marker
before deciding whether to submit another request. References from other
host records may point to a retired run.
An identical retry with the current revision returns that receipt.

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
receipt = workspace("fruit", "merge", source="colleague")
receipt["copied"]    # {"run": 3, "recipe": 1}
receipt["left_out"]  # [{"kind": "recipe", "id": "best", "reason": "this workspace has ..."}]
```

An entry stays out when this workspace has another content under its name, or when its run was
removed here. The entries that cite it stay out too. A second merge copies nothing.

## Move one run

`export_run` writes a run to a folder, and `add` puts it in another workspace with the same bytes and the same ID. `merge`
copies everything.

```python
workspace("fruit", "export_run", run=result.best.run, destination="selected", read_only=True)
workspace("second", "create", project_id="second")
added = workspace("second", "add", folder="selected")
print(added["runs"][0]["run_id"])
```

- Adding the same run again changes nothing, or adds the files that this workspace did not have, as the models of a run that was
  first added without them.
- Another content under the same ID fails with `identity_conflict`, and a run that was removed here is refused.
- The folder is that of `save`, of `results_path` or of the command `run`. `open_results` reads it without a workspace.

## Private backup and opaque state

Use `workspace("fruit", "verify_objects", read_only=True)` to check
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
workspace("fruit", "backup", destination="saved", read_only=True)
workspace("saved", "list", read_only=True)
```

SQLite copies the catalog at one committed revision. Core then releases
the read transaction and streams only referenced immutable objects, checking
their SHA-256 before publication. A missing or corrupt object fails the
copy. Writers may add entries while the backup copies objects.
A backup directory is private, including retained fitted states. Use
`pack` for the whole-project archive and `unpack` to restore one.
See the [stored ZIP layout and validation](WORKSPACE_BROWSER_TRANSPORT.md).

To retain an unavailable controller's original bytes, supply this optional
`state` field to `register` alongside the requirements. Use the actual
expected digest from the producer. The input path is local to this request.

```python
state = {"artifact": "refit.bin", "codec": "example.v1", "sha256": expected_digest}
workspace("fruit", "register", artifact_id="custom",
                 controller="lab.regressor", requirements=requirements, state=state)
workspace("fruit", "export_state", artifact_id="custom",
                 destination="restored.bin", read_only=True)
```

The catalog carries just the codec identifier and digest for the state.
Core never decodes these bytes, even if a matching runtime is installed.
Only the originating host can decide whether to trust and load them.
The copy operations permit a read-only source and refuse existing
destinations. An external reference without retained state returns
`missing_state` on extraction.

## Qualification

Use the [installed file exchange](https://github.com/GBeurier/nirs4all/blob/main/core/tests/parity/workflows/README.md).
The separate Python tests in `bindings/python/tests/test_native_workspace.py`
exercise interruption, idempotency, forged scores and damaged objects.
