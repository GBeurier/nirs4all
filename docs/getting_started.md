# Getting started

To train a model on a table and use it in another language, start with
[A first model in R, JavaScript, Octave, Rust or the command line](#a-first-model-in-r-javascript-octave-rust-or-the-command-line).

The first sections walk through the Python binding, which exposes the verified public
surface of `nirs4all-core`. The aggregate delegates all real work to the upstream
engines, so its API is mostly about **reaching the upstream domains** and
**parsing/running the portable pipeline subset**.

## Import

The Python distribution is `nirs4all-core` but the import package is
`nirs4all_core`:

```python
import nirs4all_core as n4core
```

## Inspect which upstreams are available

`nirs4all-core` does not vendor the engines — it imports them lazily when an
upstream is installed. Check what is reachable in your environment:

```python
import nirs4all_core as n4core

# {'dag_ml': False, 'dag_ml_data': False, 'formats': False,
#  'io': False, 'datasets': False, 'methods': False}
print(n4core.available_upstreams())

# A serializable status table with the resolved candidate and role per upstream
for entry in n4core.upstream_status():
    print(entry["key"], entry["available"], entry["role"])
```

The six registered upstreams are `dag_ml`, `dag_ml_data`, `formats`, `io`,
`datasets`, and `methods`.

## Reach an upstream domain

The top-level lazy proxies resolve the underlying upstream module on first
attribute access. Install the matching extra (for example
`pip install "nirs4all-core[methods]"`) before using one:

```python
import nirs4all_core as n4core

# Lazily resolves nirs4all-methods (or its known candidates) on first use.
methods = n4core.methods.module()

# Or raise a clear error if an upstream is missing:
formats = n4core.require_upstream("formats")
```

If an upstream is not installed, `require_upstream` raises an `ImportError` that
lists the import candidates it tried — `nirs4all-core` never falls back to a fake
local implementation.

## Parse a portable pipeline definition

`nirs4all-core` accepts the same JSON/YAML pipeline-definition envelope as the
full Python `nirs4all`, restricted to the portable operator subset
(including Kennard–Stone, SPXY, SNV, Savitzky–Golay and PLS).

```python
import nirs4all_core as n4core

definition = n4core.load_pipeline_definition(
    {
        "name": "snv-pls",
        "pipeline": [
            {"class": "nirs4all.operators.splitters.KennardStoneSplitter", "params": {"test_size": 0.25}},
            {"class": "nirs4all.operators.transforms.StandardNormalVariate"},
            {
                "model": {
                    "class": "sklearn.cross_decomposition.PLSRegression",
                    "params": {"n_components": 4},
                },
                "name": "PLS-4",
            },
        ],
    }
)

print(definition.name)        # "snv-pls"
print(definition.as_dict())   # canonical descriptor
```

The loader also accepts a direct list of steps, a mapping with `pipeline` or
`steps`, a JSON/YAML file path, or JSON/YAML text.

## Choose where to split

Order determines the coordinates for a distance-based holdout.
In the recipe above, Kennard–Stone selects spectra using the original X.
Move SNV before the splitter to use normalized spectra. A scaler after
the splitter changes the model inputs but leaves the split unchanged.

For regression, replace the splitter with
`{"class": "n4m.SPXY", "params": {"test_size": 0.25}}` to include
distances between calibration targets. Both designs accept a prefix
of X-only preprocessing steps. The model learns its own transforms
from the selected training rows. Temporary transforms for choosing
the split are discarded. Place filters, selectors, training augmentation
and branches after the split. Supply only calibration rows and reserve
any independent test set for later evaluation.

## Run the portable subset

Executing the portable pipeline runs it through `nirs4all-methods` and is parity
gated against the full Python `nirs4all` oracle. With the `methods` extra and a
local `libn4m` available, pass a dense `PortableDataset` (its `X` / `y`
matrices):

```python
import numpy as np
import nirs4all_core as n4core

dataset = n4core.PortableDataset(
    X=np.asarray(X),  # shape (n_samples, n_wavelengths)
    y=np.asarray(y),  # shape (n_samples,)
)

result = n4core.run_portable_pipeline(definition, dataset)
print(result["evaluation"])  # scope=selection_validation, independent_test=False
```

For a holdout, `result["splitter"]` records the canonical `type` and
`params.test_size`. Its optional `distance_prefix_length` counts the preprocessing
steps before the splitter. An absent count means raw X. The separate `split`
keeps the original `kind`, `trainIndices` and `testIndices` in owner order.
Training without a holdout omits `splitter`.

The reported RMSE is the score used to select a component count. It is not an
independent test estimate after selection. With no splitter, the runner fits
and scores the same rows and reports `scope="training"`. Use the full-library
DAG-ML validation/test paths when an independent evaluation is required.

See [PARITY.md](PARITY.md) for the exact fixtures and the strict
execution-parity gates, and [BINDINGS.md](BINDINGS.md) for the equivalent entry
points in Rust, MATLAB/Octave, and JavaScript/WASM. The R equivalent is in
`nirs4all-r`.

## A first model in R, JavaScript, Octave, Rust or the command line

The example reads spectra from a CSV file, compares PLS models with 2 to 5 components
by cross-validation, saves the best one as `model.n4a` and predicts new samples.
Every language reads the `.n4a` file of the others and gives the same predictions.

`spectra.csv` has semicolons and decimal commas. The first column is the sample
name, then there is one column per wavelength, and the last column is the measured
value. `new.csv` has the same columns without the last one:

```text
sample_id;1100;1120;1140;...;protein
s1;0,412;0,418;0,421;...;12,3
```

`recipe.json` gives the steps and the parameters to compare for the last step:

```json
{"steps": [
   {"method_id": "preprocessing.scatter.snv", "role": "transformer", "params": {}},
   {"method_id": "models.pls.pls_regression", "role": "regressor", "params": {}}],
 "candidates": [{"n_components": 2}, {"n_components": 3}, {"n_components": 4}, {"n_components": 5}]}
```

Every language uses the Methods library `libn4m`, and R, JavaScript, Octave and the command
line use the Core program:

- `cargo install nirs4all --version '~0.11' --locked --bin nirs4all-core-archive` builds
  the Core program.
- The Python package `nirs4all-methods` 1.11 holds the Methods library in its folder
  `n4m/lib`. You can also build it from the
  [Methods sources](https://github.com/GBeurier/nirs4all-methods#build). The compiled file of the
  R package `n4m` cannot replace it.

Then set these variables:

```sh
export NIRS4ALL_CORE_CLI=/path/to/nirs4all-core-archive
export N4M_LIBRARY_PATH=/path/to/libn4m.so
export N4M_EXPECTED_LIBRARY_SHA256=$(sha256sum "$N4M_LIBRARY_PATH" | cut -d ' ' -f 1)
```

### The data record

The functions of Rust and Python and the command line take a JSON record of the schema `nirs4all.dataset.v1`. This is
the smallest one, with two samples and three wavelengths:

```json
{"schema": "nirs4all.dataset.v1", "schema_version": 1,
 "origin_ids": ["s1", "s2"], "fold_ids": [null, null],
 "dataset": {
   "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "protein",
   "sample_ids": ["s1", "s2"],
   "sources": [{
     "name": "spectra", "sample_ids": ["s1", "s2"], "representation_id": "signal_1d",
     "axes": ["sample", "wavelength"], "feature_names": null,
     "axis_units": {}, "axis_coordinates": {},
     "array": {"dtype": "float64", "shape": [2, 3], "values": [[0.412, 0.418, 0.421], [0.398, 0.402, 0.409]]}}],
   "y": {"dtype": "float64", "shape": [2], "values": [12.3, 10.8]},
   "target_names": ["protein"], "groups": null,
   "partitions": {"dtype": "<U5", "shape": [2], "values": ["train", "train"]}}}
```

- Every field above is needed, even when its value is `null` or `{}`. A missing or
  misspelled field gives the message `Invalid dataset fields`.
- `origin_ids` tells which samples come from the same original sample. Repeat the
  sample names when there are no repeated measurements.
- `fold_ids` gives your own folds. With `null` everywhere, Core makes two folds.
- For new samples, set `y` to `null` and write `predict` in `partitions`, with the
  dtype `<U7`.

### R

R writes the recipe as a list. The first step makes the five folds, and `_or_` gives the
numbers of components to compare:

```r
library(nirs4all)
train <- read.csv2("spectra.csv", row.names = 1, check.names = FALSE)
new <- read.csv2("new.csv", row.names = 1, check.names = FALSE)
data <- nirs4all_dataset(as.matrix(train[names(new)]), train$protein, sample_ids = rownames(train))

recipe <- list(
  list(split = "n4m:splitters.spxy_fold", n_splits = 5),
  "n4m:preprocessing.scatter.snv",
  list(model = "n4m:models.pls.pls_regression", n_components = list(`_or_` = 2:5)))
result <- nirs4all_run(recipe, data)
for (row in nirs4all_results(result, "top"))
  cat(row$params$n_components, "components, RMSE", row$rank_score, "\n")
nirs4all_export(result, "model.n4a")

prediction <- nirs4all_predict("model.n4a", as.matrix(new), sample_ids = rownames(new))
data.frame(sample = prediction$sample_ids, protein = prediction$y_pred)
```

This file holds a run. See
[which predict function opens which file](#which-predict-function-opens-which-file).

### JavaScript (Node.js)

```bash
npm install nirs4all @nirs4all/formats-wasm@~0.6.0
```

```js
import fs from 'node:fs';
import formats from '@nirs4all/formats-wasm';
import { export as save, operator, predict, results, run } from 'nirs4all';

function read(file) {
  const rows = formats.openBytes(file, new Uint8Array(fs.readFileSync(file)));
  return { X: rows.map((row) => Object.values(row.signals)[0].values),
    y: rows.map((row) => row.targets.protein), sampleIds: rows.map((row) => row.metadata.sample_id) };
}
const recipe = [
  { split: 'n4m:splitters.spxy_fold', params: { n_splits: 5 } },
  operator('n4m:preprocessing.scatter.snv'),
  { _range_: [2, 5], param: 'n_components', model: operator('n4m:models.pls.pls_regression') }];
const result = await run(recipe, read('spectra.csv'));
for (const row of await results(result, 'top', { n: 4 })) console.log(row.params.n_components, 'components, RMSE', row.rank_score);
await save(result, 'model.n4a');

const { X, sampleIds } = read('new.csv');
const prediction = await predict('model.n4a', X, { sampleIds });
prediction.sample_ids.forEach((id, row) => console.log(id, prediction.y_pred[row]));
```

### MATLAB and Octave

```matlab
[~, text] = system('head -n 1 spectra.csv'); wavelengths = str2double(strsplit(strtrim(text), ';')(2:end-1));
split = @(file) cellfun(@(row) strsplit(row, ';'), ...
    strsplit(strtrim(strrep(fileread(file), ',', '.')), sprintf('\n'))(2:end), 'UniformOutput', false);
train = vertcat(split('spectra.csv'){:}); values = str2double(train(:, 2:end));
fresh = vertcat(split('new.csv'){:});

recipe = ['[{"split": "n4m:splitters.spxy_fold", "params": {"n_splits": 5}}, "n4m:preprocessing.scatter.snv", ' ...
    '{"_range_": [2, 5], "param": "n_components", "model": {"class": "n4m:models.pls.pls_regression"}}]'];
result = nirs4all.run(recipe, struct('X', values(:, 1:end-1), 'y', values(:, end), ...
    'sampleIds', {train(:, 1)}, 'wavelengths', wavelengths));
rows = nirs4all.results(result, 'top', 'n', 4);
for k = 1:4, printf('%d components, RMSE %g\n', rows{k}.params.n_components, rows{k}.rank_score); end
nirs4all.export(result, 'model.n4a');

prediction = nirs4all.predict('model.n4a', str2double(fresh(:, 2:end)), 'sampleIds', fresh(:, 1));
[prediction.sample_ids(:), num2cell(prediction.y_pred)]
```

This example uses the short indexing of Octave. In MATLAB, store the result of each call in a
variable before you index it.

### Command line

`train.json` and `new.json` are data records. The scores are in `trained.json`, under
`training_outcome.score_set.reports`. The predictions are in `predicted.json`, under
`sample_ids` and `values`.

```sh
nirs4all-core-archive n4a-produce --input train.json --recipe recipe.json --source-id spectra \
  --methods-library "$N4M_LIBRARY_PATH" --methods-library-sha256 "$N4M_EXPECTED_LIBRARY_SHA256" \
  --run-id run:1 --container-id model:1 --archive model.n4a --output trained.json
nirs4all-core-archive n4a-predict --archive model.n4a \
  --expected-archive-sha256 "$(sha256sum model.n4a | cut -d ' ' -f 1)" \
  --entrypoint predict-external --input new.json --source-id spectra --partition predict \
  --request-id request:1 --run-id run:2 \
  --methods-library "$N4M_LIBRARY_PATH" --methods-library-sha256 "$N4M_EXPECTED_LIBRARY_SHA256" \
  --output predicted.json
```

### Rust

The crate reads the same two records. Add it with `cargo add nirs4all@0.11 serde_json`.

```rust
use nirs4all::{n4a::open_owned_n4a_bytes, n4a_physical::N4aMemoryBudget};
use nirs4all::{parse_native_recipe_json, predict_n4a_native, produce_n4a_native_with_view};
use nirs4all::{NativeActionRequest, NativeInput, NativeProduceRequest, NativeRuntime, NativeSchemaPolicy};
use std::{env, error::Error, fs, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let (library, sha256) = (env::var("N4M_LIBRARY_PATH")?, env::var("N4M_EXPECTED_LIBRARY_SHA256")?);
    let runtime = || NativeRuntime { library: Path::new(&library), expected_sha256: &sha256 };
    let memory_budget = N4aMemoryBudget::host_allocator();
    let recipe = parse_native_recipe_json(&fs::read_to_string("recipe.json")?, memory_budget)?;
    let model = produce_n4a_native_with_view(NativeProduceRequest {
        record: &fs::read("train.json")?, source_id: "spectra", recipe: &recipe, runtime: runtime(),
        run_id: "run:1", container_id: "model:1", embed_training_record: false, memory_budget,
    })?;
    fs::write("model.n4a", model.container.archive_bytes())?;
    let outcome = serde_json::to_value(&model.training.outcome)?;
    for score in outcome["score_set"]["reports"].as_array().into_iter().flatten() {
        if score["partition"] == "validation" && score["fold_id"] == "avg" {
            println!("{} RMSE {}", score["variant_id"], score["metrics"]["rmse"]);
        }
    }

    let model = open_owned_n4a_bytes(fs::read("model.n4a")?.into(), memory_budget)?;
    let prediction = predict_n4a_native(&model, NativeActionRequest {
        entrypoint: "predict-external", input: NativeInput::External(&fs::read("new.json")?),
        source_id: "spectra", partition: "predict", schema_policy: NativeSchemaPolicy::RequireTrainingSchema,
        request_id: "request:1", run_id: "run:2", memory_budget, runtime: runtime(),
    })?;
    let replay = serde_json::to_value(&prediction.replay)?;
    println!("{}", replay["outputs"][0]["predictions"][0]);
    Ok(())
}
```

### Python

`predict_n4a_native` reads the same file and the same record:

```python
import os
from pathlib import Path
import nirs4all_core as core

prediction = core.predict_n4a_native(
    Path("model.n4a").read_bytes(), record=Path("new.json").read_bytes(),
    entrypoint="predict-external", source_id="spectra", partition="predict",
    request_id="request:1", run_id="run:2",
    methods_library_path=os.environ["N4M_LIBRARY_PATH"],
    methods_library_sha256=os.environ["N4M_EXPECTED_LIBRARY_SHA256"])
print(prediction["replay"]["outputs"][0]["predictions"][0])
```

### Which predict function opens which file

Rust, Python and the command line write the standard `.n4a` file here. `run` in R, JavaScript and
Octave writes a file that holds a run, as `nirs4all.run` in Python. Every language opens it:
`nirs4all_predict` in R, `predict` in JavaScript and Octave, and `core.load_model` in Python.

To open a standard file, use `nirs4all_command("n4a-predict", ...)` in R,
`command('n4a-predict', ...)` in JavaScript and Octave, or `predictN4aNative` in JavaScript.
