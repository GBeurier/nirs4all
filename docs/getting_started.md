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

JavaScript needs its npm packages only. R, Octave, Rust, Python and the command line use
the Methods library `libn4m`, and R, Octave and the command line use the Core program:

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

The training functions take a JSON record of the schema `nirs4all.dataset.v1`. This is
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

`nirs4all_from_formats()` reads the CSV file. It gives a matrix `X` and a vector `y`,
which the function `record()` below writes as a data record.

```r
library(nirs4all)
record <- function(file, X, y = NULL) {
  ids <- I(rownames(X)); n <- I(nrow(X)); empty <- setNames(list(), character())
  part <- if (is.null(y)) "predict" else "train"
  source <- list(name = "spectra", sample_ids = ids, representation_id = "signal_1d",
    axes = c("sample", "wavelength"), feature_names = NULL, axis_units = empty, axis_coordinates = empty,
    array = list(dtype = "float64", shape = dim(X), values = unname(X)))
  dataset <- list(schema = "nirs4all.multimodal-dataset", schema_version = 1, name = "protein",
    sample_ids = ids, sources = list(source),
    y = if (!is.null(y)) list(dtype = "float64", shape = n, values = I(unname(y))),
    target_names = I("protein"), groups = NULL,
    partitions = list(dtype = paste0("<U", nchar(part)), shape = n, values = I(rep(part, n))))
  value <- list(schema = "nirs4all.dataset.v1", schema_version = 1, origin_ids = ids,
    fold_ids = I(rep(NA, n)), dataset = dataset)
  writeLines(jsonlite::toJSON(value, auto_unbox = TRUE, null = "null", na = "null", digits = NA), file)
}
train <- nirs4all_from_formats("spectra.csv", target = "protein")
record("train.json", train$X, train$y)
record("new.json", nirs4all_from_formats("new.csv")$X)

model <- nirs4all_n4a_produce("train.json", "recipe.json", "model.n4a")
for (score in model$report$training_outcome$score_set$reports)
  if (identical(score$partition, "validation") && identical(score$fold_id, "avg"))
    cat(score$variant_id, "RMSE", score$metrics$rmse, "\n")

prediction <- nirs4all_n4a_predict(model, record = "new.json", partition = "predict")
data.frame(sample = prediction$sample_ids, protein = prediction$values[, 1])
```

To open a file made in another language, use `model <- nirs4all_n4a_inspect("model.n4a")`.

### JavaScript (Node.js)

```bash
npm install nirs4all @nirs4all/methods@~1.11.0 @nirs4all/io-wasm@~0.8.0 \
  @nirs4all/formats-wasm@~0.6.0 dag-ml-wasm@~0.13.0
```

```js
import fs from 'node:fs';
import formats from '@nirs4all/formats-wasm';
import { dataset } from '@nirs4all/io-wasm/public-dataset';
import { produceN4aNative, predictN4aNative } from 'nirs4all';

function read(file) {
  const rows = formats.openBytes(file, new Uint8Array(fs.readFileSync(file)));
  return { X: rows.map((row) => Array.from(Object.values(row.signals)[0].values)),
    y: rows.map((row) => row.targets.protein), sampleIds: rows.map((row) => row.metadata.sample_id) };
}
const bytes = (record) => new TextEncoder().encode(JSON.stringify(record));

const train = read('spectra.csv');
const trainRecord = dataset({ spectra: train.X },
  { sampleIds: train.sampleIds, y: train.y, targetNames: ['protein'] });
const { archiveBytes, view } = await produceN4aNative(bytes(trainRecord),
  { sourceId: 'spectra', recipe: JSON.parse(fs.readFileSync('recipe.json', 'utf8')) });
fs.writeFileSync('model.n4a', archiveBytes);
for (const { variant_id, partition, fold_id, metrics } of view.training.outcome.score_set.reports) {
  if (partition === 'validation' && fold_id === 'avg') console.log(variant_id, 'RMSE', metrics.rmse);
}

const fresh = read('new.csv');
const newRecord = dataset({ spectra: fresh.X }, { sampleIds: fresh.sampleIds,
  targetNames: ['protein'], partitions: fresh.sampleIds.map(() => 'predict') });
const { replay, sampleIds } = await predictN4aNative(new Uint8Array(fs.readFileSync('model.n4a')),
  { entrypoint: 'predict-external', sourceId: 'spectra', partition: 'predict', record: bytes(newRecord) });
const { sample_ids: order, values } = replay.outputs[0].predictions[0];
for (const id of sampleIds) console.log(id, values[order.indexOf(id)][0]);
```

### MATLAB and Octave

Write `train.json` and `new.json` with the function below, saved as `write_record.m`:

```matlab
function write_record(file, ids, X, y)
% Write a nirs4all.dataset.v1 record. Without Y, the samples are to predict.
part = 'predict'; target = NaN; n = numel(ids); empty = containers.Map();
if nargin > 3
    part = 'train'; target = struct('dtype', 'float64', 'shape', {{n}}, 'values', y(:));
end
source = struct('name', 'spectra', 'sample_ids', {ids}, 'representation_id', 'signal_1d', ...
    'axes', {{'sample', 'wavelength'}}, 'feature_names', NaN, 'axis_units', empty, ...
    'axis_coordinates', empty, 'array', struct('dtype', 'float64', 'shape', size(X), ...
    'values', {nirs4all.matrixRows(X)}));
dataset = struct('schema', 'nirs4all.multimodal-dataset', 'schema_version', 1, 'name', 'protein', ...
    'sample_ids', {ids}, 'sources', {{source}}, 'y', target, 'target_names', {{'protein'}}, ...
    'groups', NaN, 'partitions', struct('dtype', sprintf('<U%d', numel(part)), 'shape', {{n}}, ...
    'values', {repmat({part}, n, 1)}));
record = struct('schema', 'nirs4all.dataset.v1', 'schema_version', 1, 'origin_ids', {ids}, ...
    'fold_ids', {num2cell(nan(1, n))}, 'dataset', dataset);
out = fopen(file, 'w'); fwrite(out, nirs4all.nativeJSON(record, true)); fclose(out);
end
```

Then read the tables, train and predict:

```matlab
split = @(file) cellfun(@(row) strsplit(row, ';'), ...
    strsplit(strtrim(strrep(fileread(file), ',', '.')), sprintf('\n'))(2:end), 'UniformOutput', false);
table = vertcat(split('spectra.csv'){:}); values = str2double(table(:, 2:end));
write_record('train.json', table(:, 1), values(:, 1:end-1), values(:, end));
table = vertcat(split('new.csv'){:});
write_record('new.json', table(:, 1), str2double(table(:, 2:end)));

model = nirs4all.n4aProduce('train.json', 'recipe.json', 'model.n4a');
reports = model.report.training_outcome.score_set.reports;
for k = 1:numel(reports)
    score = reports(k); if iscell(score), score = score{1}; end
    if strcmp(score.partition, 'validation') && isequal(score.fold_id, 'avg')
        printf('%s RMSE %g\n', score.variant_id, score.metrics.rmse);
    end
end
prediction = nirs4all.n4aPredict(model, 'record', 'new.json', 'partition', 'predict');
[prediction.sampleIds(:), num2cell(prediction.values)]
```

This second block uses the short indexing of Octave. In MATLAB, store the result of each
call in a variable before you index it. To open a file made in another language, use
`model = nirs4all.n4aInspect('model.n4a')`.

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

The functions of this section write the standard `.n4a` file. The shorter functions
`run` (Python `core.run`, JavaScript, Octave) and `nirs4all_native_run` (R) write another
kind of `.n4a` file, for a fixed SNV, Savitzky-Golay and PLS recipe. Open that one with
`predict` or `nirs4all_native_predict`. The functions for the standard file refuse it with
the message `UnknownRequiredFeatures(["native-methods-package@1"])`. A file that the JavaScript
`run` wrote opens in JavaScript only. To exchange models between languages, use the
functions of this section.
