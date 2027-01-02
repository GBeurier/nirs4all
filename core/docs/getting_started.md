# Getting started

To train a model on a table and use it in another language, start with
[A first model in R, JavaScript, Octave, Rust or the command line](#a-first-model-in-r-javascript-octave-rust-or-the-command-line).

## Python

Install `nirs4all` with `python -m pip install nirs4all`. Give the recipe first and the data second.

```python
import nirs4all

recipe = [
    {"split": {"class": "n4m:splitters.kennard_stone", "params": {"test_size": 0.25}}},
    {"class": "n4m:preprocessing.scatter.snv"},
    {"model": {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 3}}},
]
result = nirs4all.run(recipe, (X, y))
result.export("model.n4a")
prediction = nirs4all.predict("model.n4a", X_new)
```

## Choose where to split

Order determines the coordinates for a distance-based holdout.
In the recipe above, Kennard–Stone selects spectra using the original X.
Move SNV before the splitter to use normalized spectra. A scaler after
the splitter changes the model inputs but leaves the split unchanged.

For regression, replace the splitter with
`{"split": {"class": "n4m:splitters.spxy", "params": {"test_size": 0.25}}}` to include
distances between calibration targets. Both designs accept a prefix
of X-only preprocessing steps. The model learns its own transforms
from the selected training rows. Temporary transforms for choosing
the split are discarded. Place filters, selectors, training augmentation
and branches after the split. Supply only calibration rows and reserve
any independent test set for later evaluation.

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

### JavaScript (Node.js)

```bash
npm install nirs4all
```

```js
import { export as save, operator, predict, results, run } from 'nirs4all';

const table = (file, columns) => ({ sources: [{ id: 'table', role: 'mixed', input: file, params: { delimiter: ';', decimal_separator: ',' },
  columns: { metadata: ['sample_id'], ...columns, features: 'rest' } }] });
const recipe = [
  { split: 'n4m:splitters.spxy_fold', params: { n_splits: 5 } },
  operator('n4m:preprocessing.scatter.snv'),
  { _range_: [2, 5], param: 'n_components', model: operator('n4m:models.pls.pls_regression') }];
const result = await run(recipe, table('spectra.csv', { targets: ['protein'] }));
for (const row of await results(result, 'top', { n: 4 })) console.log(row.params.n_components, 'components, RMSE', row.rank_score);
await save(result, 'model.n4a');

const prediction = await predict('model.n4a', table('new.csv'));
prediction.sample_ids.forEach((id, row) => console.log(id, prediction.y_pred[row]));
```

### MATLAB and Octave

```matlab
params = struct('delimiter', ';', 'decimal_separator', ',');
table = @(file, columns) struct('sources', {{struct('id', 'table', 'role', 'mixed', 'input', file, 'params', params, 'columns', columns)}});
data = table('spectra.csv', struct('metadata', {{'sample_id'}}, 'targets', {{'protein'}}, 'features', 'rest'));
new = table('new.csv', struct('metadata', {{'sample_id'}}, 'features', 'rest'));

recipe = ['[{"split": "n4m:splitters.spxy_fold", "params": {"n_splits": 5}}, "n4m:preprocessing.scatter.snv", ' ...
    '{"_range_": [2, 5], "param": "n_components", "model": {"class": "n4m:models.pls.pls_regression"}}]'];
result = nirs4all.run(recipe, data);
rows = nirs4all.results(result, 'top', 'n', 4);
for k = 1:4, printf('%d components, RMSE %g\n', rows{k}.params.n_components, rows{k}.rank_score); end
nirs4all.export(result, 'model.n4a');

prediction = nirs4all.predict('model.n4a', new);
[prediction.sample_ids(:), num2cell(prediction.y_pred)]
```

### Command line

`train.json` gives the recipe and the data, and `new.json` the new samples:

```json
{"pipeline": [
   {"split": "n4m:splitters.spxy_fold", "params": {"n_splits": 5}},
   "n4m:preprocessing.scatter.snv",
   {"_range_": [2, 5], "param": "n_components", "model": "n4m:models.pls.pls_regression"}],
 "dataset": {"sources": [{"id": "table", "role": "mixed", "input": "spectra.csv",
   "params": {"delimiter": ";", "decimal_separator": ","},
   "columns": {"metadata": ["sample_id"], "targets": ["protein"], "features": "rest"}}]}}
```

```json
{"dataset": {"sources": [{"id": "table", "role": "mixed", "input": "new.csv",
   "params": {"delimiter": ";", "decimal_separator": ","},
   "columns": {"metadata": ["sample_id"], "features": "rest"}}]}}
```

The scores are in `trained.json`, under `training_outcome.score_set.reports`. The predictions are
in `predicted.json`, under `sample_ids` and `y_pred`.

```sh
nirs4all-core-archive run --input train.json --methods-library "$N4M_LIBRARY_PATH" \
  --run-id protein --output trained.json
nirs4all-core-archive export --input trained.json --destination model.n4a
nirs4all-core-archive predict --archive model.n4a --input new.json \
  --methods-library "$N4M_LIBRARY_PATH" --run-id new --output predicted.json
```

### Rust

Add the crate with `cargo add nirs4all@0.11 serde_json`.

```rust
use nirs4all::n4a::open_owned_n4a_bytes;
use nirs4all::n4a_physical::N4aMemoryBudget;
use serde_json::{json, Value};
use std::{env, error::Error, fs, path::Path};

fn table(file: &str, columns: Value) -> Result<Value, String> {
    let params = json!({"delimiter": ";", "decimal_separator": ","});
    let source = json!({"id": "table", "role": "mixed", "input": file, "params": params, "columns": columns});
    let (read, _warnings) = nirs4all::dataset(json!({"input": {"sources": [source]}}))?;
    Ok(read["dataset"].clone())
}

fn main() -> Result<(), Box<dyn Error>> {
    let library = env::var("N4M_LIBRARY_PATH")?;
    let (library, memory) = (Path::new(&library), N4aMemoryBudget::host_allocator());
    let columns = json!({"metadata": ["sample_id"], "targets": ["protein"], "features": "rest"});
    let request = json!({
        "pipeline": [
            {"split": "n4m:splitters.spxy_fold", "params": {"n_splits": 5}},
            "n4m:preprocessing.scatter.snv",
            {"_range_": [2, 5], "param": "n_components", "model": "n4m:models.pls.pls_regression"}],
        "dataset": table("spectra.csv", columns)?,
    });
    let model = nirs4all::run(&request, "", library, "protein")?;
    for score in model["training_outcome"]["score_set"]["reports"].as_array().into_iter().flatten() {
        if score["partition"] == "validation" && score["fold_id"] == "avg" {
            println!("{} RMSE {}", score["variant_id"], score["metrics"]["rmse"]);
        }
    }
    fs::write("model.n4a", nirs4all::export(&model, memory)?.archive_bytes())?;

    let model = open_owned_n4a_bytes(fs::read("model.n4a")?.into(), memory)?;
    let new = table("new.csv", json!({"metadata": ["sample_id"], "features": "rest"}))?;
    let request = json!({"model": nirs4all::load_model(&model)?, "dataset": new});
    let prediction = nirs4all::predict(&request, library, "new")?;
    println!("{} {}", prediction["sample_ids"], prediction["y_pred"]);
    Ok(())
}
```
