# Operators of several languages in one recipe

A recipe can name operators of any language, whatever the language that starts the run:

```yaml
schema: dag-ml.pipeline-dsl.v1
dsl:
  - {class: "n4m:preprocessing.scaling.standard_scale"}
  - {class: "python:sklearn.preprocessing.MinMaxScaler"}
  - {model: {class: "r:mixOmics::pls", params: {ncomp: 2}}}
```

Core keeps the folds, the selection and the scores. The Methods operators run in Core. For
the operators of the language that starts the run, Core uses the same process in Python, and
an `Rscript` of the same R in R. For each other language, Core starts one program and sends it
the rows of each fit and of each prediction. With `n_jobs`, each worker has its own.

## Choose the program

Core never searches for a program. Name it in a variable:

| Language | Variable | Value |
| --- | --- | --- |
| `python:` | `NIRS4ALL_HOST_PYTHON` | a Python with `nirs4all` and the libraries used by the recipe |
| `r:` | `NIRS4ALL_HOST_R` | the `Rscript` of an R with the package `nirs4all` |
| `octave:` | `NIRS4ALL_HOST_OCTAVE` | an `octave-cli`, with `+nirs4all` on `OCTAVE_PATH` |
| `javascript:` | `NIRS4ALL_HOST_JAVASCRIPT` | a Node.js, started in a folder whose `node_modules` has `nirs4all` |

In Python, set the variable for the other language before starting the run.

```python
import os
import nirs4all

os.environ["NIRS4ALL_HOST_R"] = "/usr/bin/Rscript"
result = nirs4all.run(recipe, data)
```

```rust
with_hosts(vec![Arc::new(HostProgram::new("r", "/usr/bin/Rscript"))], || nirs4all::run(...))
```

A training step that names a language without a program is refused before any fit, and the message
names the variable. A name without a language, as `sklearn.svm.SVR`, is of the first host of
the call. The command line has no such host, so write `python:` there.

## Operators

| Language | Name | Operators |
| --- | --- | --- |
| `python:` | `sklearn.linear_model.Ridge` | the classes that the Python SDK runs, or a chart function such as `my_package.draw` |
| `r:` | `mixOmics::pls` | the models listed by `?nirs4all_operator`, a package function of a matrix, or a function that returns a `nirs4all_controller()`, or a chart function such as `mypackage::draw` |
| `octave:` | `mymodel` | a function returning a `nirs4all.controller(...)`, a class with `controller()`, a function of one matrix, or a chart function such as `my_draw`. `rand` and `randn` start from the seed of the step |
| `javascript:` | `./models.js#ridge` | a controller object, a factory without arguments, a function of rows, a supported ml.js class, or a chart function such as `./draw.js#bars`. `Math.random` takes no seed: make the random numbers from `info.seed`, the fourth argument of `fit` |

The [Octave](../bindings/matlab/README.md) and [Node.js](../bindings/wasm/README.md) controllers
also accept `split` for folds and `keep` for filters. Number the rows of a fold from 1 in Octave and
from 0 in JavaScript. A transformation can make training copies in all four languages.
Core supplies the rows of each call, including the metadata requested by the controller.

A metric can be yours too, in `selection`, `refit`, `finetune_params` and `tuning`. Write
`{"metric": "python:lab.cost", "direction": "minimize"}`, or give the function itself in its own language.
It takes the measured values, then the predicted ones, and gives one number. `direction` is necessary: Core cannot know
whether a small number is good.

`result.best.steps` names the operator of each step, with its parameters and its seed.
An operator that you wrote in a file has a digest of its code in place of a library version. A
later prediction with other code gives a warning.

A fitted model goes in the `.n4a` as bytes of its library. To predict with this file, any
language needs the same program again. Open only the files that you trust: the state of a
Python, R or Octave model is read by the serializer of its language.

## Chart renderers

Write `{"chart_2d": {"renderer": "javascript:./draw.js#bars"}}` in a recipe or give
`renderer` to a chart command. Core puts the reference in the `nirs4all.chart.v1` description.
Reading it starts no program. When you request a picture, Core calls the function with the
description of one chart, including the panels, axes, series and colours. With no renderer,
Core draws the chart with kuva.

Return `format` (`svg`, `png`, `pdf` or `html`) and `content` (bytes or text) in a Python dictionary,
R list, Octave struct or JavaScript object. A matplotlib Figure, a ggplot or an Octave figure
handle uses the requested format. Octave also accepts SVG text and JavaScript accepts SVG
or HTML text. For example, export this function from `draw.js`:

```js
export function bars(chart) {
  const count = chart.panels[0].series[0].y.length;
  return `<svg xmlns="http://www.w3.org/2000/svg"><text y="20">${count} spectra</text></svg>`;
}
```

A file extension or an explicit format must match the answer. A recipe saves the format
the renderer gives, with PNG as the default for figures. A failed renderer gives its name
and error when drawing. The run keeps its model and scores. Draw only descriptions you
trust, since the renderer runs code and an R function can include a serialized object.
A browser page cannot start a host program. Call your function on the description in
the page, or use Node.js.

## Frames

A program for another language answers this protocol, version 1. Core starts the program
without arguments when the variable `NIRS4ALL_HOST_<LANGUAGE>` names it. Every length is a
signed 64-bit integer and every number is binary64, little-endian. Matrices go row after row.

1. The program first writes one answer with the fields
   `{"protocol": 1, "language": "<language>", "version": "<name and version>"}`.
2. Core writes a call: four lengths in bytes, then these four parts: the JSON fields, `x`,
   `y` and the state of a fitted model. The length -1 is a part that the call does not have.
3. The program writes its answer: the eight bytes `N4AHOST1`, two lengths, the JSON fields
   and one block. The length -1 is no block. The next call comes after the answer.
4. The program ends when its input ends.

The fields of a call are `action`, `operator` (without its language), `params`, `task`
(`node_id`, `phase`, `fold_id`, `variant_id`, `role`, `seed`), `handle` and `rows`. `rows` has the
shapes of `x` and `y`, the `sample_ids` (with `numbered_rows` when some of the rows have no name: these
are numbers), and what the operator asked for: `groups`
(numbers, with their names in `group_names`), `sample_weight`, `metadata`, `axis` (the unit and the position of each column; wavelengths and
wavenumbers are in `nm`), and `views` (the widths of the views of each source, for a network). `groups` is `null` and `metadata` is empty when the dataset has none. When the
rows come from several inputs, as with `score_data`, a call has the columns that all its rows were given.
Only an `exclude` that reads nothing but metadata gets every column, with `null` for a row without it.

| `action` | Answer |
| --- | --- |
| `describe` | `operator`: `roles`, `capabilities`, `inputs`, `params`, `library`; `null` for an unknown one. With a role in the task, the program also checks `params` |
| `fit` | `handle`; `classes` for a classifier; `seeded`, the parameters that received the seed; `components`, `{"model", "asked", "found"}`, for a PLS whose rows have fewer components than it was asked for; `note`, a sentence that becomes a warning of the run |
| `predict`, `transform`, `predict_proba` | `shape` and a block of numbers |
| `split` | `folds`: `{"train": [...], "validation": [...]}` for each fold, with the numbers of the rows from 0; `seeded` |
| `mask` | `shape` and a block with 1 for each row that a filter keeps and 0 for the others. A filter whose `inputs` have `"x": "none"`, `"y": "none"` and `"metadata": "required"` receives no spectra, and its rows leave the run before the folds |
| `score` | `task.role` is `metric`, and `operator` names the metric. `x` has the predicted values and `y` the measured ones, a row for each sample and a column for each target. Answer `result`, one number, or `null` when it has no value. `describe` with this role comes first. No fit or handle is needed |
| `render` | `task.role` is `chart_renderer`. The call has `params.chart` (one description) and `params.format` (the requested format, by default `png`). Answer `result` with the format and the block with the bytes of the file. No fit or handle is needed |
| `export` | a block: the bytes of the fitted model |
| `load` | as `fit`, from the bytes of `export` |
| `release` | nothing; the model of this `handle` is not needed any more |

A failure is `{"error": {"message": "...", "refused": true}}`. With `refused`, the operator
does not take these rows or parameters, and a comparison goes on without it. A message about too
little memory, such as `cannot allocate memory`, stops the run in every language. What a library
prints before an answer goes to the error output. A `fit` has the training rows of its fold
only.

The Rust types `HostCall` and `HostAnswer` in `methods/host.rs` hold every field. The shortest
complete program is `bindings/matlab/+nirs4all/serve_host.m`.
