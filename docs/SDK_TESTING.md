# How the SDKs are tested

The same analysis must give the same result in Python, R, MATLAB/Octave,
JavaScript and Rust. This page explains which test proves what, where a new test
goes, and how to read a result.

## The idea in four rules

1. **The owner of an algorithm proves the algorithm.** Methods compares its models
   and preprocessing with published references. DAG-ML proves folds, out-of-fold
   predictions, selection and refit. The SDK tests do not repeat this work.
2. **An SDK proves that it calls the owner correctly.** The parameters, the order of
   the rows, the sample names and the saved model must arrive unchanged.
3. **One description serves every language.** A behaviour that all SDKs share is
   written once, as data. Each language runs it through its public functions.
4. **No language is the reference of another.** An R result is not judged by a
   Python run. It is compared with values that were computed independently.

## Who proves what

| What is tested | Where |
| --- | --- |
| Numerical results of an algorithm | [Methods](https://github.com/GBeurier/nirs4all-methods/tree/main/parity) |
| Folds, out-of-fold predictions, selection, refit, leakage refusals | [DAG-ML](https://github.com/GBeurier/dag-ml) |
| Sample identity and alignment | [DAG-ML-Data](https://github.com/GBeurier/dag-ml-data) |
| File reading, dataset assembly | Formats and IO |
| The same scenario in Python, R, Octave, Node.js and Rust, with one judge | Core, [`conformance/scenarios`](https://github.com/GBeurier/nirs4all-core/blob/main/conformance/README.md) |
| A node gives the same result alone, in a pipeline and from its archive | Each SDK, from the list in Core, [`conformance/batteries`](https://github.com/GBeurier/nirs4all-core/blob/main/conformance/batteries/README.md) |
| Archives and projects exchanged between languages | Core, [`tests/parity/workflows`](https://github.com/GBeurier/nirs4all-core/tree/main/tests/parity/workflows) |
| Controllers of other libraries (scikit-learn, PyTorch, mlr3) | The SDK of that language |
| What a binding adds: memory, integer sizes, missing values, error messages | Each binding |
| Packaging, versions, links | Each repository |

The scenarios and node lists are new. Their GitHub workflow has not run yet: it needs
Methods 1.11.0, DAG-ML 0.13 and IO 0.8, which are not released. Until then, they run on
a local computer. MATLAB itself, other systems than Linux, and speed are not tested by
the scenarios.

## Shared scenarios

A scenario is one data file. It contains a small dataset, a recipe with Methods
identifiers, the operations to run, and the expected result or refusal. It contains no
code of any language.

Each SDK has one small program, the launcher. It reads the scenario, calls the public
functions and writes what they returned. It does not judge. One verifier, `n4t-verify`,
judges every language. It checks:

- which rows each fit used, and that no test row was fitted;
- the out-of-fold prediction of each training row;
- the scores, the ranking and the winner;
- the predictions of the reloaded archive, by sample name;
- that all languages gave the same values.

### Run them

Install the SDKs, then give the paths of the native programs in `NIRS4ALL_CORE_CLI`,
`NIRS4ALL_DAGML_CLI` and `N4M_LIBRARY_PATH`. From the root of this repository:

```sh
conformance/run_all.sh results
```

To run fewer cases, set the languages and the scenario names:

```sh
HOSTS="python r" SCENARIOS='native.stack.*' conformance/run_all.sh results
```

For one language, run `tests/conformance/run.sh results` in the `nirs4all` or
`nirs4all-r` repository. The [conformance guide](https://github.com/GBeurier/nirs4all-core/blob/main/conformance/README.md)
gives the commands for Octave, Node.js and Rust, and every variable.

### Add a scenario

1. Check that the behaviour belongs to all languages. If it needs a scikit-learn or
   an R model, write a test in that SDK instead.
2. Choose the smallest dataset that can fail. Include traps: sample names that are not
   sorted, test rows on another scale, a new row that repeats a training name.
3. Compute the expected values without the code you test, in a program of
   `conformance/tools`. Record how you computed them.
4. Write the YAML file in `conformance/scenarios`. Start from
   `native.ridge.candidates.yaml`.
5. Run it with `SCENARIOS=<id> conformance/run_all.sh results`.
6. If a language cannot run it, declare the exact message and the reason.
7. If you add a new check, show that it can fail: add a case to
   `conformance/tools/negative_controls.py`.

The [conformance guide](https://github.com/GBeurier/nirs4all-core/blob/main/conformance/README.md)
describes every field of the file, and how to write a launcher.

## Node declarations

A node is one step of a pipeline: a preprocessing, a splitter, a model. For every node
of Methods, `conformance/batteries/nodes.v0.json` gives its identifier, its role, its
inputs, its parameters with their defaults, and one or more cases with small data.

Each SDK reads the list and runs each case in three ways:

1. a direct call of the Methods function in that language;
2. the same node in a pipeline with folds and a refit;
3. the saved `.n4a` file, loaded in a new process.

The three must agree, sample by sample. Between two Methods calls, no difference is
accepted. When another library causes a small difference, the SDK declares the
tolerance and its cause.

To add a node:

1. Add the method to Methods, with its catalogue entry and its reference tests.
2. Run `python conformance/batteries/generate_nodes.py --write`. It reads the compiled Methods
   catalogue. Do not edit `nodes.v0.json` by hand.
3. If a parameter has no default, or if the default values return the input unchanged,
   add test values in that program.
4. Update the copies of the list in `nirs4all` and `nirs4all-r`.
5. Run the battery of each SDK. If an SDK cannot run the node, declare it in
   `conformance/batteries/hosts/<language>.json` with the exact message and one of two
   kinds: `scope`, the SDK does not offer it, or `defect`, it should work. A declared
   refusal is still executed: when the node starts to work, the test fails until the
   declaration is removed.

The [battery guide](https://github.com/GBeurier/nirs4all-core/blob/main/conformance/batteries/README.md) describes
the format and the rules of the comparison.

## Workflow examples

The older workflow examples also test the exchange of archives and projects between
languages. List them and their checks:

```sh
python tests/parity/workflows/qualify.py --list-examples
python tests/parity/workflows/qualify.py --list-examples r
```

If a language is absent from an example, nothing is claimed for it. The
[workflow README](https://github.com/GBeurier/nirs4all-core/blob/main/tests/parity/workflows/README.md)
lists the programs to install first and the commands to run an example.

## Controllers of other libraries

A controller connects a library of one language to DAG-ML. Its test belongs to the SDK
of that language. The library itself is the reference:

1. fit the library directly on the training rows of each fold and compare the
   out-of-fold predictions by sample;
2. fit it on all training rows and compare the refit predictions;
3. export, load, predict, and compare again;
4. use data where a mistake changes the result, such as test rows on another scale.

The
[Python testing guide](https://github.com/GBeurier/nirs4all/blob/main/docs/source/developer/sdk_testing.md)
has a complete example. R controller tests are in
[nirs4all-r/tests](https://github.com/GBeurier/nirs4all-r/tree/main/tests).

## Read a verdict

| Verdict | Meaning | What to do |
| --- | --- | --- |
| `pass` | Every expected check was run and agrees. | Nothing. |
| `fail` | A value, a row, a refusal or a message is not the expected one. | Read the first check that failed, below. |
| `pending` | A known gap showed its declared message. | It is never counted as a pass. When the gap closes, it fails until its declaration is updated. |
| `SKIP`, skipped or absent | The test did not run. | It proves nothing. Install the missing program or say that it was not run. |

A scenario writes its results in `results/<scenario>/`: the plan, one observation and
one verdict per language, and `compare.json` for the difference between languages. If
the scenarios are not found, `run.sh` prints `SKIP` and ends without an error. Read the
output, not only the exit code.

When a test fails, read the checks in this order. The first wrong one is usually the
cause of the others.

1. **Rows of each fit.** A wrong row here is a leak or a lost sample.
2. **Out-of-fold predictions.** The right rows with wrong values mean another
   parameter, or predictions in the wrong order.
3. **Scores and winner.** The right predictions with a wrong score mean another metric
   or another way to combine folds.
4. **Refit and reloaded archive.** A difference only here means that the saved state is
   incomplete.
5. **Difference between languages only.** Compare the parameters that each language
   sent, first the defaults.

Never change an expected value because the current program gives another one. First
compute the value in an independent way. Never increase a tolerance without knowing
where the difference comes from.

The [scientific guarantees](SCIENTIFIC_GUARANTEES.md) page lists the statements that
these tests support. The [parity checks](PARITY.md) page describes the portable
examples.
