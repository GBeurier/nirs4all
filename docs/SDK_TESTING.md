# How the SDKs are tested

The same analysis must give the same result in Python, R, MATLAB/Octave and
JavaScript. This page explains which test proves what, where a new test goes, and
how to read a result.

Some parts exist today. Others are planned. Each section says which.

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

| What is tested | Where | Status |
| --- | --- | --- |
| Numerical results of an algorithm | [Methods](https://github.com/GBeurier/nirs4all-methods/tree/main/parity) | Exists |
| Folds, out-of-fold predictions, selection, refit, leakage refusals | [DAG-ML](https://github.com/GBeurier/dag-ml) | Exists |
| Sample identity and alignment | [DAG-ML-Data](https://github.com/GBeurier/dag-ml-data) | Exists |
| File reading, dataset assembly | Formats and IO | Exists |
| Complete workflows in several languages | Core, [`tests/parity/workflows`](https://github.com/GBeurier/nirs4all-core/tree/main/tests/parity/workflows) | Exists, one program per example |
| The same workflows as shared data, with one judge for all languages | Core | Planned |
| A node gives the same result alone, in a pipeline and from its archive | Each SDK, from one shared list of nodes | In preparation |
| Controllers of other libraries (scikit-learn, PyTorch, mlr3) | The SDK of that language | Exists |
| What a binding adds: memory, integer sizes, missing values, error messages | Each binding | Exists |
| Packaging, versions, links | Each repository | Exists |

## Run the shared workflows (exists)

From the root of this repository, list the examples and their checks:

```sh
python tests/parity/workflows/qualify.py --list-examples
python tests/parity/workflows/qualify.py --list-examples r
```

Each line gives the language, the example, the operation, the case and the expected
result. If a language is absent from an example, nothing is claimed for it.

Then run one example:

```sh
python tests/parity/workflows/qualify.py --example portable_selection --client r
```

`portable_selection` can run for one language. The other examples run all their
languages together. The
[workflow README](https://github.com/GBeurier/nirs4all-core/blob/main/tests/parity/workflows/README.md)
lists the programs to install first.

## Shared scenarios (planned)

A scenario will replace the program of each example by one data file. The format
below is a draft and can change. The files, the judge and their commands are not in
this repository yet.

A scenario contains:

- a dataset with sample names, targets, folds and test rows;
- new rows to predict;
- the recipe, written with Methods identifiers and without code of any language;
- the operations: fit, export, load, predict;
- what is expected: a result, or a refusal with its message.

Each SDK has one small program that reads a scenario, calls its public functions and
writes down what they returned. It does not judge. One verifier in Core does it for
every language. It checks:

- which rows each fit used, and that no test row was fitted;
- that every training row has its out-of-fold prediction;
- the scores, the ranking and the winner;
- the predictions of the reloaded archive, by sample name;
- that all languages gave the same values.

### Add a scenario

1. Check that the behaviour belongs to all languages. If it needs a scikit-learn or
   an R model, write a test in that SDK instead.
2. Choose the smallest dataset that can fail. Include traps: sample names that are not
   sorted, test rows with extreme values, a new row that repeats a training name.
3. Compute the expected values without the code you test. For folds, call the Methods
   steps on each fold yourself. Write how you computed them.
4. Check that the scenario fails when it should. Fit one validation row, swap two
   sample names, or change one parameter: each change must be detected.
5. If a language cannot run it, declare the exact refusal and its reason.

Until the scenarios are here, add a workflow example with the same content to
`tests/parity/workflows` and register its checks in `qualify.py`.

## Node declarations (in preparation)

A node is one step of a pipeline: a preprocessing, a splitter, a model. For every node
of Methods, a shared list gives its identifier, its role, its inputs, its parameters
with their defaults, and one or more cases with small data.

Each SDK reads the list and runs each case in three ways:

1. a direct call of the Methods function in that language;
2. the same node in a pipeline with folds and a refit;
3. the saved `.n4a` file, loaded in a new process.

The three must agree, sample by sample. Between two Methods calls, no difference is
accepted. When another library causes a small difference, the SDK declares the
tolerance and its cause.

To add a node:

1. Add the method to Methods, with its catalogue entry and its reference tests. The
   shared list is generated from this catalogue, so do not edit the list by hand.
2. If a parameter has no default, give a value for the test.
3. If the default values return the input unchanged, add a case with values that do
   something.
4. Run the battery of each SDK. If an SDK cannot run the node, declare it with the
   exact message and one of two kinds: `scope`, the SDK does not offer it, or `defect`,
   it should work. A declared refusal is still executed: when the node starts to work,
   the test fails until the declaration is removed.

## Controllers of other libraries (exists)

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
| `pending` | A known gap. The scenario describes what should work. | It is never counted as a pass. When the gap closes, it fails until its declaration is updated. |
| Skipped or absent | The test did not run. | It proves nothing. Install the missing program or say that it was not run. |

The verdicts `pass`, `fail` and `pending` belong to the planned verifier. The rule on
skipped tests applies to every test today.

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
