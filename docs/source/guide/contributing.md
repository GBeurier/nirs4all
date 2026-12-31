# 12. Add an operation or contribute an example

**This chapter is optional.** Read it when a method, a file format or an example is missing, and you want to add it.

You may not need to change nirs4all: a recipe can hold your own model. See “Your own model” in {doc}`languages`.

## Find where the change belongs

A method is written once, and every language calls it.

| Repository | Holds | Example of a change |
|---|---|---|
| [Methods](https://github.com/GBeurier/nirs4all-methods) | The numerical methods, in C++ | A preprocessing, a model, a splitter |
| [Formats](https://github.com/GBeurier/nirs4all-formats) | The readers of instrument files | A new format, with a file that may be shared |
| [IO](https://github.com/GBeurier/nirs4all-io) | The reading of tables, the joins, the roles of the columns | A new form of a dataset |
| [DAG-ML](https://github.com/GBeurier/dag-ml) | The recipe language, the folds, the choice, the scores | A new word of a recipe |
| [Core](https://github.com/GBeurier/nirs4all/tree/main/core) | The functions of all languages, the `.n4a` files, the workspaces | A new function, or the binding of JavaScript or Octave |
| [nirs4all](https://github.com/GBeurier/nirs4all) for Python, [nirs4all](https://github.com/GBeurier/nirs4all/tree/main/r) for R | The functions of the language, and the operators of its libraries | The adapter of another library |

Each repository has its rules, its commands and its tests in the file `AGENT_OPERATIONS.md` or `CONTRIBUTING.md`. {doc}`/developer/architecture` explains how a run passes through them.

## Say what the operation does

Write this before the code. It becomes the page of the operation:

1. Which problem does it solve, and what does it assume?
2. What goes in and comes out: shapes, units, missing values, names?
3. Which parameters are required, and what are the defaults?
4. What does it learn on the training rows of a fold? What does a prediction use again? A selection of variables that reads all the rows before the folds is a leak.
5. What is refused, and with which message?

## Test it

- Compare the values with an independent source: the paper, or another library.
- Train, save, reload in a new process, and predict: the values stay the same.
- Add a scenario to [the shared tests of Core](https://github.com/GBeurier/nirs4all/tree/main/core/conformance) when every language can run it.

{doc}`/developer/sdk_testing` gives the commands of the Python package.

## Write the page

Give the smallest example that runs, then one with other steps. Say which data are synthetic. Give each figure a text for people who do not see it, and beside a chart its unit and its rows. {doc}`/developer/documentation_style` has the style. Build the documentation, and look at the result:

```bash
sphinx-build -b html docs/source docs/_build/html --keep-going
```
