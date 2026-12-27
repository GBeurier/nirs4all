# nirs4all: from data to deployed predictions

[Coding agent instructions](https://github.com/GBeurier/nirs4all/blob/main/AGENT_OPERATIONS.md)

<div align="center" style="margin-bottom: 20px;">
<img src="_static/nirs4all_logo.png" width="300" alt="NIRS4ALL Logo">
</div>

The guide shows the same work in Python, R, JavaScript and Octave: load data, compare recipes, choose and train a model, save it, and predict. {doc}`guide/start` runs a first model in your language.

::::{grid} 2
:gutter: 3

:::{grid-item-card} Guide
:link: guide/index
:link-type: doc

Installation, data, pipelines, evaluation, results, saved models, and the functions of each language.
:::

:::{grid-item-card} Tutorials
:link: guide/tutorials
:link-type: doc

Go from a baseline to stacking, several sources, a search and intervals, one step at a time.
:::

:::{grid-item-card} Languages and packages
:link: guide/interfaces
:link-type: doc

Install the package of your language, and see which steps run in every language.
:::

:::{grid-item-card} Legacy — Python
:link: legacy/index
:link-type: doc

Previous Python guides, concepts, examples, developer documentation and detailed API references.
:::

::::

## Start with your next task

| Task | Guide |
|---|---|
| Install and run a first pipeline | {doc}`guide/start` |
| Load spectra, metadata or multiple modalities | {doc}`guide/datasets` |
| Compare pipelines and evaluate predictions | {doc}`guide/pipelines` and {doc}`guide/evaluation` |
| Inspect results and saved workspaces | {doc}`guide/results` |
| Save fitted state and predict in another process or language | {doc}`guide/deployment` |
| Choose a language interface | {doc}`guide/languages` |
| Contribute an operator, reader or binding | {doc}`guide/contributing` |
| Check exact API names and options | {doc}`guide/reference` |

```{toctree}
:maxdepth: 3
:caption: Documentation

guide/index
legacy/index
```
