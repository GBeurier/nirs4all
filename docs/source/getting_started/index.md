# Getting Started

```{toctree}
:maxdepth: 2
:hidden:

installation
quickstart
hello_world
tutorial
```

```bash
pip install nirs4all
nirs4all --test-install
```

The networks of PyTorch, TensorFlow and JAX need more packages: see {doc}`installation`.

::::{grid} 2
:gutter: 3

:::{grid-item-card} Quickstart
:link: quickstart
:link-type: doc

Train a model on spectra, read its errors, save it and predict. Ten lines of Python.

+++
{bdg-primary}`Start here`
:::

:::{grid-item-card} Recipe and data in files
:link: hello_world
:link-type: doc

The same work with a YAML file for the data and one for the recipe.

+++
{bdg-success}`5 minutes`
:::

:::{grid-item-card} Tutorial
:link: tutorial
:link-type: doc

Preprocessing, comparisons, stacks and saved models, step by step.

+++
{bdg-info}`20 minutes`
:::

:::{grid-item-card} Core Concepts
:link: /concepts/index
:link-type: doc

What a pipeline, a dataset, a fold and a result are.

+++
{bdg-secondary}`Essential`
:::

::::

## Three words to know

| Word | Meaning | Example |
| --- | --- | --- |
| Pipeline, or recipe | The list of the steps: those on the spectra, the folds, the model | `[roles.SNV(), KFold(5), PLSRegression(10)]` |
| Dataset | The spectra and the measured values, with training rows and sometimes test rows | `"data/wheat/"`, `"wheat.yaml"` or `(X, y)` |
| Result | What `nirs4all.run` returns: the models, their scores and their predictions | `result.best.score("cv.rmse")`, `result.export("model.n4a")` |

## Next steps

- {doc}`/user_guide/index`: data, preprocessing, models and deployment by topic
- {doc}`/reference/pipeline_syntax`: the complete recipe language
- {doc}`/examples/index`: scripts to run and change
- {doc}`/user_guide/troubleshooting/index`: when something does not work
