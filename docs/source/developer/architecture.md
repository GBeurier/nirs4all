# Architecture

`nirs4all` is the Python binding of nirs4all Core. Core runs the recipes and keeps the results. This package reads
Python objects, runs the operators of Python libraries, and gives the results of Core to Python programs.

```mermaid
flowchart TD
    A["nirs4all.run(recipe, dataset)"] --> B["nirs4all.api: recipe and dataset, written for Core"]
    B --> C["Core: folds, variants, search, selection, final model, scores"]
    C --> D["Methods: the n4m operators"]
    C --> E["nirs4all.hosts: scikit-learn, PyTorch, TensorFlow, JAX, AutoGluon"]
    C --> F["RunResult, workspace, .n4a file"]
```

## Who owns what

| Question | Owner |
| --- | --- |
| How a file becomes spectra, targets, metadata and partitions | [nirs4all-io](https://github.com/GBeurier/nirs4all-io) |
| What a recipe means, its folds, variants, search, selection and scores | [DAG-ML](https://github.com/GBeurier/dag-ml) |
| The numbers of the `n4m` operators | [nirs4all-methods](https://github.com/GBeurier/nirs4all-methods) |
| Results, workspaces, `.n4a` files, charts and commands | [nirs4all-core](https://github.com/GBeurier/nirs4all/tree/main/core) |
| Operators of Python libraries, and the functions of `nirs4all` | This repository |

A rule about a recipe, a fold, a score or a file belongs to its owner. This package holds no second version of it. A
recipe that Core does not run raises `UnsupportedRecipe`, and nothing else tries it.

## The modules

| Module | Content |
| --- | --- |
| `nirs4all/api/` | `run`, `predict`, `explain`, `retrain`, `session`, `calibrate` and `robustness`. `core_run.py` writes the recipe for Core. |
| `nirs4all/hosts/` | One host for each library. A host fits, transforms, predicts and saves one operator when Core asks. |
| `nirs4all/operators/` | Models, transforms, filters and splitters that only Python has. |
| `nirs4all/data/` | `inputs.py` says what the user gave, and nirs4all-io reads it and writes the record for Core. `SpectroDataset` is a view that a user can fill and read, and `DatasetConfigs` holds the settings. |
| `nirs4all/visualization/` | `chart`, which shows the charts of Core with matplotlib, and the figures of explanations and transfer. |
| `nirs4all/workspace/` | The Python functions over the workspaces of Core. |
| `nirs4all/sklearn/` | A trained model as a scikit-learn estimator. |
| `nirs4all/cli/` | The commands of Core, and the check of the installation. |

## Use your own operator

A class with the interface of scikit-learn needs nothing more. Put it in a module that Python can import, and write
it in the recipe:

```python
from sklearn.base import BaseEstimator, TransformerMixin


class Center(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X):
        return X - self.mean_
```

Core fits it in each fold, on the training rows only. A saved model holds the fitted object, and the program that
opens the file must be able to import the class.

For a library whose models do not follow scikit-learn, register a controller. It says which objects it
knows, and returns an estimator that runs in their place:

<!-- docs-test: skip, needs another library -->
```python
@nirs4all.register_controller
class PolynomialController:
    @staticmethod
    def matches(operator):
        return isinstance(operator, mylibrary.Polynomial)

    @staticmethod
    def make(operator):
        return PolynomialRegressor(operator.degree)   # It has `fit` and `predict`.


nirs4all.run([KFold(3), mylibrary.Polynomial(2)], data)
```

The last registered controller is asked first. A controller with the three methods of
`nirs4all.hosts.HostMember`, `owns`, `reference` and `__call__`, answers the calls of Core itself: write
this form for a library that needs its own files or its own memory.

For one model made of functions, `nirs4all.controller({"fit": ..., "predict": ...})` needs no class.

An algorithm that every language must have belongs to nirs4all-methods, and not to this package.

## See also

- {doc}`sdk_testing` to test a change
- {doc}`metadata` for the columns of a dataset
- {doc}`../reference/pipeline_syntax` for the recipe language
