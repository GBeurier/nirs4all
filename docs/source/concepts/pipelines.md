# Pipelines

A **pipeline** is the central abstraction in nirs4all. It describes, as an
ordered list of steps, everything that should happen to your data -- from
preprocessing through model training.

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression

result = nirs4all.run(
    pipeline=[MinMaxScaler(), PLSRegression(10)],
    dataset="sample_data/regression.yaml",
)
```

The pipeline above has two steps: a scaler and a model. nirs4all takes care
of loading data, running cross-validation, fitting the model on each fold,
collecting predictions, and ranking results.

---

## What Is a Pipeline?

A pipeline is a Python list. Each element is a **step**. Steps are processed
in order, from left to right. Early steps transform the data; later steps
evaluate or model it.

```
Step 1          Step 2          Step 3         Step 4            Step 5
Scale X  -->  Preprocess  -->  Scale y  -->  Define folds  -->  Train model
```

The list can be short (two steps) or long (ten or more steps with branches,
augmentation, and multiple models). Core treats every list the same way: it reads
each step, and asks the library of its operator to run it.

---

## Step Types

Every step in a pipeline falls into one of four categories.

### Transformers -- modify features (X)

Any object that follows the sklearn `TransformerMixin` interface
(`fit` / `transform`) can be used directly:

```python
from sklearn.preprocessing import MinMaxScaler
from n4m import roles

pipeline = [roles.SNV(), MinMaxScaler()]
```

In each fold, the transformer learns from the training rows of the fold, and is
then applied to the other rows. During prediction, the saved fitted transformer is
loaded and applied without re-fitting.

### Y-processing -- modify targets (y)

Wrap a transformer in a `y_processing` dict to apply it to the target vector
rather than to the feature matrix:

```python
{"y_processing": MinMaxScaler()}
```

This is useful when training neural networks or models that are sensitive to
target scale. nirs4all automatically inverse-transforms predictions back to
the original scale before computing metrics.

### Splitters -- define cross-validation folds

A splitter step determines how the training partition is divided into folds:

```python
from sklearn.model_selection import ShuffleSplit

ShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
```

See [Execution Order](#execution-order) for how preprocessing affects the split.

### Models -- train a predictor

A model step trains a predictor on each fold and collects predictions:

```python
from sklearn.cross_decomposition import PLSRegression

{"model": PLSRegression(n_components=10)}
```

The `model` keyword is optional for common sklearn estimators -- nirs4all
recognises them automatically. The keyword is required when you need to
attach additional options such as `train_params` or `refit_params`.

---

## How Steps Are Specified

There are two ways to add a step to a pipeline.

### Bare instances

Place an object directly in the list. nirs4all infers its role from its type:

```python
pipeline = [
    MinMaxScaler(),              # transformer
    ShuffleSplit(n_splits=5, random_state=42),    # splitter
    PLSRegression(10),           # model
]
```

### Dict-wrapped with a keyword

Wrap an object in a dictionary to be explicit about its role or to pass extra
configuration:

```python
pipeline = [
    {"y_processing": MinMaxScaler()},
    {"model": PLSRegression(10)},
]
```

The keyword says what the step does. Common
keywords include `model`, `y_processing`, `tag`, `exclude`, `branch`, `merge`,
`sample_augmentation`, and `feature_augmentation`. A complete list is
available in {doc}`/reference/pipeline_syntax`.

---

## Execution Order

The splitter gives the folds, wherever it stands in the list: every step that learns
something does so on the training rows of each fold, also a step written before the splitter.

A splitter that measures distances between spectra, such as Kennard–Stone or SPXY, reads
the raw spectra. Write it as the first step:

```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    roles.KennardStone(test_size=0.3),
    roles.SNV(),
    {"model": PLSRegression(n_components=10)},
]
```

Core refuses such a splitter after another step. To choose the samples on prepared spectra,
prepare them before the run, or give your own folds.

Augmented copies follow their training parent, and cannot change which original samples
validate.

---

## Your own operator

A class that follows the scikit-learn interface (`fit` and `transform`, or `fit` and `predict`)
is a step like the others. See {doc}`/user_guide/python/index`.

---

## Putting It Together

Here is a realistic pipeline that uses all four step types:

```python
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import ShuffleSplit
from sklearn.cross_decomposition import PLSRegression
from n4m import roles

pipeline = [
    roles.SNV(),                                   # transformer
    {"y_processing": MinMaxScaler()},        # y-processing
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42), # splitter
    {"model": PLSRegression(n_components=10)}, # model
]
```

The data flows through SNV normalisation, then the targets are scaled, then
five folds are defined, and finally PLS regression is trained and evaluated
on each fold.

---

## Next Steps

- {doc}`datasets` -- understand the data container that pipelines operate on.
- {doc}`cross_validation` -- learn how fold-based evaluation works.
- {doc}`branching_and_merging` -- run parallel sub-pipelines.
- {doc}`generators` -- express many pipeline variants in one definition.
- {doc}`/reference/pipeline_syntax` -- complete keyword and syntax reference.
