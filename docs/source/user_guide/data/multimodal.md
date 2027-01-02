# Sources of Several Kinds

Each sample can have a spectrum, a photo, a table of soil values and a series of temperatures. One recipe reads them all.

When every source is a matrix of numbers in a file, {doc}`/user_guide/pipelines/multi_source` is enough. This page is for
images, series and tables with words, and for sources that do not have the same samples.

## Join the sources by the name of the sample

```python
import numpy as np
from nirs4all_io import MultimodalDataset, TensorSource

rng = np.random.default_rng(0)
names = [f"leaf-{number:02d}" for number in range(60)]
spectra = rng.normal(size=(60, 100))
photos = rng.uniform(size=(60, 16, 16, 3))
days = rng.normal(size=(60, 24, 2))                # 24 days, two sensors
soil = np.array([[rng.choice(["clay", "sand"]), rng.normal(6, 1)] for _ in names], dtype=object)
y = spectra[:, 3] + 5 * photos[:, 8, 8, 0] + (soil[:, 0] == "clay")

data = MultimodalDataset(
    {
        "nir": TensorSource(spectra, names, representation_id="tabular_numeric"),
        "photo": TensorSource(photos, names, representation_id="rgb_image"),
        "days": TensorSource(days, names, representation_id="series_mv"),
        "soil": TensorSource(soil, names, representation_id="tabular_mixed", feature_names=["texture", "ph"]),
    },
    sample_ids=names,
    y=y,
    target_names=["quality"],
    task_type="regression",
    partitions=["train"] * 45 + ["test"] * 15,
)
```

Each source has its own list of names. The rows can come in any order: the names join them.

| `representation_id` | One sample is |
| --- | --- |
| `tabular_numeric` | A row of numbers |
| `signal_1d` | A spectrum. Add its axis with `axis_coordinates={"wavelength": ...}` and `axis_units={"wavelength": "nm"}` |
| `tabular_mixed` | A row of numbers and words |
| `gray_image`, `rgb_image` | A photo of height x width, or height x width x 3 |
| `multispectral_image` | An image of height x width x bands |
| `series_mv` | A series of times x variables |

## Prepare each source, then join them

A model reads columns of numbers. Give each source the steps that make them. `TensorPCA(8)` turns each image or each
series into eight columns.

```python
import nirs4all
from n4m import roles
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from nirs4all.operators.models import TensorPCA

pipeline = [
    KFold(5, shuffle=True, random_state=1),
    {"branch": {"by_source": True, "steps": {
        "nir": [roles.SNV(), StandardScaler()],
        "photo": [TensorPCA(8)],
        "days": [TensorPCA(3)],
        "soil": [make_column_transformer((OneHotEncoder(), [0]), (StandardScaler(), [1]))],
    }}},
    {"merge": {"sources": "concat"}},
    Ridge(),
]
result = nirs4all.run(pipeline, data, random_state=1, verbose=0)
```

Every step learns from the training rows of its fold only, also the PCA of the photos.

## Choose how to join

| Way | Recipe | Good when |
| --- | --- | --- |
| One model on all the columns | The recipe above | The sources complete each other, and there are enough samples |
| One object | `MultimodalRegressor({"nir": StandardScaler(), "photo": TensorPCA(8), ...}, Ridge())` | A search must also try the number of components or the weight of a source |
| One model for each source, then a last one | End each branch with a model, then `{"merge": "predictions"}` and `{"model": Ridge()}` | A wide source hides a small one |

`MultimodalClassifier` is the same for classes. {doc}`/reference/models` gives the arguments of both.

Train a model on each source alone too. A source that does not lower the error only adds work.

## Samples that lack a source

By default, a sample without a photo stops the run, and the message names it. To keep such samples, say it twice: the
dataset accepts them with `source_alignment="left"`, and the merge says what the model reads in their place.

```python
{"merge": {"sources": {"strategy": "concat", "missing_source_policy": "zero_with_indicator"}}}
```

The columns of the missing source are then 0, and one more column for each source says 1 or 0: present or not. The
steps of a source learn from the samples that have it. `MultimodalRegressor` has the same argument,
`missing_source_policy="zero_with_indicator"`.

## Predict

New samples come in the same form, without `y`. The model finds its sources by their names, in any order:

```python
new = MultimodalDataset(
    {name: data.sources[name] for name in ["soil", "days", "photo", "nir"]},
    sample_ids=names,
)
prediction = nirs4all.predict(result, new)
print(prediction.predicted[:3])
```

## See also

- [U05: Sources of Several Kinds](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U05_sources_of_several_kinds.py): each way on the same leaves, with its errors
- {doc}`repetitions_by_source`: a source with several rows for a sample
- {doc}`/user_guide/pipelines/multi_source`: sources that are all matrices
- {doc}`loading_data`: files
