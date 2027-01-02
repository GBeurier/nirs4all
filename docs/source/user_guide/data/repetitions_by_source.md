# Another Number of Scans in Each Source

One sample is measured twice by MIR, three times by Raman and twice by NIRS. The rows of the three tables do not
match: scan 3 of the Raman has no partner. This page shows how to join them.

When every source has the same scans in the same rows, you do not need it: see {doc}`aggregation`.

## Give each source its own table

Each source has its own list of names, where a sample comes back for each of its scans. The targets have one value for
each sample. `repetitions` says how to join the scans.

```python
import nirs4all
import numpy as np
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

rng = np.random.default_rng(0)
samples = [f"leaf-{number:02d}" for number in range(40)]
protein = rng.uniform(5, 15, 40)


def measure(scans, bands, names, values):
    """`scans` rows for each sample, and the name of the sample of each row."""
    load = np.cos(np.arange(bands))
    spectra = np.repeat(values, scans)[:, None] * load + rng.normal(0, 2, (scans * len(names), bands))
    return TensorSource(spectra, np.repeat(names, scans).tolist(), representation_id="tabular_numeric")


def tables(names, values):
    return {"mir": measure(2, 30, names, values), "raman": measure(3, 20, names, values), "nirs": measure(2, 40, names, values)}


sources = tables(samples, protein)
parts = ["train"] * 30 + ["test"] * 10
data = MultimodalDataset(sources, sample_ids=samples, y=protein, partitions=parts, repetitions={"join": "mean"})
result = nirs4all.run([KFold(5, shuffle=True, random_state=1), Ridge()], data, verbose=0)
print(len(data), round(result.best.score("cv.rmse"), 3))  # 40 0.198
```

The rows of a source can come in any order: the names join them. `TensorSource(..., repetition_ids=[...])` names the scans
of a sample, as `r1`, `r2`. Without these names, the order of the rows counts.

## Choose how to join

| `join` | The rows of the dataset | Good when |
| --- | --- | --- |
| `"mean"`, `"median"` | One for each sample, with the mean or the median of its scans in each source | You want the simplest model. Start here |
| `"combinations"` | One for each choice of one scan in each source: here 2 × 3 × 2 = 12 for each sample | A model must learn how much the scans of a sample differ |
| `"columns"` | One for each sample. Each scan is a source: `mir_1`, `mir_2`, `raman_1`... | The scans have an order, as two sides of a leaf |
| `"rows"` | One for each scan, with one source only | Each source has its own model |

With `"combinations"` and `"rows"`, a sample has several rows, and nirs4all does three things for you:

- The rows of a sample stay in the same fold, so no model is judged on a sample that it knows.
- The rows of a sample weigh as one row in the training, whatever their number.
- A score takes the mean prediction of each sample.

```python
pairs = MultimodalDataset(sources, sample_ids=samples, y=protein, partitions=parts, repetitions={"join": "combinations"})
result = nirs4all.run([KFold(5, shuffle=True, random_state=1), Ridge()], pairs, verbose=0)
print(len(pairs), round(result.best.score("cv.rmse"), 3))  # 480 0.437
```

A method that takes no weights, such as `PLSRegression`, needs the same number of rows for each sample. Else the run stops,
and the message names two samples. Use `"mean"`, or a method that takes weights, such as `roles.WeightedPLS`.

### Fewer combinations

Ten scans of three sources make 1000 rows for each sample. `limit` draws some of them:

```python
drawn = MultimodalDataset(sources, sample_ids=samples, y=protein, partitions=parts,
                          repetitions={"join": "combinations", "limit": 4, "seed": 7})
print(len(drawn))  # 160
```

The same seed draws the same rows. Without `seed`, it is 0. A warning gives it.

### One model for each source

With `"rows"`, a row has one source. Each model learns from the scans of its source, and the last model reads one
prediction of each source for each sample:

```python
scans = MultimodalDataset(sources, sample_ids=samples, y=protein, partitions=parts, repetitions={"join": "rows"})
recipe = [
    KFold(5, shuffle=True, random_state=1),
    {"branch": {"by_source": True, "missing_source_policy": "zero_with_indicator", "steps": [Ridge()]}},
    {"merge": "predictions"},
    Ridge(0.1),
]
stack = nirs4all.run(recipe, scans, verbose=0)
print(len(scans), round(stack.best.score("cv.rmse"), 3))  # 280 0.3
```

The run warns that each source has no row for the scans of the others. This is what `"rows"` means.

### Scans that are missing

`"mean"`, `"median"` and `"combinations"` take the scans that a sample has. With `"columns"`, a sample without its third
Raman scan has no row in `raman_3`. Say what the model reads there, with a merge before it:

```python
{"merge": {"sources": {"strategy": "concat", "missing_source_policy": "zero_with_indicator"}}}
```

The missing columns are then 0, and one more column for each scan says 1 or 0: present or not. `"counts": {"raman": 3}` and
`"complete": True` in `repetitions` stop when a sample lacks a scan.

## From files

Each file has a column with the name of the sample, and can have one with the name of the scan. **Each other column is a
measurement.** The file of the targets has one row for each sample.

```yaml
sources:
  - {name: mir, train_x: mir_train.csv, test_x: mir_test.csv}
  - {name: raman, train_x: raman_train.csv, test_x: raman_test.csv}
  - {name: nirs, train_x: nirs_train.csv, test_x: nirs_test.csv}
shared_targets: {path: protein.csv}
global_params: {delimiter: ","}
repetitions:
  sample: leaf          # the column with the name of the sample
  repetition: scan      # the column with the name of the scan. Leave it out if there is none
  join: combinations
```

`nirs4all.run(recipe, "leaves.yaml")` reads it. The folder `examples/sample_configs/datasets` of the repository has four
complete files, `G01` to `G04`.

## Predict

New samples come in the same form, with the same `join` and without targets:

```python
new = ["new-1", "new-2"]
fresh = MultimodalDataset(tables(new, np.array([7.0, 12.0])), sample_ids=new, repetitions={"join": "combinations"})
prediction = nirs4all.predict(result, fresh)
table = prediction.table()                           # one row for each combination: new-1:mir_1+raman_1+nirs_1
by_sample = table["predicted"].groupby(table["sample_ids"].str.split(":").str[0]).mean()
print(by_sample.round(1).to_dict())  # {'new-1': 6.4, 'new-2': 12.1}
```

## See also

- {doc}`aggregation`: several scans of a sample in one table
- {doc}`multimodal`: images, series and tables, and samples that lack a source
- {doc}`/reference/nodes/repetitions`: scans of one source side by side, as a step of a recipe
