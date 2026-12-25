# Late fusion with partial observations

The public `by_source` pipeline trains one model per source, then a fusion model
on the OOF predictions organized by DAG-ML. The sources can keep their original
ranks: each branch contains its encoder, for example `TensorPCA` for an image or
a series of fixed size.

Two policies are separate:

- `missing_source_policy="error"` requires all sources for each row;
  `"zero_with_indicator"` predicts a branch only on the rows where its source is
  present and adds a presence indicator to its predictions.
- `target_policy="complete"` requires complete targets; `"per_target"` trains
  each regression target only on its observed values, with an encoder refitted on
  that same intersection. The targets are not imputed.

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import TensorPCA

# cohort is a MultimodalDataset of nirs4all-io: the sources carry their
# sample_ids and presence_mask; the targets carry target_names and target_mask.
pipeline = [
    GroupKFold(3),
    {"branch": {
        "by_source": True,
        "missing_source_policy": "zero_with_indicator",
        "target_policy": "per_target",
        "steps": {
            "nir": [StandardScaler(), Ridge(alpha=0.1)],
            "image": [TensorPCA(n_components=2), Ridge(alpha=0.2)],
        },
    }},
    {"merge": "predictions"},
    Ridge(alpha=0.5),
]
result = nirs4all.run(pipeline, cohort, engine="dag-ml", refit=True,
                     save_artifacts=True, random_state=19)
meta = result.runs[-1]
archive = meta.export("late_partial.n4a")
prediction = nirs4all.predict(archive, prediction_cohort, engine="dag-ml")
result.close()
```

Select the run of the final model to export the complete stack. The best global
score can belong to a single branch; its `.n4a` `export()` is refused before
anything is written, because that component cannot replay missing sources on its
own. The export does not retrain, and does not silently replace this model with
another one.

For classification, use one complete target and classifiers that have
`predict_proba` in all branches and in the final model. The fusion receives the
**K columns** of the common vocabulary, in the same order, and one indicator per
source. Absent rows produce no class distribution; the zeros of the fusion table
come with separate masks. All classes must be observed in each real training
scope.

The Python archive keeps the anchors of the components that were really refitted:
weights, complete IO schema, order of the sources, policies, vocabulary and rows
used per target. Loading it checks the joblib bytes and these anchors separately.
The replay runs only the native `PREDICT` phase, without FIT, CV or HPO. It is a
trusted Python archive, with its dependencies, and not a portable Core model for
R/WASM.

The prediction cohort must declare the same sources, in the same order and with
the same schemas. Declare a source that is completely absent with a
`presence_mask` that is entirely false and buffers of the declared shape; its
branch is not called. There is no padding, no implicit remapping of the
vocabulary and no silent change of order. The groups and the target masks
determine the real training scopes; the Test data stay a separate native cohort.

This partial profile works in the space of the original targets. A separate
`y_transform` step is refused before training; a `TransformedTargetRegressor`
inside a model stays part of the captured fitted state. Classification needs
complete labels; `per_target` applies to regression.

The small data used by the tests of this feature are deterministic fixtures. No
multimodal product generator is added.
