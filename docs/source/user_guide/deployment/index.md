# Deployment

```{toctree}
:maxdepth: 2

retrain_transfer
```

```python
import nirs4all

result = nirs4all.run(pipeline, dataset="data/")
result.export("best_model.n4a")

prediction = nirs4all.predict("best_model.n4a", "new_samples/")   # on any computer
```

| Page | Content |
| --- | --- |
| {doc}`/user_guide/predictions/exporting_models` | What a `.n4a` file holds, what it says of your data, and which languages read it |
| {doc}`/user_guide/predictions/making_predictions` | Predict with a file |
| {doc}`retrain_transfer` | Train a saved model on new data |
| {doc}`/reference/cli` | The same operations on the command line |

## Predict in a service

Load the model once, then predict each request:

```python
import nirs4all

model = nirs4all.load_model("best_model.n4a")


def answer(spectra):
    return model.predict(spectra).predicted.tolist()
```

Install in the service the version of nirs4all that wrote the file, and the libraries of its operators. Loading a file
with Python operators can run code: give the service only your own files.
