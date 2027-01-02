# Write a Recipe

A recipe is a list of steps. The spectra go through them from the first to the last, and the model comes at the end.

```python
import nirs4all
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

pipeline = [
    roles.SNV(),                                                  # correct each spectrum
    roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1),  # take its derivative
    StandardScaler(),                                             # give each band the same scale
    {"y_processing": MinMaxScaler()},                             # scale the measured values
    KFold(n_splits=5, shuffle=True, random_state=1),              # make the folds
    {"model": PLSRegression(n_components=10), "name": "PLS-10"},  # learn
]
result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1, verbose=0)
print(result.best.score("cv.rmse"))
```

## Put the steps in a good order

1. **Correct each spectrum first**: SNV, MSC, baseline, smoothing, derivative.
2. **Then work on the columns**: scaling, PCA, selection of bands. A scaler before SNV changes the shape of each
   spectrum, and SNV then corrects something that the instrument never measured.
3. **The splitter** goes anywhere before the model. A step before it still learns only from the training rows of each
   fold. A splitter that measures distances, such as `roles.KennardStone`, reads the spectra at its place.
4. **The model** comes last, or before the merge of a {doc}`stack <stacking>`.

## Write a step

These lines give the same step:

```python
roles.SNV()                                       # an object
roles.SNV                                         # its class, with the default parameters
{"preprocessing": roles.SNV(), "name": "snv"}     # with a name, for the results and for a search
{"class": "n4m:preprocessing.scatter.snv"}        # in words, for a file and for the other languages
```

An object of Python has a name in words too: `{"class": "sklearn.preprocessing.MinMaxScaler", "params": {"clip": True}}`.
Any class with `fit` and `transform`, or `fit` and `predict`, can be a step. Put your own classes in a module that Python
can import, so that a saved model finds them again.

## Say what a step does

| Step | Effect |
| --- | --- |
| `{"model": m, "train_params": {...}}` | The model, with the settings of its training |
| `{"y_processing": MinMaxScaler()}` | Scale the measured values. The predictions come back in their unit |
| `{"exclude": roles.YOutlierFilter(method="iqr")}` | Leave odd samples out of the training |
| `{"sample_augmentation": {...}}` | Add changed copies of the training spectra |
| `{"feature_augmentation": [roles.SNV(), roles.FirstDerivative()]}` | Put several views of a spectrum side by side |
| `{"branch": [[...], [...]]}`, then `{"merge": "features"}` or `{"merge": "predictions"}` | Go through several paths, then join them |
| `{"_or_": [...]}`, `{"_range_": [...]}`, `{"_grid_": {...}}` | Compare several recipes |

{doc}`/reference/pipeline_keywords` describes them all.

## Keep it in a file

```yaml
pipeline:
  - class: n4m:preprocessing.scatter.snv
  - y_processing: {class: sklearn.preprocessing.MinMaxScaler}
  - class: sklearn.model_selection.KFold
    params: {n_splits: 5, shuffle: true, random_state: 1}
  - _grid_: {n_components: [5, 10, 15]}
    model: {class: sklearn.cross_decomposition.PLSRegression}
```

Give the path of the file in place of the list: `nirs4all.run("recipe.yaml", data)`. A workspace also keeps recipes by
name, and gives the recipe of any run that it holds: see {doc}`/reference/storage`.

## Check it before a long run

```bash
nirs4all recipe-check --input recipe.yaml
```

The answer has the number of steps and of variants, here 4 and 3.

A recipe that cannot run is refused before any training, and the message names the step and the words that it knows.
A wrong name of a parameter is refused too.

## Run several recipes

`nirs4all.run([recipe_a, recipe_b], data)` trains the two recipes on the same data. A list of datasets works in the same
way. `result.models.table(columns=["name", "recipe_id", "dataset", "cv.rmse"])` says which recipe and which dataset each model comes from.

## See also

- {doc}`/reference/pipeline_syntax`: the complete syntax
- {doc}`structure_search`: which steps to keep
- {doc}`generators`: many variants from one recipe
- {doc}`other_languages`: a step of R in a recipe of Python
