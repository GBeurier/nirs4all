# Recipe and Data in Files

A YAML file describes the data, and another one the recipe. A few lines of Python run them. Files are easy to keep with a
project, to compare and to share. JSON files with the same keys work too.

## 1. Describe the data

Write `dataset.yaml`:

```yaml
name: wheat_protein
task_type: regression

train_x: data/Xcal.csv        # one row for each sample, one column for each band
train_y: data/Ycal.csv
train_group: data/Mcal.csv    # metadata: site, date, name of the sample
test_x: data/Xval.csv
test_y: data/Yval.csv
test_group: data/Mval.csv

global_params:
  delimiter: ";"
  has_header: true
  header_unit: cm-1
  signal_type: absorbance
```

The paths start at the folder of this file. The metadata and the test files are optional. {doc}`/user_guide/data/loading_data`
has the other forms.

## 2. Write the recipe

Write `pipeline.yaml`:

```yaml
pipeline:
  - class: n4m:preprocessing.scatter.snv
  - class: n4m:preprocessing.derivatives.savitzky_golay
    params: {window_length: 11, polyorder: 2, deriv: 1}
  - class: sklearn.model_selection.KFold
    params: {n_splits: 5, shuffle: true, random_state: 1}
  - model:
      class: sklearn.cross_decomposition.PLSRegression
      params: {n_components: 10}
```

A name that starts with `n4m:` is a method of the package `n4m`, which every language has: {doc}`/reference/transforms`
lists them. The other names are classes of Python.

## 3. Check the files

```bash
nirs4all dataset-check --input dataset.yaml
nirs4all recipe-check --input pipeline.yaml
```

The first command shows how the files are read, and names a missing file. The second one gives the number of steps and of
variants. Nothing is trained.

## 4. Run

```python
import nirs4all

result = nirs4all.run("pipeline.yaml", "dataset.yaml", name="wheat_pls", random_state=1)

print(f"Cross-validation: RMSE {result.best.score('cv.rmse'):.3f}")
print(f"Test rows: RMSE {result.best.score('test.rmse'):.3f}")
result.export("wheat_protein.n4a")
```

The file `wheat_protein.n4a` holds the prepared steps and the final model, and no spectra of yours. {doc}`/user_guide/predictions/making_predictions`
shows how to predict with it.

## In another language

R, Octave, JavaScript and Rust have their own package, which reads the same recipe. {doc}`/guide/languages` shows the same
work in each one. The names of Python classes, such as `sklearn.cross_decomposition.PLSRegression`, need Python: for a
model that every language runs, write `class: n4m:models.pls.pls_regression`.
