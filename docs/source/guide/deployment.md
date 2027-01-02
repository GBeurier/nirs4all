# 8. Save a predictor and use it on new observations

**Your goal:** close the program that trained the model, reload the model and predict, without training again.

Imagine that a standardization learned a mean of 4 and a spread of 1.633 for one feature. A new value of 8 must become 2.449 with these numbers. A mean of the new rows would change the meaning of the recipe. So the file of a model holds the fitted steps together with the model.

```{figure} /assets/guide/deployment.svg
:alt: Export preserves learned preprocessing and model state; a fresh consumer loads it and predicts new raw observations without fitting.

**Save what was learned, then use it.** The recipe gives the steps and their settings. The model file also holds the means, scales, selected variables and coefficients.
```

## Choose what to keep

| File | Holds | Use it to |
|---|---|---|
| Recipe, `.json` or `.yaml` | The steps and their settings | Train another model |
| Model, `.n4a` | The fitted steps, the final model, the recipe and the scores, without your samples | Predict, explain, retrain |
| Results, a folder or a `.zip` file | All the models of a run, their scores and their predictions | Read and compare again, give to a colleague |
| Workspace, a folder | All the runs, their predictions and their models | Compare runs: {doc}`results` |
| Workspace in one file, `.n4w` | The same | Move the work: {doc}`interop` |

## Reload and predict

Step 4 of {doc}`start` reloads `model.n4a` in each language and predicts the file `new.json`. You can also give a matrix, with a name for each row:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
import nirs4all
import pandas as pd

new = pd.read_csv("new.csv")
prediction = nirs4all.predict("model.n4a", new.iloc[:, 2:].to_numpy(), sample_ids=list(new["sample_id"]))
print(prediction.table())
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

new <- read.csv("new.csv", check.names = FALSE)
as.data.frame(nirs4all_predict("model.n4a", as.matrix(new[, -(1:2)]), sample_ids = new$sample_id))
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
rows = strsplit(strtrim(fileread('new.csv')), "\n"); rows = cellfun(@(row) strsplit(row, ','), rows(2:end), 'UniformOutput', false);
names = cellfun(@(row) row{1}, rows, 'UniformOutput', false);
X = cell2mat(cellfun(@(row) str2double(row(3:end)), rows(:), 'UniformOutput', false));
prediction = nirs4all.predict('model.n4a', X, 'sample_ids', names);
[prediction.sample_ids(:), num2cell(prediction.predicted)]
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { readFile } from 'node:fs/promises';
import { predict } from 'nirs4all';

const rows = (await readFile('new.csv', 'utf8')).trim().split('\n').slice(1).map((line) => line.split(','));
const prediction = await predict('model.n4a', rows.map((row) => row.slice(2).map(Number)), { sample_ids: rows.map((row) => row[0]) });
console.log(await prediction.sample_ids, await prediction.predicted);
```

:::

::::

**Expected result:** the six values of {doc}`start`, beside their names.

Give the **raw** spectra: the file applies its own preprocessing. Spectra that already went through SNV would go through it twice.

## Check the new rows

| Keep the same | A mistake |
|---|---|
| Number, order and meaning of the features | Wavelengths sorted the other way |
| Unit and coordinates | Wavenumbers in place of nanometres |
| Names of the sources | A table given in place of the spectra |
| Known categories | The name of an instrument that the training never saw |

With a file, or with the column names of R, Core puts the wavelengths in the order of the training, and warns when the names differ. A plain matrix has no names: Core reads its columns by position, and says so in a warning. Another number of features is refused.

## Use the model in another language

A model of `n4m` steps predicts in every language, also in a web page. A step of a Python or R library needs a program of this language, with the library: {doc}`/user_guide/pipelines/other_languages`. To check a transfer, predict the same rows in both places. Compare the names exactly, and the values within a tolerance that you choose.

{doc}`/user_guide/predictions/exporting_models` also shows how to write the model of another candidate, or of a stored run.

## Find the cause of a problem

| What you see | Look at | Then |
|---|---|---|
| A method or a program is missing | {doc}`interfaces` | Install the same series of Core and Methods |
| The number or the names of the features differ | The columns of the training and of the new rows | Restore the columns of the training |
| The file is refused | Where the file comes from | Export the model again. Do not edit the file |
| Values beside the wrong samples | The names given with the rows | Give the names, and join by name |

**Checkpoint:** close the program, reload the model in your language, and find the same predictions. Continue to {doc}`catalog`.
