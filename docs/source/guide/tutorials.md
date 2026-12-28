# 11. Progress from a baseline to an advanced workflow

```{toctree}
:hidden:

interop
```

**Your goal:** add one mechanism at a time, and explain each one. Stop at the simplest recipe that answers your question. Keep the data and the folds from one stage to the next, so that the scores can be compared.

| Stage | Do | Check |
|---|---|---|
| 1. Baseline | {doc}`start` | What is one row? Why does a validation prediction come from a model that did not see this row? |
| 2. Preprocessing | {doc}`/examples/user/preprocessing`, with a fixed model and fixed folds | What does each step learn from the training rows, and what does it compute from one row? |
| 3. Folds and repetitions | {doc}`/examples/user/cross_validation`, and the exercise below | Are the scans of one specimen in one fold? |
| 4. Branches and stacking | Sections 2 and 3 of {doc}`pipelines`, then {doc}`/user_guide/pipelines/stacking` | What are the columns that the last model reads? |
| 5. Several sources | Section 4 of {doc}`pipelines`, then {doc}`/user_guide/pipelines/multi_source` | Which name joins the rows? |
| 6. Search | {doc}`/user_guide/models/hyperparameter_tuning` and {doc}`/user_guide/pipelines/generators` | How many candidates used these folds? Which rows measure the winner? |
| 7. Intervals and robustness | {doc}`/user_guide/models/calibration_and_robustness` | Did the calibration rows stay out of the training? |
| 8. Use | {doc}`deployment` and {doc}`interop` | Does the reloaded model give the same values for the same names? |

## Exercise · Keep the scans of a seed together

The file of {doc}`start` has two scans of each seed. Take the word `repetition` out of the dataset, and compare the errors:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
import json
from pathlib import Path

import nirs4all

data = json.loads(Path("dataset.json").read_text())
together = nirs4all.run("ridge.recipe.json", data, random_state=17)
del data["repetition"]
apart = nirs4all.run("ridge.recipe.json", data, random_state=17)
print(together.cv_best_score, apart.cv_best_score)
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

data <- jsonlite::fromJSON("dataset.json", simplifyVector = FALSE)
together <- nirs4all_run("ridge.recipe.json", data, random_state = 17)
data$repetition <- NULL
apart <- nirs4all_run("ridge.recipe.json", data, random_state = 17)
error <- function(result) nirs4all_results(result, "best")$cv$val_score
print(c(error(together), error(apart)))
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
text = fileread('dataset.json');
together = nirs4all.run('ridge.recipe.json', 'dataset.json', 'random_state', 17);
file = fopen('apart.json', 'w'); fwrite(file, strrep(text, '"repetition": "specimen"', '"name": "apart"')); fclose(file);
apart = nirs4all.run('ridge.recipe.json', 'apart.json', 'random_state', 17);
best = nirs4all.results(together, 'best'); disp(best.cv.val_score)
best = nirs4all.results(apart, 'best'); disp(best.cv.val_score)
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { readFile } from 'node:fs/promises';
import { run, results } from 'nirs4all';

const { repetition, ...data } = JSON.parse(await readFile('dataset.json', 'utf8'));
const error = async (dataset) => (await results(await run('ridge.recipe.json', dataset, { random_state: 17 }), 'best')).cv.val_score;
console.log(await error({ ...data, repetition }), await error(data));
```

:::

::::

**Expected result:** an RMSE of 0.589 with the seeds whole, and of 0.559 without. The second error is smaller because the model saw the other scan of the same seed. It answers another, easier question. For a new seed, trust the first one.

## Keep a notebook

| Field | Write |
|---|---|
| Question | Target, unit, independent unit, next samples |
| Data | Files, their origin, the rows that you left out and why |
| Evaluation | Folds, metric, test rows |
| Recipe | Steps in order, parameters, versions |
| Search | Candidates or number of trials, seed |
| Result | Score of the folds, winner, test score |
| Use | File of the model, and the check in the other language |

**Checkpoint:** explain your last recipe without the name of any function. For example: “I join the spectra and the markers by the name of the scan, normalize the spectra and scale the markers on the training rows, compare the settings on seeds that the model did not see, train the winner again on all of them, and apply it to raw spectra.”
