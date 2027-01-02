# 13. Find a node, parameter, example or solution

**Use this page as an index.** Start with the page that explains and shows an example, then open the reference for the exact words.

## Pipeline nodes, one family at a time

| What you want to do | User page with code and figure | Exact reference |
|---|---|---|
| Read the basic step forms | {doc}`operator step </reference/nodes/operator_step>` | {doc}`/reference/pipeline_syntax` |
| Change spectral/feature values | {doc}`preprocessing </reference/nodes/preprocessing>` | {doc}`/reference/transforms` |
| Change y for fitting and restore units | {doc}`target processing </reference/nodes/y_processing>` | {doc}`/reference/pipeline_keywords` |
| Fit a regressor or classifier | {doc}`model </reference/nodes/model>` | {doc}`/reference/models` |
| Compare alternatives before fitting | {doc}`generators </reference/nodes/generators>` | {doc}`/reference/generator_keywords` |
| Hold out rows/groups for validation | {doc}`split </reference/nodes/split>` | {doc}`/reference/splitters` |
| Duplicate paths or route sources/rows | {doc}`branch </reference/nodes/branch>` | {doc}`/user_guide/pipelines/branching` |
| Join features, predictions or row subsets | {doc}`merge </reference/nodes/merge>` | {doc}`/user_guide/pipelines/merging` |
| Annotate observations | {doc}`tag </reference/nodes/tag>` | {doc}`/reference/pipeline_keywords` |
| Exclude permitted training rows | {doc}`exclude </reference/nodes/exclude>` | {doc}`/reference/filters` |
| Make derived training measurements | {doc}`sample augmentation </reference/nodes/sample_augmentation>` | {doc}`/reference/augmentations` |
| Retain extra feature views | {doc}`feature augmentation </reference/nodes/feature_augmentation>` | {doc}`/user_guide/preprocessing/overview` |
| Concatenate transformed columns | {doc}`concat_transform </reference/nodes/concat_transform>` | {doc}`/reference/pipeline_keywords` |
| Reshape related scans | {doc}`repetitions </reference/nodes/repetitions>` | {doc}`/user_guide/data/aggregation` |
| Add inspection figures | {doc}`charts </reference/nodes/charts>` | {doc}`/user_guide/visualization/prediction_charts` |
| Choose transfer-oriented preprocessing | {doc}`auto-transfer </reference/nodes/auto_transfer_preproc>` | {doc}`/reference/pipeline_keywords` |
| Learn a correction to a base predictor | {doc}`residual model </reference/nodes/residual>` | {doc}`/reference/models` |

## Data and modalities

| Question | Worked guide/example | What to inspect |
|---|---|---|
| How do I load arrays, files or partitions? | {doc}`datasets`, {doc}`/user_guide/data/loading_data` | Rows, features, target and partitions |
| How do I combine spectra, images, series and tables? | {doc}`/user_guide/pipelines/multi_source` | One transform for each source, and sample names |
| What if a target is missing? | {doc}`/user_guide/data/loading_data` | The rows without a target are predicted, not learned |
| What if I have repeated scans? | {doc}`/user_guide/data/aggregation` | Specimen groups, origin IDs and scoring unit |

Runnable examples: [U03 several sources](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U03_multi_source.py) and [D04 merge of sources](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D04_merge_sources.py).

## Search, training and selection

| I need… | Start here | Meaning |
|---|---|---|
| A small explicit comparison | {doc}`pipelines` | Generate separate candidate recipes |
| Model-local parameter search | {doc}`/user_guide/models/hyperparameter_tuning` | Tune one model in its allowed training scope |
| Comparison of whole recipes | {doc}`/user_guide/pipelines/generators` | Choices of steps, models and branches |
| Three training-parameter scopes | {ref}`three-training-parameter-scopes` | Trial controls, ordinary fitting and refit overrides |
| Training again on new rows | {doc}`/user_guide/deployment/retrain_transfer` | The whole recipe, or the model only |
| The words of a search | {doc}`/reference/pipeline_keywords` | Fields and defaults |

**A search adds candidates, not evidence.** Keep the test rows out of it.

## Scores, uncertainty and stored results

| I need… | Open… | Check |
|---|---|---|
| RMSE, R² or classification metric definition | {doc}`evaluation`, {doc}`/reference/metrics` | Unit, direction, valid count and aggregation |
| CV selection versus refit test score | {doc}`/user_guide/scoring_and_refit` | Which observations produced each score |
| Diagnostic plots | {doc}`results`, {doc}`/user_guide/visualization/prediction_charts` | Partition, target names and readable values |
| Conformal intervals | {doc}`/user_guide/models/calibration_and_robustness` | Separate calibration/test data and achieved coverage |
| The effect of changed spectra | {ref}`planned-robustness-campaigns` | Kind and size of the change |
| Stored prediction queries | {doc}`/reference/predictions_api` | Run, candidate, fold, partition and sample IDs |
| The runs of a workspace | {doc}`interop`, {doc}`/reference/storage` | Status, scores and models of each run |

## Use a model, and find a function

- {doc}`languages`: the same functions in Python, R, Octave and JavaScript.
- {doc}`deployment`: save, reload, predict, and the cause of a problem.
- {doc}`interop`: give a model or all the runs to a colleague.
- {doc}`/user_guide/predictions/exporting_models`: the `.n4a` file of a model.
- {doc}`/api/module_api`: the functions of Python.
- {doc}`/reference/cli`: the commands.

## Find the cause of a problem

| What you see | Look at | Then |
|---|---|---|
| A program or a method is missing | {doc}`interfaces` | Install the same series of Core and Methods |
| Wrong shapes | The rows and columns, and the smallest fold | Print the shapes before the run |
| A refused recipe | The message: it names the step | Change this step: {doc}`/reference/pipeline_syntax` |
| A group in two folds | The column of the group or of the repetition | Name it in the dataset |
| A search that does not resume | The data, the space and the metric | Start a new search when one of them changed |
| Values beside the wrong samples | The names in the sources and in the output | Join by name |

Further help: {doc}`/user_guide/troubleshooting/faq`, {doc}`/user_guide/troubleshooting/dataset_troubleshooting`, {doc}`/migration/python_1_11`, {doc}`/migration/python_1_6`.

```{dropdown} For validators, forms and advanced tools

The documentation build emits the <a href="../_static/keyword-registry.json">keyword list</a> and <a href="../_static/tuning-summary.schema.json">tuning summary schema</a>.

The list gives the name, the place, the status and a short text for each word of a recipe.
```
