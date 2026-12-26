# Command line

Core has one command line for all languages: the program `nirs4all-core-archive`, and
`nirs4all` of the Python package `nirs4all`, which starts the same commands. A command has
named options only and gives JSON on the standard output, or in the new file that
`--output` names. A refused command writes its reason on the standard error and ends with
the status 1.

```sh
nirs4all help
```

## Before a run

| Command | What it does |
| --- | --- |
| `recipe-check --input recipe.yaml` | Reads a recipe in JSON or YAML with DAG-ML: number of steps, number of variants and warnings. Nothing is fitted and no operator is created, so an unknown class or parameter is found by the run. |
| `recipe-expand`, `generate` | Give the variants themselves. |
| `recipe-keywords` | Lists the words that a recipe can hold. |
| `dataset-check --input dataset.yaml` | Shows how IO reads a dataset file or a folder, the files that are missing and the keys that nothing reads. |

## Runs of a workspace

Every command takes `--workspace DIR`.

| Command | What it does |
| --- | --- |
| `workspace-create` | Creates an empty workspace. The folder can hold other files. |
| `workspace-inspect` | Gives the identity and the revision, and counts the runs, recipes, datasets, predictions and records. |
| `workspace-runs` | Lists the runs with their datasets, models, metric, number of variants and selected variant. |
| `workspace-best` | Ranks the models of all runs. |
| `workspace-predictions` | Lists the predictions with their scores, without their values. Options: `--run-id`, `--dataset`, `--model`, `--partition`, `--fold`. |
| `workspace-statistics` | Counts the models of each dataset and gives the mean, lowest and highest score. |
| `workspace-records` | Lists the saved tuning, conformal and robustness results. `--profile` keeps one kind. |
| `workspace-record` | Shows one of them: `--profile` and `--record-id`. |

`workspace-best` uses the cross-validation score of each model. DAG-ML knows if a high or a
low value is good. `--count` rows are given for each dataset, because the scores of two
datasets are not on the same scale. When the runs have different metrics, name one with
`--metric`. The test score is used only on request:

```sh
nirs4all workspace-best --workspace results --metric rmse --partition test --scope refit
```

`workspace --input request.json` gives access to all [workspace operations](native_workspace.md).

## Results, models and files

`results-read` answers a query, a ranking or the report table of a run, and `chart` draws its
charts. `workflow-run`, `workflow-predict`, `tuning-run`, `conformal-calibrate`,
`conformal-predict`, `robustness`, `pipeline-explain` and `transfer-choice` compute with the Methods library that
`--methods-library` names. `n4a-inspect`, `n4a-read`, `n4a-predict` and `n4a-retrain` work on
[`.n4a` files](n4a_native_actions.md).
