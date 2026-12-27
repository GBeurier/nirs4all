# Command line

The command `nirs4all` starts the commands of Nirs4all Core. The other languages use the same
commands with the program `nirs4all-core-archive`. Python adds three checks of its own installation.

```bash
nirs4all help                  # List the commands
nirs4all --version
nirs4all --test-install        # Check the installed packages and their versions
nirs4all --test-integration    # Fit a small pipeline
```

A command has named options only. It prints JSON, or writes it to the new file that `--output`
names. A refused command prints the reason and ends with the status 1.

## Check the files of a run

```bash
nirs4all recipe-check --input pipeline.yaml
nirs4all recipe-variants --input pipeline.yaml --count 20
nirs4all dataset-check --input dataset.yaml
nirs4all dataset-diff --input dataset.yaml --other new.yaml
```

`recipe-check` gives the number of steps and variants. It creates no operator, so only the run finds
an unknown class or parameter. `recipe-variants` lists the variants of a recipe with generators, and says
what each one changes from the first, such as `step 2 (Ridge): alpha 10, was 1`. `dataset-check` shows how the file is read, the files that are missing
and the keys that nothing uses. `dataset-diff` lists the places where two files are read differently, such as
`sources[0].params.delimiter`.

## Read a workspace

```bash
nirs4all workspace-create --workspace trial
nirs4all workspace-runs --workspace trial
nirs4all workspace-best --workspace trial --metric rmse --count 5
nirs4all workspace-predictions --workspace trial --dataset wheat --partition test --max-score 0.5
nirs4all workspace-statistics --workspace trial
nirs4all workspace-records --workspace trial
nirs4all workspace-record --workspace trial --profile nirs4all.python.conformal-result.v1 --record-id moisture
nirs4all robustness-report --workspace trial --record-id leaves --format html --output leaves.html
```

`workspace-best` ranks on the cross-validation score, for each dataset. `--partition test --scope refit`
ranks on the test score. `--min-score` and `--max-score` keep the predictions by the score of their
partition, with the metric that selected the model. `workspace-searches` lists the
parameter searches of the runs, `workspace-records` the saved tuning, conformal and robustness results,
and one record for each Python run. `workspace-record` shows one of them; for a run, it gives the name,
the status and the dates. `robustness-report` writes a robustness report as a page in Markdown or HTML, or its rows
in JSON. It also reads a report from a file, with `--input`.

These commands only read, except `workspace-create`. A run that failed is listed with its error.

## Change a workspace

```bash
nirs4all workspace-export-model --workspace trial --run-id RUN --destination model.n4a
nirs4all workspace-recipe-save --workspace trial --recipe-id snv-pls --input pipeline.yaml --tags nir,pls
nirs4all workspace-recipes --workspace trial --tag nir
nirs4all workspace-merge --workspace trial --input other-trial
nirs4all workspace-remove-run --workspace trial --run-id RUN
nirs4all workspace-backup --workspace trial --destination trial-small
```

`workspace-recipe-save --from-run RUN` keeps the recipe of a run. `workspace-merge` leaves out an entry that
has the name of another one, and says so. A removed run leaves the lists, and the copy of
`workspace-backup` does not have its files. {doc}`storage` has the same operations in Python.

## All commands

The [command line of Core](https://github.com/GBeurier/nirs4all-core/blob/main/docs/command_line.md)
has the other commands: results, charts, tuning, prediction intervals, robustness and `.n4a` files.
{doc}`/migration/python_1_11` gives the new form of each command of version 1.10.
