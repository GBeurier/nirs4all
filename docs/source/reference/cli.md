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
nirs4all dataset-check --input dataset.yaml
```

`recipe-check` gives the number of steps and variants. It creates no operator, so only the run finds
an unknown class or parameter. `dataset-check` shows how the file is read, the files that are missing
and the keys that nothing uses.

## Read a workspace

```bash
nirs4all workspace-create --workspace trial
nirs4all workspace-runs --workspace trial
nirs4all workspace-best --workspace trial --metric rmse --count 5
nirs4all workspace-predictions --workspace trial --dataset wheat --partition test
nirs4all workspace-statistics --workspace trial
nirs4all workspace-records --workspace trial
nirs4all workspace-record --workspace trial --profile nirs4all.python.conformal-result.v1 --record-id moisture
```

`workspace-best` ranks on the cross-validation score, for each dataset. `--partition test --scope refit`
ranks on the test score. `workspace-records` lists the saved tuning, conformal and robustness results,
and one record for each Python run. `workspace-record` shows one of them; for a run, it gives the name,
the status and the dates.

These commands only read, except `workspace-create`. To remove a run, use the Python API:
{doc}`workspace`.

## All commands

The [command line of Core](https://github.com/GBeurier/nirs4all-core/blob/main/docs/command_line.md)
has the other commands: results, charts, tuning, prediction intervals, robustness and `.n4a` files.
{doc}`/migration/python_1_11` gives the new form of each command of version 1.10.
