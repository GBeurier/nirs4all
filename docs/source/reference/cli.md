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

## Fit a recipe

`run` needs three things:

| Option | Value |
| --- | --- |
| `--input` | A JSON file with the recipe in `pipeline` and the data in `dataset`: a dataset file, or a record |
| `--run-id` | A name for this run |
| `--methods-library` | The path of the library of Methods. `python -c "import n4m; print(n4m.library_path())"` prints it |

The dataset file `dataset.json` names the files of the spectra and of the target:

```json
{"train_x": "spectra.csv", "train_y": "moisture.csv"}
```

Here `spectra.csv` has the wavelengths in its first line, then one line for each sample, with `;` between the cells.
`moisture.csv` has the name of the target, then one value on each line.

The request `run.json` holds the recipe. An operator of Methods starts with `n4m:`:

```json
{
  "pipeline": [
    "n4m:preprocessing.scatter.snv",
    {"split": "kfold", "n_splits": 3},
    {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 2}}}
  ],
  "dataset": "dataset.json"
}
```

```bash
LIBRARY=$(python -c "import n4m; print(n4m.library_path())")

nirs4all run --input run.json --run-id first --methods-library "$LIBRARY" --destination first
echo '{}' > model.json
nirs4all export --archive first --input model.json --destination model.n4a
nirs4all predict --archive model.n4a --input new.json --run-id first-prediction --methods-library "$LIBRARY"
```

`run` writes its results in the new folder `first`. `export` writes the best model of this folder, or the one that `--model` names, in a
`.n4a` file. Its `--input` can say what the file holds, such as `{"contents": "results"}`.
`new.json` has the new spectra and their names, such as
`{"x": [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]], "sample_ids": ["new"]}`, with as many columns as `spectra.csv`.

To read the scores, write the results as a page, and open `first.html` in a browser. Every language also opens the folder, as
`nirs4all.open_results("first")` in Python.

```bash
echo '{"results": ["first"]}' > page.json
nirs4all save --input page.json --destination first.html
```

To keep the run in a workspace:

```bash
nirs4all create_workspace --workspace trial
nirs4all workspace-import --workspace trial --input first
nirs4all workspace-runs --workspace trial --order best
```

For an operator of Python, write `python:` before its name, and name the Python that runs it:

```bash
# In run.json: {"model": {"class": "python:sklearn.linear_model.Ridge"}}
export NIRS4ALL_HOST_PYTHON=$(which python)
nirs4all run --input run.json --run-id ridge --methods-library "$LIBRARY" --destination ridge
```

The same prefix exists for other languages, such as `r:`:
[Operators of several languages](https://github.com/GBeurier/nirs4all/blob/main/core/docs/host_programs.md).
`--progress stderr` follows the run, and `--stop FILE` stops it when this file exists.

## Read a workspace

```bash
nirs4all create_workspace --workspace trial
nirs4all workspace-runs --workspace trial
nirs4all workspace-runs --workspace trial --dataset wheat --order best
nirs4all workspace-records --workspace trial
nirs4all workspace-record --workspace trial --profile nirs4all.python.conformal-result.v1 --record-id moisture
nirs4all robustness_rows --workspace trial --record-id leaves --format html --output leaves.html
```

`workspace-runs` gives each run with its dates, its status, its best model and the score that chose it. The newest run comes first, or the
best one with `--order best`. `--project` and `--status failed` keep some of them. For the models, the predictions and the charts, open the
workspace in a language: {doc}`storage`.

`workspace-records` lists the saved tuning, conformal and robustness results, and `workspace-record` shows one of them.
`robustness_rows` writes a robustness report as a page in Markdown or HTML, or its rows
in JSON. It also reads a report from a file, with `--input`.

These commands only read, except `create_workspace`. A run that failed is listed with its error.

## Change a workspace

```bash
nirs4all workspace-export-model --workspace trial --run-id RUN --destination model.n4a
nirs4all workspace-recipe-save --workspace trial --recipe-id snv-pls --input pipeline.yaml --tags nir,pls
nirs4all workspace-recipes --workspace trial --tag nir
nirs4all workspace-merge --workspace trial --input other-trial
nirs4all workspace-remove-predictions --workspace trial --run-id RUN --models MODEL --dry-run true
nirs4all workspace-remove-run --workspace trial --run-id RUN
nirs4all workspace-backup --workspace trial --destination trial-small
```

`workspace-export-model` writes the best model of the run, or the one that `--model` names. `workspace-remove-predictions` removes the
predictions and the files of some models, and keeps their scores: `--dry-run true` only says how many bytes.
`workspace-recipe-save --from-run RUN` keeps the recipe of a run. `workspace-merge` leaves out an entry that
has the name of another one, and says so. A removed run leaves the lists, and the copy of
`workspace-backup` does not have its files. {doc}`storage` has the same operations in Python.

## All commands

The [command line of Core](https://github.com/GBeurier/nirs4all/blob/main/core/docs/command_line.md)
has the other commands: charts, prediction intervals, robustness and `.n4a` files.
{doc}`/migration/from_1_11` gives the new form of the commands of version 1.11, and {doc}`/migration/python_1_11` of those of 1.10.
