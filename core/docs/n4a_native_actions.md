# Models in `.n4a` files

`export` writes a run or a fitted model to a `.n4a` file, and `load_model` reads it. `predict`
and `retrain` also take the path of the file. These functions are the same in every language:
see [the functions by language](SDK_API_PARITY.md).

The file holds the recipe as you wrote it (`recipe.json`), the scores, the predictions and one
member for each fitted state. It holds no row of the dataset, except in the state of a method
that keeps its training rows, such as a nearest-neighbour model.

`inspect_n4a` lists the members and the links between them, and loads no model. To take out
the members as files, use the command `n4a-read`:

```sh
nirs4all n4a-read --archive model.n4a --directory parts
```

## What is checked

Core checks each member against its size and its SHA-256 when it reads it. DAG-ML checks that
the recipe, the graph, the folds and the fitted states belong together, and Methods checks each
state before it loads it. These checks find a damaged or an inconsistent file. They do not say
who wrote it: a model of scikit-learn, Torch or R can run code when it is loaded, so open only a
file that you trust.

A reader refuses a format, a feature, an operator or a state that it does not know, and the
message names it. There is no conversion from another version.

## Train a model again

`retrain` with `mode` `full` runs the recipe again on the new rows, with its folds and its
selection. With `mode` `transfer`, the fitted transformers and selectors stay, and the model is
fitted once on all the new training rows:

- Row filters and augmenters run again on the new rows, with the kept states before them.
- There are no folds and no score. The metadata of the campaign holds
  `native_pipeline_transfer_of`, the fingerprint of the source model.
- `new_model` is a step `{"model": ...}`, also of a host, which replaces the last model. The
  transfer takes the pipeline of the winner, and keeps its steps on the target too. The
  parameters of the model must be fixed: a recipe with `finetune_params` or `tuning` needs
  `new_model`, or mode `full`. A recipe with several models, such as a stack, needs mode
  `full`: its last model learns from out-of-fold predictions.
- The new rows need the bands of the first training, in any order. Core reads them as those of a
  prediction (see "Bands of new rows" in `native_pipeline_contract.md`) and refuses other bands
  by their name. The type `float32` or `float64`
  may differ.
- A second transfer starts from the kept states. A `full` retrain after a transfer fits
  every step again, also without folds.

Example: a scaler and a Ridge trained on instrument A, then a transfer on 8 samples of
instrument B. The scaler keeps the means of A, and only the Ridge is fitted on B.

## Other contents

The [container](contracts/n4a-container-v1/README.md) also holds recipes, datasets, scores and the
models of other programs. `write_n4a_container` writes such a file and `open_n4a_file` reads it.
Core gives their bytes back unchanged and does not run them.
