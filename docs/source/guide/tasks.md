# 3. Choose the operation you need

**You will learn:** when to run, predict, retrain, calibrate or read results. Start from what you have. {doc}`languages` gives the name of each function in your language.

| You have | You want | Operation | Where |
|---|---|---|---|
| Measurements with their target | A model | Run | {doc}`start` |
| A recipe with choices | The list of its candidates, before any fit | Expand | {doc}`pipelines` |
| A model with parameters to choose | Values that an optimizer proposes | Search | {doc}`/user_guide/models/hyperparameter_tuning` |
| A saved model and new spectra | Predictions | Predict | {doc}`deployment` |
| A saved model and new rows with their target | A model of these rows | Retrain | {doc}`/user_guide/deployment/retrain_transfer` |
| A fixed model and other rows with their target | Intervals around the predictions | Calibrate | {doc}`/user_guide/models/calibration_and_robustness` |
| A fixed model and a change of the spectra | The effect on the errors | Robustness | {doc}`/user_guide/models/calibration_and_robustness` |
| Several finished runs | A comparison | Read a workspace | {doc}`results` |

Two operations look alike:

- The **refit** is a part of the run: the winner learns again on all the training rows.
- To **retrain** is a new run of the recipe on new rows. With the mode `transfer`, the fitted steps stay and only the model learns. No mode goes on from the weights of a saved network.

## Which settings change the scientific answer?

| Setting | Examples | What it defines |
|---|---|---|
| Data | Target, sources, repetitions, test rows | The question |
| Recipe | Order of the steps, model, branches | The relation that the model learns |
| Evaluation | Folds, metric | What a score means |
| Search | Alternatives, number of trials, seed | The candidates that compete |
| Storage and display | Workspace, charts | Nothing in the scores |

**Checkpoint:** a saved model and new spectra without a target need a prediction, and no run. Two possible recipes need one run on the same folds. Continue to {doc}`datasets`.
