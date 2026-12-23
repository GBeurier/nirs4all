# A two-band calibration in an installed R learner

Suppose an additive background shifts both absorbance readings by the same amount. Their difference cancels that shift. The small [bandcontrast](bandcontrast) package estimates an intercept and slope on this difference using base R least squares. It exports `band_learner()`, which returns a fresh, untrained `mlr3::LearnerRegr`. Use a pair of finite numeric bands in a consistent order, one measured response per row and unique sample IDs. The band difference must vary in each training fold.

## Run the qualification

Use a POSIX shell and run the following command from this directory. Put R, Rscript, nirs4all-core-archive and dag-ml-cli on PATH. The R host and adapter workers must see the same dependencies through their normal library paths. Install nirs4all with its native dependencies, dagml, mlr3, R6 and recipes first. Leave bandcontrast out of those libraries so the missing-package test is meaningful.

```sh
sh qualify.sh
```

The script builds and installs the example in a temporary library. It removes the library and experiment when it exits. The tested Linux combination is R 4.3.3, nirs4all 0.12.0, Core 0.11.0, dagml and dag-ml-cli 0.13.0, n4m 1.10.1, mlr3 1.8.0 and R6 2.6.1.

[Training](train.R) compares the calibration with a mean predictor on twelve synthetic samples. DAG-ML assigns every third row to each validation fold. The check computes held-out predictions independently from covariance and variance. It verifies both candidates' fold RMSEs, the selected predictions by ID and the single full-data refit. Expect an out-of-fold RMSE near 0.268 for the calibration and 1.322 for the baseline. The predictions that DAG-ML returns on the refit rows only check the saved model.

[Replay](replay.R) starts in a fresh R process. It blocks both host fitting and the least-squares fit, then predicts four new spectra without targets. The API returns results in input order. The check uses the shuffled row IDs to look up independent expected values. Two more processes verify refusal when the learner package is absent and when bytes of a private copy of the fitted file change. Swapping the two named columns must also fail.

The second run inserts `nirs4all_recipes_normalize(c("ref", "sample"))`
before the calibration. The independent predictions use the mean and
standard deviation from each training partition, and the check detects
the different predictions produced by full-cohort scaling. The cold
consumer traps `recipes::prep()`, checks ordered prediction on shuffled
new IDs and verifies refusal of an incompatible recorded recipes version.

## Keep a fitted model

For your own data, install the package in an R library visible to every worker.

```sh
R CMD INSTALL bandcontrast
```

Give the calibration matrix `X` unique row names and named columns. Pass the aligned response vector `y`. Use a fresh work directory for each run.

```r
library(nirs4all)
learner <- nirs4all_mlr3(bandcontrast::band_learner())
pipeline <- nirs4all_pipeline(learner = learner)
outcome <- nirs4all_dag_cv_refit_predict(pipeline, X, y, folds = 3L,
                                         workdir = "calibration")
saved <- nirs4all_dag_export(outcome, "winner.n4a")
saved$report$archive_sha256
```

Record that digest in a trusted location. Move the archive to a matching
R installation. You can inspect its requirements before installing the
learner. Only import a model from a trusted source. Prediction executes
R code, and fitted models can retain sensitive data.

```r
library(nirs4all)
info <- nirs4all_dag_inspect("winner.n4a")
info$refit$runtime
restored <- nirs4all_dag_import("winner.n4a", approved_sha256, "restored")
predicted <- nirs4all_dag_predict(restored, new_X)
setNames(predicted, rownames(new_X))
```

Supply the trusted digest as `approved_sha256` and use the original named
columns for `new_X`. Keep the restored directory until prediction is
complete. Import verifies the archive and checks the recorded versions.
Use an independently approved environment for the actual packages and
system libraries. The receiving host needs R to execute the model.
