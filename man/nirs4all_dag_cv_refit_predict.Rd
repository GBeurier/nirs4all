\name{nirs4all_dag_cv_refit_predict}
\alias{nirs4all_dag_cv_refit_predict}
\title{Run a native DAG-ML CV, refit and predict campaign from R matrices}
\description{Builds an explicit fold campaign. DAG-ML owns phase scheduling, out-of-fold evidence, variant selection, refit and replay. Eligible native-only n4m refits carry N4MM bytes in the DAG bundle; other fitted states remain RDS sidecars. A named list of pipelines compares fixed candidates by OOF RMSE for regression or accuracy for classification, then refits the winner. With \code{split_steps = TRUE}, each preprocessing step is a separate DAG node; n4m feature branches and joins may be composed with sequential steps. The replay cohort is the training cohort, not an independent test set. Arbitrary model branching and adaptive HPO are not yet exposed.}
\usage{
nirs4all_dag_cv_refit_predict(pipeline, X, y = NULL, folds = 5L,
  sample_ids = NULL, root_seed = 1L, cli = Sys.getenv("NIRS4ALL_DAGML_CLI", "dag-ml-cli"),
  workdir = tempfile("nirs4all-dag-"), process_workers = 1L,
  group_ids = NULL, split_steps = FALSE, splitter = NULL)
}
\arguments{
\item{pipeline}{Pipeline definition with a built-in learner, or a named list
of at least two such pipelines to compare by native OOF score. Seeded native
augmentations, when present, apply only to each training fold and refit X.}
\item{X}{Finite numeric samples-by-features matrix or a
\code{nirs4all_dataset} from \code{nirs4all_from_formats()}.}
\item{y}{Finite numeric regression target or factor/character class labels; omit for a dataset.}
\item{folds}{Integer number of non-shuffled folds. DAG-ML plans the default
assignments. Groups of equal sizes take the order of their names, capital
letters first (\code{B}, \code{D}, \code{a}, \code{c}), in every locale.}
\item{sample_ids}{Optional unique sample IDs aligned to X and y.}
\item{root_seed}{Non-negative DAG-ML root seed.}
\item{cli}{Path to the dag-ml-cli executable.}
\item{workdir}{New or empty output directory.}
\item{process_workers}{Positive process-adapter worker count.}
\item{group_ids}{Optional group ID per sample. Named vectors must match
\code{sample_ids} exactly. Validation folds preserve whole groups.}
\item{split_steps}{If \code{TRUE}, run each n4m preprocessing step as a
separate DAG transform node. Named variants must have the same number of
steps; their methods and parameters may differ. Each
\code{nirs4all_concat()} step is lowered to parallel branch transforms and a
feature-join node; concat steps may be composed with other preprocessing
steps but cannot yet be combined with variants. Train-only augmentations are
refused with \code{split_steps} because that would change their position
relative to preprocessing.}
\item{splitter}{Optional \code{nirs4all_native_splitter()} specification
for SPXY fold, grouped SPXY fold or binned stratified group fold. Its
\code{n_splits} must equal \code{folds}; one-shot splits are refused.}
}
\value{Native DAG-ML outcome list with the persisted workdir path.}
