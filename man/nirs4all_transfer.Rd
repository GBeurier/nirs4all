\name{nirs4all_transfer}
\alias{nirs4all_transfer}
\alias{nirs4all_load_model}
\alias{nirs4all_trained_on}
\alias{nirs4all_training_columns}
\title{Models outside the run that made them}
\usage{
nirs4all_load_model(path, cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
 methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")))
nirs4all_transfer(model, dataset, new_model = NULL, methods_library = NULL,
 run_id = .nirs4all_run_id("transfer"), cli = NULL)
nirs4all_trained_on(object, dataset)
nirs4all_training_columns(data, trained,
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
}
\arguments{
\item{path}{File \code{.n4a} of a run or of one fit.}
\item{model}{Result of \code{\link{nirs4all_run_pipeline}}, model of \code{nirs4all_load_model()}, or path of a \code{.n4a} file.}
\item{dataset}{Dataset record or object with the new rows of the training.}
\item{new_model}{Step of the recipe language, such as \code{list(model = list(class = "n4m:models.regularized.ridge"))}, in place of the last model.}
\item{object}{Result of \code{nirs4all_run_pipeline()}.}
\item{data}{Dataset with other or more columns than the training.}
\item{trained}{Run, or dataset of a training.}
\item{methods_library, run_id, cli}{See \code{\link{nirs4all_run_pipeline}}.}
}
\description{Read a model from its file, keep its fitted steps and fit its last model once on new data, and ask what it was trained on.}
\value{\code{nirs4all_load_model()} gives the run, the model of one fit, or \code{NULL} when another part of the ecosystem wrote the file. \code{nirs4all_transfer()} gives a model without folds and scores for \code{\link{nirs4all_pipeline_predict}}, \code{nirs4all_pipeline_retrain} and \code{nirs4all_pipeline_export}. \code{nirs4all_trained_on()} says whether the samples, names, values and partitions are the same. \code{nirs4all_training_columns()} gives, for each source of \code{data}, the numbers from 1 of the columns that hold the bands of the training, in its order. A missing band is refused.}
