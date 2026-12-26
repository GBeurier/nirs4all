\name{nirs4all_pipeline_results}
\alias{nirs4all_pipeline_results}
\alias{nirs4all_run_pipelines}
\alias{nirs4all_pipeline_model}
\alias{nirs4all_pipeline_save}
\alias{nirs4all_pipeline_explain}
\title{Results of recipes, and their final models}
\usage{
nirs4all_run_pipelines(datasets, pipelines, source_id = NULL,
 methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
 run_id = .nirs4all_run_id("pipelines"),
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
 n_jobs = NULL, checkpoint = NULL, workspace = NULL, results_path = NULL)
nirs4all_pipeline_results(object,
 name = c("top", "best", "query", "report", "models", "notes", "validate",
  "classes"), ...)
nirs4all_pipeline_model(object, row = NULL)
nirs4all_pipeline_save(object, directory)
nirs4all_pipeline_explain(object, X = NULL, sample_ids = NULL, options = list(),
 methods_library = NULL, cli = NULL, metadata = NULL, dataset = NULL)
}
\arguments{
\item{datasets}{List whose items are lists with \code{dataset}, and optional \code{folds}, \code{operands}, \code{aggregate} and \code{refit_scope}, as \code{\link{nirs4all_run_pipeline}} takes them.}
\item{pipelines}{List of recipes. Each one runs on each dataset.}
\item{source_id, methods_library, run_id, cli, n_jobs, checkpoint, workspace, metadata}{See \code{\link{nirs4all_run_pipeline}}. The model gives \code{methods_library} and \code{cli} when they are \code{NULL}.}
\item{results_path}{Folder that gets one experiment for each run: its scores, its predictions and its model.}
\item{object}{Result of \code{nirs4all_run_pipeline()} or \code{nirs4all_run_pipelines()}. \code{nirs4all_pipeline_explain()} also takes the path of a \code{.n4a} file.}
\item{name}{\code{"top"} for the best rows by the validation score, \code{"best"} for the selected model, \code{"query"} for the rows that have the values of \code{filters}, \code{"report"} for the table of the models, \code{"models"} for the best row of each model name, \code{"notes"} for the warnings, the notices and the failed recipes, \code{"validate"} for the scores that are not numbers, \code{"classes"} for the classes of the final model in the order of its probabilities.}
\item{...}{Members of the request: \code{n}, \code{metric}, \code{partition}, \code{scope} (\code{"cv"}, \code{"folds"} or \code{"refit"}), \code{group_by}, \code{ascending}, \code{aggregate} and \code{arrays} for \code{"top"}, a named list \code{filters} for \code{"top"}, \code{"best"} and \code{"query"}, \code{naming} for \code{"report"}.}
\item{row}{Row of the results, or the identifier of a run in \code{run_ids}. Without it, the run of the best model.}
\item{directory}{New folder of the experiment, which a workspace imports.}
\item{X, sample_ids, dataset}{Rows to explain: a matrix with its sample names, or a dataset.}
\item{options}{Named list with \code{method} (\code{"auto"}, \code{"linear"}, \code{"permutation"}, \code{"kernel"} or \code{"exact"}), \code{baseline}, \code{n_background}, \code{background_indices}, \code{sample_indices}, \code{group_width} or \code{group_ranges}, \code{n_permutations}, \code{n_coalitions}, \code{seed}, \code{output} and \code{feature_names}. Row and column numbers start at 0, as in the answer.}
}
\description{Core runs each recipe on each dataset, ranks the models together and gives the final model of a row. A recipe whose operator fails in cross-validation is in \code{failed}, and the others go on.}
\details{A row has the scores, \code{params} (the parameters of its model, as written), \code{best_params} (those that the search of its fold chose), and \code{y_true}, \code{y_pred} and \code{y_proba} by sample. \code{rank_notice} says when the scores of a ranking have no common scale, as errors on several datasets: \code{group_by = "dataset"} ranks inside each one. The test scores take no part in \code{"best"}. A run refits its best pipeline, and several with \code{refit = list(top_k = 3)} in the recipe.}
\value{\code{nirs4all_run_pipelines()} gives \code{run_ids}, \code{failed}, whose places \code{pipeline} and \code{dataset} start at 0, and \code{warnings}. \code{nirs4all_pipeline_model()} gives a model for \code{\link{nirs4all_pipeline_predict}}. \code{nirs4all_pipeline_explain()} gives a \code{nirs4all.explanation.v1} record with SHAP values.}
