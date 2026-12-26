\name{nirs4all_run_pipeline}
\alias{nirs4all_run_pipeline}
\alias{nirs4all_pipeline_predict}
\alias{nirs4all_pipeline_export}
\alias{nirs4all_pipeline_load}
\alias{nirs4all_pipeline_retrain}
\alias{nirs4all_run_procedure_charts}
\alias{nirs4all_run_numerical_procedure}
\alias{nirs4all_role_operation}
\alias{nirs4all_stack_export_affine}
\title{Catalog native pipeline workflows}
\description{Transport a finite catalog-native recipe to Core and DAG for cross-validation, selection, full refit and prediction from captured native state.}
\usage{
nirs4all_run_pipeline(dataset, pipeline, source_id = NULL,
 methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
 run_id = paste0("run:r:pipeline:", basename(tempfile())),
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
 operands = NULL, prediction_names = NULL, folds = NULL, aggregate = NULL,
 search_checkpoint = NULL, n_jobs = NULL, checkpoint = NULL, workspace = NULL)
nirs4all_run_procedure_charts(X, sample_ids, operation = NULL, axis = NULL,
 recipe = NULL, training_envelope = NULL, bindings = list(),
 package_id = paste0("package:r:", basename(tempfile())),
 methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
 methods_library_sha256 = Sys.getenv("N4M_EXPECTED_LIBRARY_SHA256"),
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
nirs4all_run_numerical_procedure(request,
 methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
nirs4all_role_operation(request, operation = c("fit", "apply", "select"),
 methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
nirs4all_stack_export_affine(object, methods_library = NULL, cli = object$cli)
nirs4all_pipeline_predict(object, X = NULL, sample_ids = NULL,
 methods_library = NULL,
 cli = object$cli, metadata = NULL, dataset = NULL)
nirs4all_pipeline_export(object, path)
nirs4all_pipeline_load(path,
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
 methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")))
nirs4all_pipeline_retrain(object, dataset,
 methods_library = NULL,
 run_id = paste0("run:r:retrain:", basename(tempfile())), cli = object$cli,
 operands = NULL)
}
\arguments{
\item{dataset}{A public dataset record or dataset object. In a prediction, the new rows with their sources, sample names and metadata, without \code{X}: a model that reads several sources or several scans of a sample needs it.}
\item{pipeline}{A named list of steps and candidates, a stack specification with bases, or exact JSON. Steps carry method_id, role, params, fit_inputs and applicable execution policies. Use lists for singleton arrays and exact JSON for integers outside the safe range of R doubles.}
\item{operands}{Core metadata, feature or domain tables keyed by identity. Supply fresh operands when retraining.}
\item{prediction_names}{Optional names of output columns, in output order.}
\item{folds}{Optional list of folds, each a list with \code{fold_id}, \code{train_sample_ids} and \code{validation_sample_ids}. A row may be validated several times or never: its out-of-fold value is the mean over its visits. A row that no fold names is not used, and a warning in the outcome counts these rows. Do not declare \code{fold_ids} in the dataset as well.}
\item{aggregate}{Scores by sample beside the scores by row, for a recipe in the DAG-ML DSL and repeated measurements: a list with \code{column}, the metadata column that names the sample of each row, \code{method} (\code{"mean"}, \code{"median"} or \code{"vote"}) and \code{exclude_outliers}. The choice of the model does not read them.}
\item{search_checkpoint}{File that keeps the finished trials of \code{tuning}. A run that finds this file continues its search.}
\item{n_jobs}{Number of workers of the cross-validation, and -1 for one per processor. The scores do not depend on it.}
\item{checkpoint}{File that keeps the finished folds: the same call goes on after a stop. A search also needs \code{search_checkpoint}.}
\item{workspace}{Folder of a workspace, created when it is absent, that keeps the run, also a failed one.}
\item{operation}{A typed procedure request with optional targets, paired or independent inputs and recorded draws. For a role request, choose fit, apply or select.}
\item{axis}{Optional spectral coordinates in column order.}
\item{recipe,training_envelope}{Paths to a chart recipe and training envelope when no single operation is supplied.}
\item{bindings}{Named chart inputs for targets, paired data, references and operators.}
\item{package_id}{Identity of the procedure package.}
\item{methods_library_sha256}{Expected SHA-256 digest of the Methods image.}
\item{request}{Named list or exact JSON for a numerical procedure or a single authorized view. Role fitting takes a recipe, sample_ids, x and the required responses and inputs. Role application takes fitted and optionally x. Select returns Core's zero-based selected_indices.}
\item{source_id}{Name of the source to read. Without it, a recipe in the DAG-ML DSL reads every source of the dataset. The other recipes read one source, and need its name when the dataset has several.}
\item{methods_library}{Path to the native Methods shared library. Prediction and retraining inherit the object runtime when NULL; an explicit path overrides it. Runtime paths are not serialized into model exports.}
\item{run_id}{Fresh campaign identity.}
\item{cli}{Core native CLI executable.}
\item{object}{A native pipeline returned by run or load. Prediction, export and retraining also take the model of \code{\link{nirs4all_transfer}}.}
\item{X}{Numeric sample-by-feature matrix.}
\item{sample_ids}{Unique sample identities in matrix row order, as strings or integers; an integer of 2^53 or more must be a string. Row names of \code{X} that name other rows are refused.}
\item{metadata}{Columns of the prediction rows, for a recipe with a branch by metadata: a data frame or a named list, with one text, number or logical value for each row in each column. Factors are read as text. A column that the recipe does not use is not read.}
\item{path}{File of the model: \code{.n4a}, which every language reads, or \code{.json} for the native JSON record. \code{nirs4all_pipeline_export()} gives the written path: a name without a suffix gets \code{.n4a}. It refuses to replace a \code{.n4a} file.}
}
\details{The transport is nirs4all.native-pipeline.v1 JSON containing a native Package V2. Package fingerprints retain exact native JSON bytes. Its field \code{states} has each fitted state once, in base64. Numerical fitting and cold prediction execute in native Methods and DAG. Dependent origins and groups require declared leakage-safe folds. This API does not promise arbitrary Python model portability.}
\value{A native pipeline, whose \code{run} has the warnings, the notices, the seeds, the searches and, in \code{operators}, the library and the version that ran each step of another language or package, for deployable models or typed result blocks for terminal operations. Prediction returns replay outputs. Export invisibly returns its path. Affine export returns raw N4MM bytes for eligible scalar stacks. Procedure and role operations return owner records with the exact JSON in the native_json attribute.}
\seealso{\code{\link{nirs4all_pipeline_results}}, \code{\link{nirs4all_calibrate_pipeline}}, \code{\link{nirs4all_transfer}}}
