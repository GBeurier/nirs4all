\name{nirs4all_calibrate_pipeline}
\alias{nirs4all_calibrate_pipeline}
\alias{nirs4all_predict_intervals}
\alias{nirs4all_pipeline_robustness}
\alias{nirs4all_change_spectra}
\alias{nirs4all_robustness_report}
\title{Intervals and robustness of the model of a recipe}
\usage{
nirs4all_calibrate_pipeline(model, data, coverages = 0.9, multi_target_policy = "marginal",
 small_sample_policy = "error", unit = NULL, group_by = NULL, partition = NULL,
 training_unit_ids = NULL, archive = NULL, methods_library = NULL, cli = NULL)
nirs4all_predict_intervals(model, data, calibration = NULL, partition = NULL,
 methods_library = NULL, cli = NULL)
nirs4all_pipeline_robustness(model, data, scenarios, mode = "clean_frozen", partition = NULL,
 slice_by = NULL, calibration = NULL, training = NULL, sources = NULL, training_ids = NULL,
 operands = NULL, methods_library = NULL, cli = NULL)
nirs4all_change_spectra(datasets, scenario, sources = NULL,
 methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
nirs4all_robustness_report(data, reference, scenarios, mode = "clean_frozen", partition = NULL,
 slice_by = NULL, calibration = NULL, training_ids = NULL,
 methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
}
\arguments{
\item{model}{Result of \code{\link{nirs4all_run_pipeline}}, or path of its \code{.n4a} file.}
\item{data}{Labelled dataset that the model never saw. \code{nirs4all_predict_intervals()} also takes rows without a target.}
\item{coverages, multi_target_policy, small_sample_policy}{See \code{\link{nirs4all_calibrate_predictions}}.}
\item{unit, group_by, slice_by}{Metadata columns: the larger independent unit of each row, the groups with their own intervals, and the parts of the data with their own errors.}
\item{partition}{Partition of the rows to read, such as \code{"test"}. Every row without it.}
\item{training_ids, training_unit_ids}{Samples and units that trained the model, when the model does not name them.}
\item{archive}{New \code{.n4a} file that holds the model and its calibration, when \code{model} is a file.}
\item{calibration}{Untouched result of \code{nirs4all_calibrate_pipeline()}. For the robustness, also a list with \code{dataset} and the options of \code{nirs4all_calibrate_pipeline()}. A \code{.n4a} file that holds its calibration does not need it.}
\item{scenarios, scenario}{Changes of the spectra: lists with \code{kind} (\code{"spectral_noise"}, \code{"spectral_offset"}, \code{"spectral_slope"}, \code{"spectral_scale"} or \code{"spectral_shift"}), \code{severity} and \code{seed}, or with \code{operator}, an augmentation of Methods. For \code{nirs4all_robustness_report()}, each one is a list as \code{reference}.}
\item{mode}{\code{"clean_frozen"} keeps the model and the calibration, \code{"matched_recalibration"} calibrates again on the changed spectra, \code{"structural_refit"} also fits the recipe again on \code{training}.}
\item{training}{Dataset of the training, for \code{"structural_refit"}.}
\item{sources}{Names of the sources to change. Every one without it.}
\item{operands}{See \code{\link{nirs4all_run_pipeline}}.}
\item{datasets}{Datasets of one scenario. Give them together: each row then has its own draw.}
\item{reference}{List with \code{scenario}, \code{points} and \code{calibration}. The two last ones are lists with \code{sample_ids} and \code{values}, the predictions of a model outside a recipe, and \code{classes} for the probabilities of a classifier.}
\item{methods_library, cli}{See \code{\link{nirs4all_run_pipeline}}. The model gives them when they are \code{NULL}.}
}
\description{Core predicts the rows, changes the spectra, calibrates and measures the errors.}
\value{The calibration, the intervals or class sets with their coverage when \code{data} has targets, the robustness report, or the records of the changed datasets.}
