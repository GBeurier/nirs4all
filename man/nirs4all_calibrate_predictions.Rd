\name{nirs4all_calibrate_predictions}
\alias{nirs4all_calibrate_predictions}
\alias{nirs4all_apply_calibration}
\title{Conformal intervals and class sets from the predictions of any model}
\usage{
nirs4all_calibrate_predictions(y_true, y_pred, sample_ids, coverages = 0.9,
    multi_target_policy = "marginal", small_sample_policy = "error", unit = NULL, unit_ids = NULL,
    group_by = names(groups), groups = NULL, classes = NULL, origin_ids = NULL, augmented = NULL,
    training_ids = NULL, training_unit_ids = NULL, model = NULL, archive = NULL,
    cli = Sys.getenv("NIRS4ALL_CORE_CLI"))

nirs4all_apply_calibration(calibration, y_pred, sample_ids, y_true = NULL, unit_ids = NULL,
    groups = NULL, origin_ids = NULL, cli = Sys.getenv("NIRS4ALL_CORE_CLI"))
}
\arguments{
  \item{y_true}{Measured values, one column per target, or the observed class of each row.}
  \item{y_pred}{Predictions of the model on rows that it never saw: one column per target, or one probability per class.}
  \item{sample_ids}{Sample of each row. Repeated scans of one sample repeat its ID and give one score.}
  \item{coverages}{Requested coverage probabilities.}
  \item{multi_target_policy}{\code{"marginal"} for one interval per target, or \code{"joint_max"} for all targets together.}
  \item{small_sample_policy}{\code{"error"} refuses a coverage that needs more units, \code{"unbounded"} gives infinite intervals.}
  \item{unit}{Name of a larger independent unit, such as \code{"plot"}.}
  \item{unit_ids}{Unit of each row. A unit holds whole samples.}
  \item{group_by}{Columns of \code{groups} whose values have their own intervals.}
  \item{groups}{Data frame or named list with one entry per row.}
  \item{classes}{Class of each column of \code{y_pred}, for a classifier.}
  \item{origin_ids}{Sample from which each row was made, when it has another ID.}
  \item{augmented}{Rows that are augmented copies. They are refused.}
  \item{training_ids, training_unit_ids}{Samples and units that trained the model. Calibration rows among them give a warning, and the guarantee becomes \code{"invalidated"}.}
  \item{model}{Archive \code{.n4a} of the model, to keep the calibration with it.}
  \item{archive}{New \code{.n4a} that holds the model and its calibration.}
  \item{calibration}{Untouched result of \code{nirs4all_calibrate_predictions()}, or the path of the \code{.n4a} that holds it.}
  \item{cli}{Core archive executable.}
}
\description{Split conformal calibration computed by nirs4all Core. With a coverage of 0.9, every row of 90 \% of the new units is covered, when these units are exchangeable with the calibration units.}
\value{The calibration, or a list with the intervals or class sets of each coverage and their observed coverage when \code{y_true} is given.}
\seealso{\code{\link{nirs4all_calibrate}}}
