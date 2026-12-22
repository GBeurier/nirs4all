\name{nirs4all_workspace}
\alias{nirs4all_open_workspace}
\alias{nirs4all_workspace_runs}
\alias{nirs4all_workspace_score_summaries}
\alias{nirs4all_workspace_record}
\alias{nirs4all_workspace_records}
\alias{nirs4all_workspace_predictions}
\alias{nirs4all_workspace_session}
\alias{nirs4all_workspace_predict}
\alias{nirs4all_workspace_export}
\alias{nirs4all_import_workspace}
\alias{nirs4all_workspace_close}
\title{Native sessions in a Core workspace}
\description{Open, query, export and import a Core workspace with the native
archive CLI. Sessions use the retained native fitted model to predict.}
\usage{
nirs4all_open_workspace(directory,
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
nirs4all_workspace_runs(object)
nirs4all_workspace_score_summaries(object, run_id)
nirs4all_workspace_record(object, profile, record_id)
nirs4all_workspace_records(object, profile, offset = 0L, limit = NULL)
nirs4all_workspace_predictions(object, run_id)
nirs4all_workspace_session(object, run_id)
nirs4all_workspace_predict(session, X, sample_ids)
nirs4all_workspace_export(object, destination)
nirs4all_import_workspace(archive, destination,
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
nirs4all_workspace_close(object)
}
\arguments{
\item{directory}{Native Core workspace directory.}
\item{cli}{Path or command name of the Core archive CLI.}
\item{object}{Open workspace or, for close, a workspace session.}
\item{run_id}{Native \code{run_id} returned by \code{nirs4all_workspace_runs()}.}
\item{profile}{Exact host record profile.}
\item{record_id}{Record identifier within the profile.}
\item{offset}{Zero-based offset into the profile's records.}
\item{limit}{Maximum number of records to return. \code{NULL} returns all remaining records.}
\item{session}{Open native workspace session.}
\item{X}{Complete numeric predictor matrix in the retained model's feature order.}
\item{sample_ids}{Unique sample identifiers in matrix row order, as strings or integers; an integer of 2^53 or more must be a string.}
\item{destination}{New output archive or workspace path. Existing paths are refused.}
\item{archive}{A Core workspace archive with extension \code{.n4w}.}
}
\value{Open and import return closeable workspace environments. Session returns
a closeable session environment. Runs and predictions return native Core run
records and unmodified prediction blocks. Predict returns the prediction
matrix, its shape, sample identities and model metadata supplied by Core.
Export returns the destination archive path. Close invisibly returns NULL.}
\section{Linked score summaries}{
\code{nirs4all_workspace_score_summaries()} returns Core's score-summary
entries for a run with explicit score links. Each entry contains
\code{variant_id}, \code{producer_node}, \code{producer_port} (which can be
\code{NULL}), \code{metric}, \code{task_type}, \code{cv_basis},
\code{cv_fold_count}, \code{cv_scores}, and \code{final_scores}.
Core supplies the CV basis and all scores. Runs without score links are refused.
}
\section{Host records}{
\code{nirs4all_workspace_record()} returns a Core-verified record or \code{NULL}
if the key is absent. \code{nirs4all_workspace_records()} returns a list in
descending revision order, which can be empty. Each record includes its
original UTF-8 \code{payload_json} string. The profile owner interprets
and validates the fields in that payload.
}
\details{Opening verifies retained workspace objects and pins the workspace
identity and catalog revision. Later operations refuse a replaced workspace
or a stale revision. Reopen to read a later revision. Prediction requires
\code{N4M_LIBRARY_PATH} to point to a compatible Methods library. Closing a
workspace also closes its child sessions.}
\seealso{\code{\link{nirs4all_native_workspace}} for direct Core workspace operations.}
