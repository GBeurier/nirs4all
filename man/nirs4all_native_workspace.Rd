\name{nirs4all_native_workspace}
\alias{nirs4all_native_workspace}
\alias{nirs4all_native_workspace_capabilities}
\title{Access an append-only Core project without Python}
\usage{
nirs4all_native_workspace_capabilities(
  cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))

nirs4all_native_workspace(path, operation, fields = list(), read_only = FALSE,
  methods_library = NULL,
  cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
}
\arguments{
  \item{path}{Local project directory. Creation requires a new path.}
  \item{operation}{An operation name from
    \code{names(nirs4all_native_workspace_capabilities()$operations)}.}
  \item{fields}{Named list of operation fields. Use \code{expected_revision}
    to require the revision returned by a previous call. Omit it for
    \code{create} and \code{copy_sdk_v5}. On \code{revision_conflict},
    inspect the new revision before deciding whether to retry.
    Use \code{append_prediction} with \code{prediction_id} and a
    \code{prediction} list containing \code{schema_version = 1L} and
    \code{points} as a list of rows. Optional \code{sample_labels} and
    \code{target_names} are ordered lists of unique text labels.
    \code{read_prediction} takes the same identifier and returns the
    points and any intervals derived from the declared calibration.
    For append supply
    \code{run_id}, \code{recipe_id} and \code{artifact}, the path to a
    \code{nirs4all_native_multimodal_export} file. For backup supply
    \code{destination}, a new directory outside the project. For
    \code{import_experiment} set \code{artifact} to a closed experiment
    directory. For \code{export_run} supply the \code{run_id} and a new
    file (multimodal) or directory (experiment) as \code{destination}.
    If the run has both a results-only and a model-bearing experiment,
    set \code{experiment_sha256} to the chosen \code{sha256} from
    \code{runs} or \code{experiment_variants} in the list result. Check
    \code{model_retained} before sharing the export. Use
    \code{export_state} with an \code{artifact_id} and a new file as
    \code{destination} to extract opaque host bytes without decoding.
    For \code{copy_sdk_v5} stop all writers first. Supply \code{source},
    a trusted local SDK Store v5 directory, and \code{project_id}.
    Use a new project path. For \code{restore_sdk_v5} supply a new
    \code{destination} for the original store. Use \code{verify_sdk_v5}
    with the restored directory as \code{source} before resuming writes.
    This verifies the checkpointed database and sidecar digests. The SDK
    checks individual prediction arrays. Keep all copies private.
    Source statuses appear under \code{sdk_attempts} in the list result.
    Core never loads Python refits or updates the source.}
  \item{read_only}{Refuse catalog changes. Operations such as \code{backup}
    and \code{restore_sdk_v5} can still write a new destination.}
  \item{methods_library}{Local Methods library for explicit prediction.}
  \item{cli}{Core executable providing the native workspace v1 command.
    Discovery requires its \code{workspace-capabilities} command.}
}
\description{Discover operations supported by the installed Core executable
without opening a project, or read or update a native project. This API is separate from
the SDK workspace snapshot reader. Use lists for JSON arrays, including
singleton arrays. Inspection does not execute controllers.}
\value{Discovery returns a \code{nirs4all.native-workspace-capabilities.v1}
list with the \code{request_schema} and a named \code{operations} list.
Each operation's \code{read_only} flag indicates whether it is available
with \code{read_only = TRUE}. Workspace calls return a list with workspace
and project identifiers, revision and result.
The \code{native_json} attribute preserves the original response.}
\seealso{\code{\link{nirs4all_open_workspace}} for SDK sessions,
\code{\link{nirs4all_restore_runtimes}} for retained runtime requirements.}
\examples{
\dontrun{
capabilities <- nirs4all_native_workspace_capabilities()
names(capabilities$operations)
local({
  path <- tempfile()
  backup <- tempfile()
  on.exit(unlink(c(path, backup), recursive = TRUE))
  project <- nirs4all_native_workspace(path, "create", list(project_id = "fruit"))
  nirs4all_native_workspace(path, "backup",
    list(destination = backup, expected_revision = project$revision),
    read_only = TRUE)
  view <- nirs4all_native_workspace(backup, "list", read_only = TRUE)
  stopifnot(identical(project$workspace_id, view$workspace_id),
            identical(project$revision, view$revision))
})
}
}
