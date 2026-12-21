\name{nirs4all_prepare_mixed_role}
\alias{nirs4all_prepare_mixed_role}
\title{Prepare a numeric Methods role for a trusted mixed-language DAG host}
\usage{
nirs4all_prepare_mixed_role(payload, workdir, phase)
}
\arguments{
\item{payload}{Named list or a JSON connection supporting binary reads,
such as \code{file("stdin")}, with the fields below.}
\item{workdir}{Private local parent directory. Its \code{role} subdirectory
must be new or empty. Use a separate directory for each invocation.}
\item{phase}{Exactly \code{"training"} or \code{"replay"}.}
}
\description{
Prepare one materialized numeric source for the installed POSIX
\code{\link{nirs4all_dag_role_adapter}}. The trusted caller supplies both
the current signed controller manifest and an independently approved one.
}
\details{
Supply \code{signed} from the DAG request, \code{trusted} from the host's
approved installation, and \code{operators} keyed by node ID from the
compiled graph. The adapter compares the manifests and looks up the
Methods operators. The host must verify the plan and signatures through
DAG-ML. Never use a package's own manifest as its approval.

Supply a single \code{source_id}, unique string \code{sample_ids},
a finite numeric matrix \code{x} in sample order (an array of rows in JSON),
one distinct finite \code{wavelengths} value per column, and ordered
\code{target_names}. The host must preserve axis units. Columns retain
their original order and use \code{sprintf("wavelength:\%.17g", wavelengths)}
as feature names. The adapter adds the DAG input port prefix.
Replaying a model with a changed axis or a private model with positional
feature names fails the feature-order check. Prepare a new fit with the
same axis convention for training and replay.

For training include \code{targets} with \code{sample_ids} covering the
same samples in any order and finite \code{values} in that order. Use a
vector for one response or a matrix with one column per target. The DAG
selects training and evaluation rows by ID. For replay omit \code{targets}
entirely. Only training enables fitting.

For point regression replay on little-endian Linux, the host may send
\code{x_lease} (one opaque \code{sealed_memfd_v1} descriptor string from
Core) in place of \code{x}. Preserve the inherited file descriptor through
preparation, worker launch and Core invocation. All participants must be
approved to read the entire prediction cohort. Supply a complete dense
float64 signal with wavelengths in nm. The worker checks the source ID,
ordered physical sample IDs and wavelength axis. Core verifies the sealed
buffer and passes it directly to Methods. A prediction request must name
each sample exactly once. Only the predictions are reordered. The lease
cannot be used for fitting or for combining a direct view with prediction
inputs. A downstream meta-model reads only incoming predictions.

An installed host can pass a JSON request over standard input to
\code{Rscript --vanilla} using the expression below and two trailing
arguments, the private parent directory and the phase. The generated
launcher uses this R installation and library order. Preparation uses the
installed \code{n4m} manifest. At dispatch, supply the worker with the
Core executable via \code{NIRS4ALL_CORE_CLI} or \code{PATH} and, for
dynamic builds, the Methods shared library via \code{N4M_LIBRARY_PATH}.
Only run locally generated launchers and configurations.
}
\value{The adapter descriptor with \code{adapter}, \code{manifest},
\code{workdir} and \code{audit_path}. The executable path is absolute.}
\seealso{\code{\link{nirs4all_prepare_r_runtime}},
\code{\link{nirs4all_bind_training_runtimes}}}
\examples{
\dontrun{
args <- commandArgs(trailingOnly = TRUE)
cat(nirs4all::nirs4all_prepare_mixed_role(file("stdin"), args[[1L]], args[[2L]])$adapter)
}
}
