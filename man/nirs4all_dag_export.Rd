\name{nirs4all_dag_export}
\alias{nirs4all_dag_export}
\alias{nirs4all_dag_inspect}
\alias{nirs4all_dag_import}
\title{Transfer a packaged mlr3 regression refit between trusted R sessions}
\description{
Use the Core V1 container to carry an R prediction state. Core verifies
the archive and transports opaque files. The R adapter owns the replay
declaration and fitted objects.
}
\usage{
nirs4all_dag_export(outcome, path,
    core_cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))

nirs4all_dag_inspect(path,
    core_cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))

nirs4all_dag_import(path, expected_sha256, workdir,
    core_cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
}
\arguments{
\item{outcome}{A result of \code{\link{nirs4all_dag_cv_refit_predict}}
with one selected packaged \code{mlr3} regression learner, its worker
declaration and all RDS refit files, or a previous import.}
\item{path}{New archive path for export, existing archive for inspection or import.}
\item{expected_sha256}{Required lowercase SHA-256 from a trusted source.
A digest supplied by an unknown sender cannot establish trust.}
\item{workdir}{New directory to retain the extracted files for prediction.}
\item{core_cli}{Path to the Core 0.11 archive executable.}
}
\details{
The worker records the R version, platform, learner class and prediction method namespaces,
declared learner packages, R6, mlr3, n4m and nirs4all versions at refit.
Older fits without this declaration cannot be exported with this profile.
The archive contains refit files and their declaration. It omits the
campaign, training request and validation reports. Individual models may
retain training data. Treat the archive as private.

Inspection reads JSON without loading learner code or deserializing RDS.
Import checks versions and restores the prediction files. It does not install
dependencies. Package versions alone cannot verify package bytes or
transitive system dependencies. Use a trusted installation and trusted
models. Calling \code{\link{nirs4all_dag_predict}} loads the R objects and
runs the learner's prediction code. No fitting takes place during replay.
Other clients can inspect the Core container. They need a compatible R
host for this model.
}
\value{
Export returns the Core exchange result with \code{report$archive_sha256}.
Inspection returns the R declaration, including the selected variant,
requirements and refit identities. Import returns a prediction outcome
for \code{\link{nirs4all_dag_predict}}. It contains no training scores.
}
\seealso{\code{\link{nirs4all_mlr3}}, \code{\link{nirs4all_n4a_inspect}}}
