\name{nirs4all_expand_template}
\alias{nirs4all_expand_template}
\title{Expand an ordered DAG-ML template through the R SDK}
\usage{
nirs4all_expand_template(
  request, start = 0L, stop = NULL,
  cli = Sys.getenv("NIRS4ALL_DAGML_CLI", "dag-ml-cli")
)
}
\arguments{
\item{request}{One UTF-8 JSON string with \code{profile} equal to
\code{"ordered-python-v1"}, an ordered \code{template}, a non-negative integer
or null \code{seed}, and a non-negative integer \code{entropy}.}
\item{start}{Zero-based inclusive start ordinal.}
\item{stop}{Exclusive stop ordinal, or \code{NULL} for the end of the expansion.}
\item{cli}{Path to DAG-ML 0.13's \code{dag-ml-cli} with
\code{expand-template} support, or a command available on \code{PATH}.}
}
\description{Delegate ordered template expansion to the DAG-ML R binding.}
\details{The request and result remain JSON strings to preserve object
member order and exact numeric literals. For \code{start} and \code{stop}
use non-negative whole numbers up to \eqn{2^{53}-1}, or unsigned decimal
strings without leading zeros. Requires \pkg{dagml} with ordered template
support.}
\value{One UTF-8 JSON string with the native page, including its absolute
variant indices and choice traces.}
\seealso{\code{dagml::dagml_expand_template()}}
