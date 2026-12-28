\name{nirs4all_diagnostics}
\alias{nirs4all_diagnostics}
\title{Score arrays or validation folds}
\usage{nirs4all_diagnostics(task, ...)}
\arguments{
\item{task}{\code{"regression"} or \code{"classification"}, as in a run.}
\item{...}{The arrays \code{truth} and \code{predicted}, or \code{folds} and a \code{metric}.}
}
\value{Named scores, or the pooled score and the mean of the fold scores.}
\description{For probabilities give \code{prediction_kind = "probabilities"} and \code{class_labels} in column order.}
\examples{
\dontrun{
nirs4all_diagnostics("regression", truth = c(1, 2), predicted = c(2, 3))
}
}
