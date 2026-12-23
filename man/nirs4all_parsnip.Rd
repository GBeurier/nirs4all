\name{nirs4all_parsnip}
\alias{nirs4all_parsnip}
\title{Optional parsnip regression controller}
\usage{
nirs4all_parsnip(spec, seed = 1L)
}
\arguments{
\item{spec}{A \code{parsnip} regression \code{model_spec} with an engine selected.}
\item{seed}{Non-negative integer. Every fit and prediction starts R's random generator from this seed, whatever the state of your session, which is given back afterwards. The controller keeps it for retraining.}
}
\description{
Accepts a fully specified \code{parsnip} model specification. The model is fitted
separately within every nirs4all training scope; preprocessing is not fitted
on validation or prediction samples. Only one-column numeric regression
predictions are supported.
}
