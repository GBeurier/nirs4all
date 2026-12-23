\name{nirs4all_mlr3_classifier}
\alias{nirs4all_mlr3_classifier}
\title{Optional mlr3 classification learner controller}
\usage{
nirs4all_mlr3_classifier(learner, seed = 1L)
}
\arguments{
\item{learner}{An untrained \code{mlr3} \code{LearnerClassif} instance supporting probability prediction.}
\item{seed}{Non-negative integer. Every fit and prediction starts R's random generator from this seed, whatever the state of your session, which is given back afterwards. The controller keeps it for retraining.}
}
\description{
Clones the supplied learner for each fit and obtains class probabilities.
DAG-ML, not mlr3, owns the CV/OOF/refit phases. The fitted learner remains
an R-specific artifact.
}
