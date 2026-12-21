\name{nirs4all_recipes_normalize}
\alias{nirs4all_recipes_normalize}
\title{Normalize named predictors with recipes}
\usage{
nirs4all_recipes_normalize(predictors)
}
\arguments{
  \item{predictors}{Non-empty character vector of unique predictor names,
  in the same order as the input matrix columns.}
}
\value{A composable nirs4all preprocessing step.}
\description{
The \pkg{recipes} package estimates column means and sample standard
deviations on training rows. Prediction applies the fitted normalization.
}
\details{
Supply the complete predictor schema. Extra, missing or reordered columns
are refused. This constructor accepts names and supports the built-in
\code{step_normalize} operation only. User-defined recipes, roles and
selectors are unsupported. The \pkg{recipes} package is needed at fit and
prediction time.

In a DAG campaign, use \code{split_steps = FALSE}. A packaged \pkg{mlr3}
regression refit can carry the recipe's fitted state in a trusted R replay
archive. Use \code{nirs4all_dag_inspect()} to view the recorded package
requirements before importing the archive.
}
