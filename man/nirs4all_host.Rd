\name{nirs4all_host}
\alias{nirs4all_host}
\title{Run R operators for a pipeline of any language}
\usage{
nirs4all_host()
}
\value{
Nothing. The function ends with its standard input.
}
\description{
Core starts this function in an R process when a recipe names an operator
\code{r:package::name}, and you do not call it yourself. From R, this process uses
your R and your libraries. From another language, set the variable
\code{NIRS4ALL_HOST_R} to the path of the \code{Rscript} to use.
}
\details{
These functions can be the model of a recipe, with their own parameters:
\code{mixOmics::pls}, \code{mixOmics::spls}, \code{mixOmics::plsda}, \code{mixOmics::splsda},
\code{pls::plsr}, \code{pls::pcr}, \code{stats::lm}, \code{glmnet::glmnet} with one \code{lambda}, and
\code{ranger::ranger}. So can each exported function of a package that returns a
\code{\link{nirs4all_controller}()}.
}
