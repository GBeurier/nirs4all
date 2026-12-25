\name{nirs4all_n4m_method}
\alias{nirs4all_n4m_method}
\title{Native n4m linear-method controller}
\usage{
nirs4all_n4m_method(method, n_components = 2L, params = list())
}
\arguments{
\item{method}{Native regression method from
\code{n4m::n4m_affine_supported_methods()}.}
\item{n_components}{Positive component count; ignored by ridge's solver.}
\item{params}{Named method-specific parameter list. N-PLS requires
positive \code{mode_j} and \code{mode_k} whose product equals the fitted feature
width; MB-PLS requires positive integer \code{block_sizes} summing to the
fitted feature width; boosting \code{learning_rate} must be in \code{(0, 1]}.
DI-PLS requires a finite numeric \code{X_target} matrix in the same feature
space the learner receives, with an optional non-negative \code{di_lambda}.
Target-domain spectra are used at fit time; using evaluation spectra is
transductive and must be intentional. Group-sparse PLS requires
\code{group_assignment}: one non-negative integer ID per transformed feature;
optional names must match transformed feature names in order. The model accepts
\code{keep_groups}, \code{mode}, \code{scale}, \code{max_iter}, and \code{tol}.
Continuum regression requires an explicit \code{alpha}. \code{ridge_pls} and
\code{sparse_simpls} divide each feature by its standard deviation, unless
\code{scale_x = FALSE}.}
}
\description{
Fits a Methods affine regressor through \code{n4m::n4m_affine_fit()}.
Methods supplies the fitted predictor used for held-out prediction and N4MM
export. The N4MM bytes capture the affine prediction function.
DI-PLS is local to this R API because its target-domain matrix is supplied as
model data, not encoded in the portable recipe vocabulary.
Group-sparse PLS uses the Methods group-PLS fit.
}
