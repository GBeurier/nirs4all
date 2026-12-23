\name{nirs4all_controller}
\alias{nirs4all_controller}
\alias{nirs4all_pls}
\alias{nirs4all_lm}
\alias{nirs4all_ranger}
\alias{nirs4all_ranger_classifier}
\alias{nirs4all_glmnet}
\title{Define learner controllers}
\description{Provides an n4m PLS controller, base-R linear-model controller, optional ranger classification and regression controllers, a glmnet regression controller, and a custom-controller constructor. Only the n4m fitted model has a cross-language N4MM representation.}
\usage{
nirs4all_controller(fit, predict, name, task = "regression", predict_proba = NULL,
                    allow_missing = FALSE, allow_infinite = FALSE,
                    multi_output = FALSE, seed = 1L)
nirs4all_pls(n_components = 2L, algo = "pls_simpls",
             center_x = TRUE, scale_x = TRUE,
             center_y = TRUE, scale_y = TRUE)
nirs4all_lm()
nirs4all_ranger(num.trees = 500L, seed = 1L, ...)
nirs4all_ranger_classifier(num.trees = 500L, seed = 1L, ...)
nirs4all_glmnet(lambda, alpha = 1, standardize = TRUE)
}
\arguments{
\item{fit}{Function of transformed X and y returning fitted state.}
\item{predict}{Function of fitted state and transformed X returning numeric predictions.}
\item{name}{Non-empty controller label.}
\item{task}{Regression or classification task kind.}
\item{predict_proba}{Optional function of fitted state and transformed X returning a class probability matrix.}
\item{allow_missing}{Whether the controller accepts \code{NA} and \code{NaN}
feature values in a local pipeline without preprocessing or augmentation.
The controller receives the original missing values.}
\item{allow_infinite}{Whether the controller accepts original \code{Inf} and
\code{-Inf} feature values in a local pipeline without preprocessing or
augmentation. Set \code{allow_missing} separately to accept \code{NA} and
\code{NaN}. Target and prediction validation still applies.}
\item{multi_output}{Whether a custom regression controller accepts a numeric
samples-by-responses matrix and returns one prediction column per response in
fitted order. Use this with local fit and predict, without augmentation.
\code{allow_missing}, \code{allow_infinite} and \code{multi_output} apply to
the local path only: \code{\link{nirs4all_dag_cv_refit_predict}()} refuses
controllers that set them.}
\item{n_components}{Positive PLS component count.}
\item{algo}{n4m PLS solver name.}
\item{center_x,scale_x,center_y,scale_y}{Native n4m centering and scaling flags.}
\item{num.trees}{Positive forest size.}
\item{seed}{Non-negative integer. Every fit and prediction starts R's random generator from this seed, whatever the state of your session, which is given back afterwards. The controller keeps it for retraining.}
\item{...}{Additional ranger arguments, excluding reserved fit arguments. Unnamed values fill the other arguments of ranger in order, \code{mtry} first; names are clearer.}
\item{lambda}{Positive glmnet regularization strength.}
\item{alpha}{Elastic-net mixing value from zero (ridge) to one (lasso).}
\item{standardize}{Whether glmnet standardizes features internally.}
}
\value{A learner controller accepted by \code{nirs4all_pipeline}.}
