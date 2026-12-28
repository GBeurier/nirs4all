#' Score arrays or validation folds
#' @param request A list with `task` and the arrays `truth` and `predicted`, or `folds` and a `metric`.
#'   For probabilities give `prediction_kind = "probabilities"` and `class_labels` in column order.
#' @return Named scores, or the pooled score and the mean of the fold scores.
#' @export
nirs4all_diagnostics <- function(request) {
  answer <- .nirs4all_call("diagnostics", list(methods_library = .nirs4all_library()), request)
  .nirs4all_param_numbers(answer)
}
