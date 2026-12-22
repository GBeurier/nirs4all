args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 2L) {
    valid <- nirs4all::nirs4all_open_experiment(args[1])
    stopifnot(length(valid$predictions) == 17L)
    nirs4all::nirs4all_open_experiment(args[2])
    quit(status = 0L)
}
experiment <- nirs4all::nirs4all_open_workspace_experiment(args[1], args[2], expected_revision = as.numeric(args[3]))
cat(attr(experiment, "native_json", exact = TRUE))
