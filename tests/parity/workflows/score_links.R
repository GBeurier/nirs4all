args <- commandArgs(trailingOnly = TRUE)
experiment <- nirs4all::nirs4all_open_workspace_experiment(args[1], args[2], expected_revision = as.numeric(args[3]))
cat(attr(experiment, "native_json", exact = TRUE))
