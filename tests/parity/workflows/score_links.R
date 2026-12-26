args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 2L) {
    valid <- nirs4all::nirs4all_open_experiment(args[1])
    stopifnot(length(valid$predictions) == 17L)
    nirs4all::nirs4all_open_experiment(args[2])
    quit(status = 0L)
}
# The exact text of the answer.
cat(nirs4all::nirs4all_native_json(nirs4all::nirs4all_command("workspace", list(workspace = args[1]), list(
    schema = "nirs4all.native-workspace.v1", read_only = TRUE, expected_revision = as.numeric(args[3]),
    operation = list(name = "query", run_id = args[2])))))
