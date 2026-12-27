suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
# The whole receipt of an operation. `pin` has the revision or the identity that the project must have.
workspace <- function(path, name, fields = list(), read_only = FALSE, pin = list())
    nirs4all_command("workspace", list(workspace = path), c(list(schema = "nirs4all.native-workspace.v1",
        read_only = read_only, operation = c(list(name = name), fields)), pin))
write_text <- function(answer, path) writeBin(charToRaw(nirs4all_native_json(answer)), path)
# These functions give the runs their names, which the projects of this test look for.
methods <- Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))
read_text <- function(name) paste(readLines(name, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
member <- function(...) paste0("{", paste0('"', ...names(), '":', c(...), collapse = ","), "}")
train <- function(dataset, pipeline, policies, run_id)
  nirs4all_command("native-multimodal-run", list(methods_library = methods, run_id = run_id),
                   member(dataset = dataset, pipeline = pipeline, source_policies = policies))

capabilities <- nirs4all_command("workspace-capabilities")
stopifnot(isTRUE(capabilities$operations$query$read_only),
          identical(capabilities$operations$append$read_only, FALSE))
writeLines(nirs4all_native_json(capabilities), "r-capabilities.json")
verified <- workspace("history", "verify_dataset", list(dataset_id = "train.1", artifact = file.path(getwd(), "train.json")), read_only = TRUE)
stopifnot(verified$revision == 4L, verified$result$dataset_id == "train.1")
write_text(train(read_text("train.json"), read_text("pipeline.json"), read_text("policies.json"), "run:r"), "r.json")
receipt <- workspace("history", "append",
    list(run_id = "run:r", recipe_id = "recipe.1", dataset_id = "train.1", artifact = file.path(getwd(), "r.json")))
stopifnot(receipt$revision == 5L, receipt$project_id == "fruit")
snapshot <- workspace("history", "backup", list(destination = file.path(getwd(), "snapshot")), read_only = TRUE)
stopifnot(identical(snapshot$workspace_id, receipt$workspace_id), snapshot$revision == 5L)
cat("R appended run:r\n")
