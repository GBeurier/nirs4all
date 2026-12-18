# Configure the installed R role adapter for exactly one signed numeric input.
suppressPackageStartupMessages(library(nirs4all))
args <- commandArgs(trailingOnly = TRUE)
fit <- identical(args[[2L]], "training")
payload <- jsonlite::fromJSON(file("stdin"), simplifyVector = FALSE)
stopifnot(identical(fit, !is.null(payload$targets)))
block <- list(X = do.call(rbind, lapply(payload$x, unlist)),
              sample_ids = unlist(payload$sample_ids), wavelengths = unlist(payload$wavelengths))
targets <- if (fit) list(values = unlist(payload$targets$values),
                         sample_ids = unlist(payload$targets$sample_ids)) else NULL
prepared <- nirs4all_dag_role_adapter(
    sources = setNames(list(block), payload$source_id), operators = payload$operators,
    controller_manifest = payload$signed, trusted_manifest = payload$trusted,
    target_names = unlist(payload$target_names), targets = targets, allow_fit = fit,
    workdir = file.path(args[[1L]], "role"))
cat(prepared$adapter)
