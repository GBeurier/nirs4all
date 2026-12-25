# Public functions of README.md and docs/README.md that no other test calls. The numbers are worked out by hand.
core_cli <- function() {
  cli <- Sys.getenv("NIRS4ALL_CORE_CLI")
  skip_if(!nzchar(cli), "NIRS4ALL_CORE_CLI is not set")
  cli
}

test_that("linear SHAP values follow the requested samples", {
  core_cli()
  skip_if(!nzchar(Sys.getenv("N4M_LIBRARY_PATH")), "N4M_LIBRARY_PATH is not set")
  # y = 2 x1 - 3 x2 + 1 with the reference (0.5, 1): each value is coefficient * (x - reference).
  # The rows are stored in another order than the requested one.
  value <- nirs4all_run_numerical_procedure(list(
    source = list(sample_ids = c("b", "a", "c"), x = c(1, 2, 0, 4, 3, -1), cols = 2L),
    sample_ids = c("a", "c"),
    operation = list(method_id = "diagnostics.explain.linear_shap", model = list(
      kind = "affine", coefficients = c(2, -3), intercept = list(1), reference = c(0.5, 1)))))
  expect_identical(as.character(unlist(value$sample_ids)), c("a", "c"))
  expect_equal(as.double(unlist(value$outputs$attributions)), c(-1, -9, 5, 6), tolerance = 1e-12)
  expect_equal(as.double(unlist(value$outputs$expected$data)), c(-1, -1), tolerance = 1e-12)
  expect_equal(as.double(unlist(value$outputs$predictions$data)), c(-11, 10), tolerance = 1e-12)
})

test_that("each node of a training request gets the installation with the declared lock", {
  core_cli()
  root <- tempfile("bind-"); dir.create(root)
  on.exit(unlink(root, recursive = TRUE))
  executable <- file.path(root, "inert"); writeLines("must not execute", executable)
  project <- file.path(root, "project")
  nirs4all_native_workspace(project, "create", list(project_id = "fixture"))
  # The training request of the Rust test of Core.
  training <- test_path("..", "fixtures", "training_request_refit.v1.json")
  nodes <- c("transform:snv", "model:base")
  installations <- lapply(seq_along(nodes), function(i) {
    component <- file.path(root, paste0("component-", i)); writeLines(nodes[i], component)
    list(runtime = "example", executable = executable, components = list(list(id = "lib", path = component)))
  })
  requirements <- Map(function(node, installation) {
    inventory <- nirs4all_native_workspace(project, "runtime_inventory", list(installation = installation), read_only = TRUE)
    list(node = node, runtime = "example", lock_sha256 = inventory$result$lock_sha256)
  }, nodes, installations, USE.NAMES = FALSE)
  request <- list(schema = "nirs4all.runtime-bind-training.v1", requirements = requirements,
                  installations = rev(installations))
  bound <- nirs4all_bind_training_runtimes(training, request)
  expect_equal(unlist(bound$installation_indices)[nodes], c("transform:snv" = 1, "model:base" = 0))
  request$schema <- "unknown"
  expect_error(nirs4all_bind_training_runtimes(training, request), "unsupported_training_bindings")
})
