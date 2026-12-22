# Every Methods node: direct n4m call = pipeline = replay of the saved model in a
# fresh R process. Results must be identical, bit for bit. The nodes, cases and
# data are the shared battery of all SDKs; tests/fixtures/node_battery_r.json
# holds what this host cannot do yet. NIRS4ALL_NODE_BATTERIES names the battery.
source(test_path("..", "helpers", "node_battery.R"), local = TRUE)
skip_if_not(nzchar(battery_dir), "NIRS4ALL_NODE_BATTERIES is not set")
skip_if_not(nzchar(Sys.getenv("NIRS4ALL_CORE_CLI")), "NIRS4ALL_CORE_CLI is not set")
skip_on_os("windows")

battery <- battery_json("nodes.v0.json")
declared <- jsonlite::fromJSON(test_path("..", "fixtures", "node_battery_r.json"), simplifyVector = FALSE)$refusals
entries <- unlist(lapply(battery$nodes, function(node) lapply(node$cases, function(case)
  list(node = node, case = case))), recursive = FALSE)
names(entries) <- vapply(entries, function(entry) entry$case$id, "")
pattern <- Sys.getenv("NIRS4ALL_NODE_BATTERY_CASES", ".")
selected <- entries[grepl(pattern, names(entries))]
workers <- min(3L, max(1L, parallel::detectCores(), na.rm = TRUE))
sha <- battery$methods$library_sha256
replay_script <- test_path("..", "helpers", "node_battery_replay.R")

execute <- function(entries) {
  root <- tempfile("battery-")
  dir.create(root)
  on.exit(unlink(root, recursive = TRUE))
  directories <- sprintf("case%04d", seq_along(entries))
  runs <- parallel::mclapply(seq_along(entries), function(i)
    battery_run(entries[[i]]$node, entries[[i]]$case, file.path(root, directories[i]), sha),
    mc.cores = workers, mc.preschedule = FALSE)
  replay <- battery_replay(root, sha, replay_script, workers)[directories]
  names(runs) <- names(replay) <- names(entries)
  list(runs = runs, replay = replay)
}
results <- execute(selected)

test_that("the battery and the declared refusals name the same cases", {
  expect_setequal(setdiff(names(declared), names(entries)), character())
  expect_identical(anyDuplicated(names(entries)), 0L)
})

for (id in names(selected)) test_that(id, {
  run <- results$runs[[id]]
  if (inherits(run, "try-error")) fail(run) else
    expect_identical(battery_problems(selected[[id]]$case, run, results$replay[[id]], declared[[id]]), character())
})

test_that("a node without a required input is refused by its owner", {
  for (entry in selected) for (refusal in entry$node$refusals) {
    if (is.null(refusal$without_input) || !identical(entry$case$id, entry$node$cases[[1L]]$id)) next
    data <- battery_data(entry$case)
    inputs <- battery_inputs(entry$case, data, data$train)
    inputs[[if (refusal$without_input == "labels") "y" else
      if (refusal$without_input == "target_domain") "X_target" else refusal$without_input]] <- NULL
    X <- data$X[data$train, , drop = FALSE]
    estimator <- battery_node(entry$node, entry$case)
    result <- battery_try(switch(entry$case$role,
      splitter = n4m::n4m_split(estimator, X, inputs$y, inputs$groups),
      augmenter = do.call(n4m::n4m_augment, c(list(estimator, X), inputs)),
      do.call(n4m::n4m_estimator_fit, c(list(estimator, X), inputs))))
    expect_true(battery_refused(result), info = paste(entry$node$id, refusal$without_input))
  }
})

# The comparison must see the errors it exists for.
test_that("the battery detects wrong fits, identities, parameters and states", {
  entry <- entries[["models.regularized.ridge#regressor"]]
  data <- battery_data(entry$case)
  good <- execute(list(ridge = entry))
  run <- good$runs$ridge
  problems <- function(run, replay = good$replay$ridge) battery_problems(entry$case, run, replay)
  expect_identical(problems(run), character())

  leaking <- run
  leaking$oof <- battery_direct(entry$node, entry$case, data, data$train, data$train)
  rownames(leaking$oof) <- data$ids[data$train]
  expect_identical(problems(leaking), "out-of-fold predictions differ")

  shuffled <- run
  rownames(shuffled$oof) <- rownames(run$oof)[c(2L, 1L, 3:nrow(run$oof))]
  expect_identical(problems(shuffled), "out-of-fold predictions differ")

  other <- entry
  other$case$parameters <- list(alpha = 1.0001)
  changed <- execute(list(ridge = other))
  expect_setequal(problems(c(run["reference"], changed$runs$ridge[-1L])), "out-of-fold predictions differ")
  expect_setequal(problems(run, changed$replay$ridge), c("n4a replay differs", "json replay differs"))
})
