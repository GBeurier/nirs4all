library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

# Multi-column targets for the n4m SPXY family through nirs4all_native_split().
# The R SDK only aligns rows and passes the samples-by-targets matrix to n4m;
# the reference below is the n4m binding called directly with the same matrix.
samples <- seq_len(30L)
X <- cbind(as.double(samples), as.double((samples * 7L) %% 13L))
sample_ids <- sprintf("sample:%04d", samples)
rownames(X) <- sample_ids
Y <- cbind(as.double(samples %% 11L), as.double((samples * 5L) %% 7L))
rownames(Y) <- sample_ids
groups <- rep(sprintf("batch:%02d", seq_len(15L)), each = 2L)
names(groups) <- sample_ids
native_groups <- match(unname(groups), unique(unname(groups)))

specs <- list(
  spxy = nirs4all_native_splitter("spxy", test_size = .25),
  spxy_fold = nirs4all_native_splitter("spxy_fold", n_splits = 3L, y_metric = 1L),
  spxy_group_fold = nirs4all_native_splitter("spxy_group_fold", n_splits = 3L,
                                             y_metric = 1L, aggregation = 0L))
folds <- c(spxy = 1L, spxy_fold = 3L, spxy_group_fold = 3L)
grouped <- function(kind) identical(kind, "spxy_group_fold")
owner <- function(kind, Y, fold) do.call(n4m::n4m_splitter_run, c(
  list(kind = kind, X = unname(X), Y = Y,
       groups = if (grouped(kind)) native_groups else NULL, fold = fold),
  specs[[kind]]$params))

results <- list()
differs_from_first_target <- 0L
for (kind in names(specs)) for (fold in seq_len(folds[[kind]])) {
  split <- nirs4all_native_split(specs[[kind]], X, Y, sample_ids,
    if (grouped(kind)) groups else NULL, fold = fold)
  reference <- owner(kind, unname(Y), fold)
  stopifnot(identical(split$train, reference$train),
            identical(split$test, reference$test),
            identical(split$train_sample_ids, sample_ids[reference$train]),
            identical(split$test_sample_ids, sample_ids[reference$test]),
            identical(split$fold, fold),
            identical(sort(c(split$train, split$test)), samples))
  if (grouped(kind))
    stopifnot(!length(intersect(groups[split$train], groups[split$test])))
  # A one-column matrix and the legacy named vector are the same request.
  first <- nirs4all_native_split(specs[[kind]], X, Y[, 1L, drop = FALSE],
    sample_ids, if (grouped(kind)) groups else NULL, fold = fold)
  vector <- nirs4all_native_split(specs[[kind]], X, Y[, 1L], sample_ids,
    if (grouped(kind)) groups else NULL, fold = fold)
  stopifnot(identical(first, vector))
  if (!identical(split$test, first$test))
    differs_from_first_target <- differs_from_first_target + 1L
  results[[paste0(kind, ":", fold)]] <- split
}
# The second target column reaches n4m: at least one split changes with it.
stopifnot(differs_from_first_target > 0L)

# SPXY in base R: distances over both target columns, each space divided by its
# largest distance.
spread <- function(values) {
  distances <- as.matrix(stats::dist(values))
  distances / max(distances)
}
stopifnot(identical(results[["spxy:1"]]$train,
                    ref_max_min_rows(spread(X) + spread(Y), 22L)))

refused <- function(expr, pattern) {
  value <- try(expr, silent = TRUE)
  inherits(value, "try-error") && grepl(pattern, value)
}
alignment <- "aligned to sample_ids"
shuffled <- Y
rownames(shuffled) <- rev(sample_ids)
missing <- Y
missing[3L, 2L] <- NA_real_
infinite <- Y
infinite[4L, 1L] <- Inf
stopifnot(
  refused(nirs4all_native_split(specs$spxy, X, shuffled, sample_ids), alignment),
  refused(nirs4all_native_split(specs$spxy, X, Y[-1L, ], sample_ids), alignment),
  refused(nirs4all_native_split(specs$spxy, X, missing, sample_ids), alignment),
  refused(nirs4all_native_split(specs$spxy, X, infinite, sample_ids), alignment),
  refused(nirs4all_native_split(specs$spxy, X, Y[, 0L, drop = FALSE],
                                sample_ids), alignment),
  refused(nirs4all_native_split(specs$spxy, X, format(Y), sample_ids), alignment),
  refused(nirs4all_native_split(nirs4all_native_splitter("kennard_stone"),
                                X, Y, sample_ids), "unused"))

# n4m, not the R SDK, refuses several targets for the single-target kinds.
single_target <- list(
  kbins_stratified = list(nirs4all_native_splitter("kbins_stratified",
    test_size = .25, seed = 42, n_bins = 2L, strategy = 0L), NULL),
  binned_strat_group_fold = list(nirs4all_native_splitter(
    "binned_strat_group_fold", n_splits = 3L, n_bins = 2L, strategy = 0L,
    shuffle = TRUE, seed = 42), groups),
  systematic_circular = list(nirs4all_native_splitter("systematic_circular",
    test_size = .25, seed = 42), NULL))
for (kind in names(single_target)) {
  spec <- single_target[[kind]][[1L]]
  group_ids <- single_target[[kind]][[2L]]
  stopifnot(refused(nirs4all_native_split(spec, X, Y, sample_ids, group_ids),
                    "n4m_splitter_run"))
  one <- nirs4all_native_split(spec, X, Y[, 1L, drop = FALSE], sample_ids,
                               group_ids)
  stopifnot(identical(one, nirs4all_native_split(spec, X, Y[, 1L], sample_ids,
                                                 group_ids)))
}

message("SPXY-family multi-target native splits matched n4m (",
        length(results), " splits) and malformed targets were refused")
