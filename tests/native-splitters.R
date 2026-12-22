library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

samples <- seq_len(30L)
X <- cbind(as.double(samples), as.double((samples * 7L) %% 13L))
sample_ids <- sprintf("sample:%04d", samples)
rownames(X) <- sample_ids
y <- as.double(samples %% 11L)
names(y) <- sample_ids
groups <- rep(sprintf("batch:%02d", seq_len(15L)), each = 2L)
names(groups) <- sample_ids

specs <- list(
  kennard_stone = nirs4all_native_splitter("kennard_stone", test_size = .25),
  spxy = nirs4all_native_splitter("spxy", test_size = .25),
  spxy_fold = nirs4all_native_splitter("spxy_fold", n_splits = 3L, y_metric = 1L),
  spxy_group_fold = nirs4all_native_splitter("spxy_group_fold", n_splits = 3L,
                                             y_metric = 1L, aggregation = 0L),
  kmeans = nirs4all_native_splitter("kmeans", test_size = .25,
                                    seed = 42, max_iter = 100L),
  kbins_stratified = nirs4all_native_splitter("kbins_stratified",
                                              test_size = .25, seed = 42,
                                              n_bins = 2L, strategy = 0L),
  binned_strat_group_fold = nirs4all_native_splitter("binned_strat_group_fold",
                                                     n_splits = 3L, n_bins = 2L,
                                                     strategy = 0L, shuffle = TRUE,
                                                     seed = 42),
  systematic_circular = nirs4all_native_splitter("systematic_circular",
                                                  test_size = .25, seed = 42),
  data_twinning = nirs4all_native_splitter("data_twinning",
                                           test_size = .25, seed = 42)
)
group_kinds <- c("spxy_group_fold", "binned_strat_group_fold")
target_kinds <- c("spxy", "spxy_fold", "spxy_group_fold", "kbins_stratified",
                  "binned_strat_group_fold", "systematic_circular")
results <- lapply(names(specs), function(kind) {
  result <- nirs4all_native_split(specs[[kind]], X,
    y = if (kind %in% target_kinds) y else NULL,
    sample_ids = sample_ids,
    group_ids = if (kind %in% group_kinds) groups else NULL)
  stopifnot(identical(c(result$train_sample_ids, result$test_sample_ids),
                      sample_ids[c(result$train, result$test)]),
            identical(sort(c(result$train, result$test)), samples),
            identical(result, nirs4all_native_split(specs[[kind]], X,
              y = if (kind %in% target_kinds) y else NULL,
              sample_ids = sample_ids,
              group_ids = if (kind %in% group_kinds) groups else NULL)))
  if (kind %in% group_kinds)
    stopifnot(!length(intersect(groups[result$train], groups[result$test])))
  result
})
names(results) <- names(specs)

# n4m called directly gives the same rows, so the SDK passes every option and
# keeps the order of the samples.
for (kind in names(specs)) {
  reference <- do.call(n4m::n4m_splitter_run, c(list(kind = kind,
    X = if (kind %in% c("kbins_stratified", "binned_strat_group_fold",
                        "systematic_circular")) NULL else unname(X),
    Y = if (kind %in% target_kinds) matrix(unname(y)) else NULL,
    groups = if (kind %in% group_kinds) match(groups, unique(groups)) else NULL),
    specs[[kind]]$params))
  stopifnot(identical(results[[kind]]$train, reference$train),
            identical(results[[kind]]$test, reference$test))
}
# Kennard-Stone and SPXY in base R select the same rows in the same order.
distances <- function(values) as.matrix(stats::dist(values))
features <- distances(unname(X))
targets <- distances(unname(y))
stopifnot(
  identical(results$kennard_stone$train, ref_max_min_rows(features, 22L)),
  identical(results$spxy$train,
            ref_max_min_rows(features / max(features) + targets / max(targets), 22L)))
# Definitions of the other methods. Every fold method tests each sample once.
for (kind in c("spxy_fold", "spxy_group_fold", "binned_strat_group_fold")) {
  tested <- unlist(lapply(1:3, function(fold) nirs4all_native_split(specs[[kind]],
    X, y, sample_ids, if (kind %in% group_kinds) groups else NULL, fold = fold)$test))
  stopifnot(identical(sort(tested), samples))
}
# Systematic circular sampling takes regularly spaced ranks of the target.
ranks <- sort(match(results$systematic_circular$test, order(y, samples)))
stopifnot(length(ranks) == 8L, all(diff(ranks) %in% 3:4))
# Two bins of equal width: each gives a quarter of its samples to the test part.
bin <- y > mean(range(y))
stopifnot(all(abs(tapply(samples %in% results$kbins_stratified$test, bin, sum) -
                    table(bin) / 4) < 1))

wrong_groups <- groups
names(wrong_groups) <- rev(sample_ids)
stopifnot(inherits(try(nirs4all_native_split(specs$spxy_group_fold, X, y,
                                            sample_ids, wrong_groups), silent = TRUE),
                   "try-error"),
          inherits(try(nirs4all_native_split(specs$spxy_fold, X, y,
                                            sample_ids, groups), silent = TRUE),
                   "try-error"),
          inherits(try(nirs4all_native_splitter("spxy_fold", test_size = .25),
                       silent = TRUE), "try-error"),
          inherits(try(nirs4all_native_splitter("kennard_stone", n_splits = 3L),
                       silent = TRUE), "try-error"),
          inherits(try(nirs4all_native_split(specs$spxy, X, y[-1L]),
                       silent = TRUE), "try-error"))

message("nine native splitter partitions, identities and references passed")
