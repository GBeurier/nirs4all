library(nirs4all)

cli <- Sys.getenv("NIRS4ALL_DAGML_CLI", Sys.which("dag-ml-cli"))
strict <- identical(Sys.getenv("NIRS4ALL_REQUIRE_DAG_PARITY"), "1")
available <- nzchar(cli) && requireNamespace("dagml", quietly = TRUE)
if (!available && strict)
  stop("Ordered template qualification requires dagml and dag-ml-cli")
if (!available) {
  message("Set NIRS4ALL_DAGML_CLI and install dagml to run the ordered template SDK test")
} else {
  request <- paste0('{"profile":"ordered-python-v1","template":{',
    '"later":{"_or_":[1,1.0]},"earlier":{"_or_":["x","y"]}},',
    '"seed":0,"entropy":17}')
  actual <- nirs4all_expand_template(request, start = 1L, stop = "3")
  expected <- dagml::dagml_expand_template(request, start = 1L, stop = "3", cli = cli)
  page <- jsonlite::fromJSON(actual, simplifyVector = FALSE)
  stopifnot(identical(actual, expected), page$total_count == 4, page$seed == 0,
    identical(names(page$variants[[1]]$value), c("later", "earlier")),
    identical(unlist(lapply(page$variants, `[[`, "index")), 1:2),
    identical(vapply(page$variants, function(row) row$value$earlier, character(1)), c("y", "x")),
    grepl('"_or_": 1\n', actual, fixed = TRUE),
    grepl('"_or_": 1.0\n', actual, fixed = TRUE))
}
