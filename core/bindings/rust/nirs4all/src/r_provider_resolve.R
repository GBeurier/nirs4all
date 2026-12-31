# Read DESCRIPTION files from a verified private copy. Namespace loading
# and native dependency checks belong to the separate preparation step.
args <- commandArgs(trailingOnly = TRUE)
site <- normalizePath(Sys.getenv("R_LIBS_USER"), mustWork = TRUE)
stopifnot(identical(R.home(), normalizePath(Sys.getenv("RHOME"), mustWork = TRUE)),
          identical(.libPaths(), c(site, .Library)))

check <- function(name, version, min, before) {
  if (version < package_version(min) || version >= package_version(before)) {
    stop(name, " ", version, " outside [", min, ", ", before, ")")
  }
}
check("R", getRversion(), args[[1L]], args[[2L]])
packages <- list.files(site, all.files = TRUE, no.. = TRUE)
stopifnot(!"base" %in% packages)
versions <- vapply(packages, function(name) {
  fields <- read.dcf(file.path(site, name, "DESCRIPTION"), fields = c("Package", "Version"))
  stopifnot(nrow(fields) == 1L, fields[1L, "Package"] == name)
  fields[1L, "Version"]
}, character(1L))
for (i in seq.int(3L, length(args), 3L)) {
  name <- args[[i]]
  if (!name %in% packages) stop("missing private package ", name)
  check(name, package_version(versions[[name]]), args[[i + 1L]], args[[i + 2L]])
}
writeLines(c(as.character(getRversion()), paste(packages, versions, sep = "\t")), "pins.tsv")
