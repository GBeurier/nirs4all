# The native provider has already verified the full private distribution.
args <- commandArgs(trailingOnly = TRUE)
site <- normalizePath(Sys.getenv("R_LIBS_USER"), mustWork = TRUE)
home <- normalizePath(Sys.getenv("RHOME"), mustWork = TRUE)
stopifnot(identical(as.character(getRversion()), args[[1L]]),
          identical(R.home(), home),
          identical(.Library, file.path(home, "library")),
          !length(.Library.site),
          identical(.libPaths(), c(site, .Library)))
packages <- args[seq.int(2L, length(args), 2L)]
stopifnot(setequal(list.files(site, all.files = TRUE, no.. = TRUE), packages))
for (i in seq_along(packages)) {
  name <- packages[[i]]
  stopifnot(identical(find.package(name), file.path(site, name)),
            identical(utils::packageDescription(name, lib.loc = site)$Version,
                      args[[2L * i + 1L]]))
  loadNamespace(name, lib.loc = site)
}
# R handles the base namespace specially and refuses getNamespaceInfo on it.
stopifnot(!"base" %in% packages)
for (name in setdiff(loadedNamespaces(), "base")) {
  path <- getNamespaceInfo(asNamespace(name), "path")
  if (name %in% packages) {
    stopifnot(identical(path, file.path(site, name)))
  } else {
    stopifnot(identical(path, file.path(.Library, name)),
              identical(utils::packageDescription(name, lib.loc = .Library)$Priority, "base"))
  }
}
