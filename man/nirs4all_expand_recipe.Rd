\name{nirs4all_expand_recipe}
\alias{nirs4all_expand_recipe}
\alias{nirs4all_recipe_keywords}
\title{Variants and words of the recipe language}
\usage{
nirs4all_expand_recipe(recipe, seed = NULL, sample = NULL, start = 0L, stop = NULL,
 cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
nirs4all_recipe_keywords(cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
}
\arguments{
\item{recipe}{List of steps, with generators such as \code{_or_} and \code{_range_}, or its JSON text.}
\item{seed}{Seed of the random draws.}
\item{sample}{Number of variants to draw among all of them.}
\item{start, stop}{First variant, from 0, and the one after the last.}
\item{cli}{Core native Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive") executable.}
}
\description{Ask DAG-ML, through Core, for the recipes that the generators of a recipe stand for, without a run.}
\value{\code{nirs4all_expand_recipe()} gives \code{total_count}, and \code{variants} with the \code{value} of each one. \code{nirs4all_recipe_keywords()} gives a data frame with the \code{name}, \code{place}, \code{status} and \code{text} of each word.}
