\name{nirs4all_from_formats}
\alias{nirs4all_from_formats}
\title{Convert a nirs4all-formats spectral dataset for modelling}
\usage{
nirs4all_from_formats(source, target = NULL, signal = NULL)
}
\arguments{
\item{source}{A file path or a \code{nirs4allformats_dataset}.}
\item{target}{Name of one numeric or categorical target column, or a complete categorical metadata field; \code{NULL} for prediction.}
\item{signal}{Optional signal name when \code{source} is a file path.}
}
\description{
This function requires the optional package \code{nirs4allformats}, which
detects and decodes files. When \code{nirs4allio} (>= 0.7.0) is installed too,
IO checks the rectangular view; without it, this package does the same work and
returns the same dataset. The function records explicit sample and spectral-axis
identities, and selects one finite numeric target or categorical label from a target column or the reader's per-record metadata. Heterogeneous
axes or multidimensional signals require the lossless records interface of
\code{nirs4allformats} and are not silently flattened.
}
\value{A \code{nirs4all_dataset} containing \code{X}, optional \code{y},
sample IDs, spectral axis and source metadata. Pass it directly to
\code{nirs4all_fit()} or \code{predict()}.}
