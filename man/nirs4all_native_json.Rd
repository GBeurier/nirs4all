\name{nirs4all_native_json}
\alias{nirs4all_native_json}
\title{Read the exact owner JSON behind a nirs4all result}
\usage{nirs4all_native_json(object)}
\arguments{
\item{object}{A result of a function that executes in Core or DAG-ML: portable
run or plan, native workflow, pipeline, tuning, calibration, multimodal,
archive, workspace, result view or DAG campaign.}
}
\value{One JSON string. An object computed in R only is refused.}
\description{Results are ordinary R lists. Decoding JSON into R cannot
represent every distinction: a length-one array and a scalar, an integer and a
whole double, or an integer above 2^53. This function returns the unchanged
JSON text that Core or DAG-ML wrote for the result, for storage, exchange or
comparison. For a native workspace read, the text is the complete receipt; its
\code{result} member is the decoded value.}
