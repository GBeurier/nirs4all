\name{nirs4all_execution_profiles}
\alias{nirs4all_execution_profiles}
\title{Native execution profiles and the R federation record}
\usage{nirs4all_execution_profiles()}
\value{A fresh list decoded from the embedded registry; modifying it never changes later calls.}
\description{
Returns the profile registry published by nirs4all-core
(\code{nirs4all-core.execution-profiles.v1}). The six version-1 profiles are
\code{native-workflow@1}, \code{native-conformal@1}, \code{native-methods-package@1},
\code{native-n4a-canonical@1}, \code{n4a-container@1} and \code{onnx-linear-regression@1}.
The registry declares supported and unsupported operations for each Core
runtime surface, per-surface requirements and operation-specific content
routes (\code{content_routes}). For example, conformal routes distinguish host
objects, the Core wrapper JSON schema \code{nirs4all.calibrated.v1} and transfers
of native archive V2 bytes.

The \code{onnx-linear-regression@1} profile supports write and inspect on Python,
JavaScript/WASM and Rust, and predict on Python and JavaScript/WASM. R
exposes this profile as registry metadata. The \code{external_federation} record
lists the five profiles with R support and their package entrypoints.
The registry describes API capabilities. Scientific qualification is
documented separately.
}
