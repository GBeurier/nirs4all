# Rust Binding

The Rust crate is named `nirs4all`. It composes the upstream Rust crates and
FFI-backed engines without moving their implementation into this repository.
The canonical source repository is `nirs4all-core`; the crate publishes under
the bare `nirs4all` name as the Rust aggregate surface. Python alone uses the
`nirs4all-core` distribution name to avoid colliding with the full modelling
library.

`pipeline_workflow::run` trains a recipe.
