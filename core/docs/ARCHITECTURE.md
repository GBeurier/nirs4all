# Architecture

`nirs4all-core` is an aggregate distribution, not a new computational layer.

## Source-of-truth map

| Domain | Owner | nirs4all-core responsibility |
| --- | --- | --- |
| Vendor file parsing | `nirs4all-formats` | expose readers and records |
| Dataset assembly | `nirs4all-io` | expose loading/configuration adapters |
| Dataset catalog | `nirs4all-datasets` | expose catalog access and provenance |
| Numerical methods | `nirs4all-methods` | bind native controllers, validate fitted artifacts and dispatch numerical kernels |
| DAG execution and scientific evaluation | `dag-ml` | expose graph planning, scoring definitions/context, folds, selection, lineage and replay |
| Runtime data contracts | `dag-ml-data` | expose sample/origin/group relationships and leakage constraints |
| Reusable frontend presentation and interactions | `nirs4all-ui` | provide owner results to views through product adapters |
| Recipe catalog | `nirs4all-recipes` | run its versioned recipes, with their execution requirements |
| Clients of services: datasets, recipes, a nirs4all server | `nirs4all-providers` | none: a client gives a dataset or a recipe that Core reads |

Methods numerical metric kernels and DAG-ML scoring must agree through shared
definition fixtures. A kernel value alone has no fold, target-reduction or
selection context. Conformal calibration stays in DAG-ML under ADR-20. UI
renders authoritative scores and IO proposals; it does not infer datasets or
recompute scientific results. Bindings and product shells retain transport and
frontend interactions, with semantic recipe conversion in compiler adapters.

The [n4a compatibility contract](N4A_COMPATIBILITY.md) separates container
versions from owner artifact schemas and executable operations.

## Binding surface

Each host binding should provide:

- a top-level `nirs4all` surface,
- a shared registry for upstream domains: `formats`, `io`, `datasets`,
  `methods`, `dag_ml`, and `dag_ml_data`;
- runtime accessors only for upstream bindings that exist in the host language;
- host-native pipeline composition only where execution is backed by upstream
  engines and parity gates;
- no fallback reimplementation when an upstream binding is missing.

The registry is broader than current runtime coverage. JavaScript/WASM publishes
npm peer candidates for all six domains, Rust records crate/package metadata for
the aggregate, and R includes `dagml` for local DAG-ML loss/metric functions.
MATLAB/Octave similarly exposes the `+dagml` local registry and `+n4m` methods;
its other domain rows remain metadata-only.

## Python

The Python package `nirs4all` reads Python objects and runs the controllers of Python libraries.
Its compiled wheel calls Core. The [shared table](SDK_API_PARITY.md) lists the functions.
