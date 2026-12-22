# Methods runtime selection (Rust)

A Core build reaches libn4m, the native Methods library, in exactly one way,
chosen once per build. The choice is two exclusive Cargo features of the
`nirs4all` crate. They forward to `n4m` 0.7. A build with neither or both
stops in `n4m`. DAG-ML 0.13 has no Methods runtime features.

| Feature | Reach | Default |
| --- | --- | --- |
| `methods-dynamic` | Core attests the requested libn4m file by its bytes, copies it to a private snapshot and loads that snapshot at run time. | yes |
| `methods-linked` | The system loader maps libn4m before `main`. Core never opens, copies or configures a library file. | no |

Both modes expose the same single root role surface (`N4mRolePipeline`,
`n4m_role_capabilities`, the `.n4a` and Archive V2 entries) and one
process-wide Methods runtime container. `python-native` and WASM do not
select a feature and stay dynamic.

## Fold predictions and host callbacks

In the native estimator path, DAG-ML selects the ordered samples for
training, validation and external testing. If a separate test cohort is
available, every fitted fold model can predict it, even with refit disabled.
Only the training rows feed the estimator's fit. The training-pool report
includes the fold's training and validation rows and excludes the test set.

`FeatureStore::invoke_host` supplies fit rows, optional validation rows,
optional test rows and column names, in that order. Fit a transformer once
and apply it to each present view. Return a `HostTransform` with the same
view membership and row order. Core retains the targets, masks and sample
identities and checks the output dimensions. A native feature join requires
matching identities in each view. During refit the optional test view is
independent of the full training cohort and there is no validation view.

## Sealed prediction input

On little-endian Linux, a trusted coordinator can publish a complete
sample-major float64 signal with `nirs4all_core.shared_signal.publish_signal`.
Keep the context open until every consumer has mapped the buffer. Pass its
`fd` explicitly to each authorized child using `pass_fds`. Never accept file
descriptors from archive contents. Every process that inherits the descriptor
can read the whole signal. The publisher copies the matrix once, seals it
against writes, growth and truncation, and records the DMD tensor manifest.

Python callers use `map_signal` with the expected source, ordered sample IDs
and wavelengths. The read-only NumPy view retains its own mapping. For a
point regression role, the R worker passes `x_lease` (the descriptor JSON
string), physical `sample_ids` and `feature_names` to `role-apply`. Omit `x`.
The caller binds the descriptor's source and wavelength values in nm to
the fitted feature names. Core checks seals, file identity, length, DMD
manifest, physical IDs and feature count before calling the fitted role.
Methods checks the ordered feature names. The descriptor has process-local
meaning and cannot be reopened from a saved project.

The `transport` receipt describes only the input path to the native call.
Verification reads the signal. Fitted transformations, output alignment and
other modalities may allocate buffers. An unavailable transport is an error.

## Commands

```bash
# Dynamic (default): unchanged behaviour, libn4m chosen at run time.
cargo build -p nirs4all

# Linked: the build needs the directory that holds libn4m.so.2 (or the
# platform's libn4m). N4M_RUNTIME_RPATH is optional; without it the
# platform's loader policy (for example LD_LIBRARY_PATH) finds the library.
N4M_LIB_DIR=/path/to/libn4m/dir N4M_RUNTIME_RPATH=/path/to/libn4m/dir \
  cargo build -p nirs4all --no-default-features --features methods-linked
```

Build a linked artifact with `-p nirs4all`, never with `--workspace`: Cargo
unifies features across the workspace and `python-native` would re-enable
`methods-dynamic`, which `n4m` rejects together with `linked`.

`build.rs` repeats n4m's runtime search path (`DEP_N4M_RUNTIME_RPATH`) for
Core's own tests, binaries and examples. n4m's link argument reaches only n4m's
targets, so a downstream executable that links `nirs4all` with
`methods-linked` adds the same `-Wl,-rpath` itself, as its `build.rs` reads
`DEP_N4M_RUNTIME_RPATH`.

## Behaviour

| Operation | `methods-dynamic` | `methods-linked` |
| --- | --- | --- |
| Library file | Any compatible libn4m named by the caller; Core hashes it and loads a private snapshot. | Only the mapped image. The path a caller passes must name it. |
| Byte-identical copy of the mapped file | Accepted as another attested file. | Refused: it is a second image, not the mapped one. |
| Hard link to the mapped file | The first canonical source path is retained. | Accepted and reported under the mapped image's canonical path. |
| Another libn4m file or build | Accepted if it passes ABI, identity and digest checks. | Refused. |
| New snapshot or `dlopen` | One snapshot, one load. | None; the linked graph has no `libloading`. |
| Digest of the library | Of the bytes read for the snapshot. | The owner's one-time SHA-256 of the mapped image (`/proc/self/maps`, device and inode). |
| `N4M_LIBRARY_PATH` | Selects a library for entries that read it. | No effect on the binding. |
| Non-Linux targets | Unchanged. | Typed refusal: the attestation needs `/proc/self/maps`. |
| `run_portable_pipeline_with_exported_model`, `predict_exported_portable_model_with_library`, `validate_exported_portable_model_with_library` and the `PortableSession` methods that call them | Available (raw C-ABI table opened by path, module `methods_raw`). | Refused by name: they open libn4m by path. |

Every entry that takes a library path resolves it through the same funnel
(`preflight_methods_archive_v2_library`, the `.n4a` and Archive V2 replay and
prediction routes, the role pipeline). The path attestation therefore applies
to all of them; there is no entry that skips it in either mode.

`methods_runtime_attestation()` returns a `MethodsRuntimeAttestation` in both
modes: the source library path, linkage, loaded image path, SHA-256, native ABI,
version, Git revision and build information. `METHODS_RUNTIME_LINKAGE` reports
the compiled linkage. A dynamic build that has not configured a runtime yet
refuses the call.

## Prohibited contexts

These are refused, not worked around, because several libn4m images in one
process interpose each other's symbols (libn4m exports its symbols with
default visibility, without `DT_SYMBOLIC`, and every build has SONAME
`libn4m.so.2`): in the Methods shipping audit, 553 of the 555 symbol references
of a second, `dlopen`ed image bound to the linked image. This also holds for
identical bytes.

- A second libn4m image next to the linked one, whether another build, a
  byte-identical copy or a library a host language loaded itself (for example a
  Python Methods binding or a MATLAB MEX in the same process). Do not call a
  linked Core from such a process.
- A path-taking call for any file other than the mapped image.
- `--workspace` builds that unify the two features (see above).

## Limits of this record

- The linked mode is Linux. The qualification below used one native build per
  Methods profile; a linked executable is bound to the one libn4m it was built
  for, so each profile needs its own linked build.
- The capability profiles in `compat/capabilities.toml` are unchanged. A
  local linked build that runs a role pipeline is not a statement of universal
  DAG or cross-platform parity.
- A dynamic process keeps its private snapshot directory in a process-lifetime
  container that is never dropped, so each dynamic process leaves one copy of
  libn4m in its temporary directory (6.6 MB for the portable build). This
  also holds for Core 0.7.0. Hosts that start many short processes should give
  each its own `TMPDIR` and remove it.

## Local checks

The Rust crates require `n4m` 0.7 and DAG-ML 0.13.
The runtime requires Methods ABI 2.31 or later in the 2.x series.
Dynamic tests that use the native library need a regular, non-symlink file:

```bash
lib=/path/to/libn4m.so.2.31.0
NIRS4ALL_METHODS_LIB=$lib N4M_LIBRARY_PATH=$lib N4M_LIB_PATH=$lib \
N4M_EXPECTED_LIBRARY_SHA256=$(sha256sum "$lib" | cut -d' ' -f1) \
NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 CORE_F10_EXECUTION_SCRATCH=$(mktemp -d) \
  cargo test -p nirs4all --no-default-features --features methods-dynamic
```

A linked test run needs `N4M_LIB_DIR`, `N4M_RUNTIME_RPATH` and
`--features methods-linked`. Tests that open a library by path through the raw
table are compiled only with `methods-dynamic`.

## Pre-release qualification record

This record predates the published owners. Two executables were built from
one host source and the qualification commit of this runtime selection (one
per feature), against unreleased DAG-ML and `n4m` checkouts, and run over the
same operands with the pre-release Methods `34576da4` (native 1.6.0 candidate,
ABI 2.25.0): the Python SDK's matched regression cohort (103 cases),
predictive registry (105 eligible cases) and classification routes (8 cases),
216 operands in all. This record remains evidence for that specific cohort.

- `methods-linked`: `NEEDED libn4m.so.2`, `RUNPATH` to the build directory, 46
  undefined `n4m_*` symbols, no `dlopen`/`dlsym`; the process maps exactly one
  libn4m, before `main` and after the run.
- `methods-dynamic`: no `NEEDED` libn4m, no undefined `n4m_*` symbol; no libn4m
  is mapped before the first call and exactly one (the private snapshot) after,
  in all 864 runs.
- Comparing the receipts of the two modes (recipe, outputs, fitted-envelope
  SHA-256, effective input hashes and shapes, library SHA-256, revision, ABI,
  scope; the mode-descriptive runtime fields are excluded): 216 of 216 are
  identical, outputs byte for byte.
- The same 216 operands compared with the earlier linked pilot results are also
  identical in both modes. Over the other three builds (BLAS, OpenMP, both) the
  dynamic executable gives 648 of 648 receipts identical to those pilot
  results. A linked executable was rebuilt only for the portable build, so the
  other three builds compare this commit's dynamic mode with the pilot's linked
  mode.
- Not rerun here: the matched spectral-transform cohort (it needs the Python
  collector) and the 24 registry cases that are expected to be refused.

## Release order

1. Verify Methods 1.10 artifacts, including the Rust `n4m` 0.7 binding.
2. Verify DAG-ML 0.13 against the declared DMD contract series and publish
   its artifacts independently of Methods.
3. Refresh Core's registry lock records, reconfirm the parity refs, and
   rerun the Core 0.11.0 gates. Publication needs maintainer authority.
