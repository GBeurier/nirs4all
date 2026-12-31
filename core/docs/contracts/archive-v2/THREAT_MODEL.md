# Archive V2 P0 threat model

| Threat | Fail-closed contract response |
|---|---|
| ZIP traversal, aliases, devices or links | Inspect the central directory before payload reads; accept only unique, canonical POSIX regular-file names. |
| ZIP bomb or oversized archive | Enforce fixed entry, member, total-uncompressed and compression-ratio budgets before extraction. |
| Unknown or future producer | Require the Archive V2 profile and writer identity. |
| Archive/package version confusion | Require Package V2 with ExecutionBundle V3 and port-explicit outputs. |
| Member substitution or truncation | Bind every member's exact raw SHA-256 and uncompressed size in a closed inventory. |
| Semantic-hash substitution for a model | Require the physical N4MM member; semantic identity never replaces raw payload integrity. |
| Package/archive N4MM divergence | Require artifact-ID closure and byte equality between archive N4MM members and the decoded package `raw_artifact_payloads`. |
| Host code execution | Refuse host-sidecar/external bindings before write; all bindings are `native_portable`, raw Methods refs are plugin-free, and archive `host_artifacts` is empty. |
| Ambiguous conformal state | Package V2 is the sole owner; the old archive-level conformal slot is explicitly null. |
| In-place attestation mutation | V1-to-V2 migration is copy-on-write, hashes and retains its V1 source, and creates a new identity. |
| Unsigned authenticity claim | P0 signature is null; raw hashes provide integrity only, not publisher authenticity. |

The schema and validator freeze these responses without claiming that a product
reader, writer, migration tool or trust policy is implemented.
