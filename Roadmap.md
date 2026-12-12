# Roadmap

The V1 baseline is the published `1.0.0` tag. Supported behavior and explicit
limitations are documented in the [native V1 guide](docs/source/migration/native_v1.md)
and [public interface contract](docs/source/reference/public_interfaces.md).

Post-V1 proposals must be validated against the current implementation before
being scheduled. Priorities are complete installation and replay journeys,
scientific parity evidence, and incremental expansion of the portable operator
subset. These are planning directions, not release promises.

Historical brainstorming and milestone checklists are preserved privately; see
[developer documentation](docs/development.md). The original roadmap is also
recoverable from Git at tag `1.0.0`.

## Deferred IO integration

Commit `3b5a4ced` (cherry-picked from `1824c626`) adds read-only DatasetSpec document
inspection through native IO. SDK and Studio backend tests reopened the
original six-file browser export on the published IO 0.3.8 baseline. The next
SDK integration should ship the inspection entry point and verify its installed
wheel against the selected published Core/IO pair. Cover exact spec replay,
partition-specific statistics, original relative paths, and an explicit
refusal for unsupported training or prediction operations.

Also qualify the `SpectroDataset` projection of origin and observation IDs,
groups and sample weights. The IO assembled view retains evidence that the SDK
projection may expose as metadata or through a narrower host API. Use a fixture
with repeated observations and non-uniform weights to verify the documented
mapping. Any new training claim needs grouped split and estimator-weight tests
through the public SDK route.
