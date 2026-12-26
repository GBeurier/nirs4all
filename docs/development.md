# Developer documentation map

Start with the [architecture](source/developer/architecture.md), the
[public functions](source/api/module_api.md) and the
[developer guide](source/developer/index.md). Source and tests take precedence
over old plans.

Private implementation notes, specifications, reviews and AI handoffs are kept
locally under `docs/_private/`, outside Git and the documentation build. The local
index records their provenance and status. The pre-V1 collection was archived on
2026-09-05 with its topic subdirectories intact; previously tracked originals
remain recoverable from Git at tag `1.0.0`, under `docs/_internal/`.

Use dated, scoped documents with an owner, status and links to source evidence.
Move completed plans into the private archive; keep supported user contracts and
contributor instructions in the public documentation. Do not publish private
datasets, workspaces, credentials, or developer evidence by force-adding it.
