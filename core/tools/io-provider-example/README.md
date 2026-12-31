# Connect a published IO data provider to DAG-ML

Run this example from this directory with a sibling DAG-ML 0.13 checkout.
Cargo uses the sibling checkout's `dag-ml-core` crate and resolves the IO
0.8 and DAG-ML Data 0.3 dependencies from crates.io. The example uses the
fixtures shipped by the resolved `nirs4all-io-dagml` crate. Its standalone
workspace keeps these dependencies out of the Core workspace.

```bash
fixtures=$(cargo metadata --locked --format-version 1 | python3 -c '
import json, pathlib, sys
package = next(p for p in json.load(sys.stdin)["packages"] if p["name"] == "nirs4all-io-dagml")
print(pathlib.Path(package["manifest_path"]).parent / "tests" / "fixtures")
')
cargo run --locked -- "$fixtures"
```

A host opens typed IO views for weather records, irregular time series,
RGB images, hyperspectral regions, genetic markers and mixed tables. It
registers each as an opaque model input and supplies an explicit target-free
inference cohort. The controller checks values, missingness and the requested
sample order (`001,002,010` instead of source order `001,010,002`). All six
routes also run together. A changed schema must fail before any handle is
materialized.

The predictions in this example are diagnostic. For cross-validation,
OOF scoring and cold replay with a synthetic host, see the
[opaque input contract](https://github.com/GBeurier/dag-ml/blob/main/docs/contracts/OPAQUE_NAMED_INPUTS.md).
