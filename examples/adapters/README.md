# Go process adapter

[read-workspace.go](read-workspace.go) uses the Go standard library and an
installed Core CLI. Set `NIRS4ALL_CORE_CLI` to the trusted executable or put
`nirs4all-core-archive` on PATH. The workspace operations are read-only.
Native execution also requires a compatible `N4M_LIBRARY_PATH`.

```sh
go build -o ./client examples/adapters/read-workspace.go
./client PROJECT
./client PROJECT RUN_ID
./client PROJECT RUN_ID --plan

./client --portable conformance/scenarios/data/portable_methods_pipeline.json dense.json
./client --portable-yaml conformance/scenarios/data/portable_methods_pipeline.yaml dense.json
./client --fit run:go train.json pipeline.json policies.json model.json
./client --load model.json
./client --predict run:cold model.json predict.json
./client --retrain run:new model.json train.json retrained.json
```

Use `--portable` for JSON or `--portable-yaml` for UTF-8 YAML. Both take
a dense JSON dataset with `X`, `y` and optional sample IDs. The Go client
forwards the YAML path directly to Core. The multimodal commands use IO dataset
records, the native pipeline and source policies. Fit and retrain export to
a **new** file. Load validates a saved model without fitting. Predict takes
target-free data and returns the owner JSON, including prediction identities
and lineage. Errors go to stderr with nonzero status.

The Core CLI accepts `--definition-yaml PATH` on `portable-pipeline-expand`,
`portable-pipeline-plan` and `portable-pipeline-run`. The request passed to
`--input` stays JSON. Omit its `definition` field when supplying the YAML
file. Combining both forms fails even when `definition` is null. The option
selects the decoder regardless of filename. Without it, supply the existing
structured JSON `definition`.

```sh
printf '%s\n' '{"schema_version":1}' > plan-request.json
nirs4all-core-archive portable-pipeline-plan --input plan-request.json \
  --definition-yaml conformance/scenarios/data/portable_methods_pipeline.yaml
```

The [installed exchange](../../docs/PARITY.md) covers the four SDKs. Go is an example of a CLI client.
