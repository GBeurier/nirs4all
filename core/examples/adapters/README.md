# Go process adapter

[read-workspace.go](read-workspace.go) uses the Go standard library and an
installed Core CLI. Set `NIRS4ALL_CORE_CLI` to the trusted executable or put
`nirs4all-core-archive` on PATH. It writes only with `--write`.

```sh
go build -o ./client examples/adapters/read-workspace.go
./client PROJECT
./client PROJECT RUN_ID
./client --workspace-operation PROJECT operation.json
```

Errors go to stderr with a nonzero status. Any other command of the CLI can be called in
the same way.

The [installed exchange](../../docs/PARITY.md) covers the four SDKs. Go is an example of a CLI client.
