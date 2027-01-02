// Read a workspace of Core with the Go standard library.
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
)

var usage = errors.New(`Usage: read-workspace PROJECT [RUN_ID]
       read-workspace PROJECT RUN_ID --revision REVISION
       read-workspace --workspace-operation PROJECT OPERATION_JSON [--write]`)

func invoke(request any, args ...string) (json.RawMessage, error) {
	input, err := os.CreateTemp("", "nirs4all-*.json")
	if err != nil {
		return nil, err
	}
	defer os.Remove(input.Name())
	err = json.NewEncoder(input).Encode(request)
	closeErr := input.Close()
	if err != nil {
		return nil, err
	}
	if closeErr != nil {
		return nil, closeErr
	}

	cli := os.Getenv("NIRS4ALL_CORE_CLI")
	if cli == "" {
		cli = "nirs4all-core-archive"
	}
	cmd := exec.Command(cli, append(args, "--input", input.Name())...)
	cmd.Stderr = os.Stderr
	return cmd.Output()
}

func workspace(project string, operation any, readOnly bool, revision *int64) (json.RawMessage, error) {
	const schema = "nirs4all.native-workspace.v1"
	request := map[string]any{
		"schema": schema, "read_only": readOnly, "operation": operation,
	}
	if revision != nil {
		request["expected_revision"] = *revision
	}
	data, err := invoke(request, "workspace", "--workspace", project)
	if err != nil {
		return nil, err
	}
	var view struct{ Schema string }
	if err := json.Unmarshal(data, &view); err != nil {
		return nil, err
	}
	if view.Schema != schema {
		return nil, fmt.Errorf("unsupported workspace schema %q", view.Schema)
	}
	return data, nil
}

func inspect(args []string) (json.RawMessage, error) {
	operation := map[string]string{"name": "list"}
	var revision *int64
	if len(args) >= 2 {
		operation = map[string]string{"name": "find_runs", "run": args[1]}
		if len(args) == 4 {
			value, err := strconv.ParseInt(args[3], 10, 64)
			if err != nil || value < 0 {
				return nil, errors.New("expected a nonnegative integer catalog revision")
			}
			revision = &value
		}
	}
	return workspace(args[0], operation, true, revision)
}

func workspaceOperation(project, path string, readOnly bool) (json.RawMessage, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	// Check the operation name without decoding any scientific values.
	var fields struct{ Name string }
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil, fmt.Errorf("invalid workspace operation JSON: %w", err)
	}
	if strings.TrimSpace(fields.Name) == "" {
		return nil, errors.New("expected a workspace operation object with a name")
	}
	return workspace(project, json.RawMessage(raw), readOnly, nil)
}

func run(args []string) (json.RawMessage, error) {
	switch {
	case len(args) >= 3 && args[0] == "--workspace-operation":
		if len(args) == 3 || len(args) == 4 && args[3] == "--write" {
			return workspaceOperation(args[1], args[2], len(args) == 3)
		}
		return nil, usage
	case len(args) > 0 && !strings.HasPrefix(args[0], "--") &&
		(len(args) <= 2 || len(args) == 4 && args[2] == "--revision"):
		return inspect(args)
	default:
		return nil, usage
	}
}

func main() {
	data, err := run(os.Args[1:])
	if err == nil {
		_, err = os.Stdout.Write(data)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		if err == usage {
			os.Exit(2)
		}
		os.Exit(1)
	}
}
