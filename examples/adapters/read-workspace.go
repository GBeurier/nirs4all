// Read a Core project or run a native workflow with the Go standard library.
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

var usage = errors.New(`Usage: read-workspace PROJECT [RUN_ID [--plan]]
       read-workspace PROJECT RUN_ID --revision REVISION
       read-workspace --workspace-operation PROJECT OPERATION_JSON [--write]
       read-workspace --portable RECIPE DATA
       read-workspace --portable-yaml RECIPE DATA
       read-workspace --fit RUN_ID TRAIN PIPELINE POLICIES DESTINATION
       read-workspace --load MODEL
       read-workspace --predict RUN_ID MODEL DATA
       read-workspace --retrain RUN_ID MODEL TRAIN DESTINATION`)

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
		operation = map[string]string{"name": "query", "run_id": args[1]}
		if len(args) == 3 {
			operation["name"] = "plan_installations"
		}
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

func execute(command, runID string, files map[string]string, options ...string) (json.RawMessage, error) {
	library := os.Getenv("N4M_LIBRARY_PATH")
	if library == "" {
		return nil, errors.New("set N4M_LIBRARY_PATH for native execution")
	}
	// Keep identities, array ranks and large integers in their original JSON types.
	request := map[string]json.RawMessage{}
	for key, path := range files {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		request[key] = raw
	}
	args := []string{command, "--methods-library", library}
	if command == "portable-pipeline-run" {
		request["schema_version"] = json.RawMessage("1")
	} else {
		args = append(args, "--run-id", runID)
	}
	return invoke(request, append(args, options...)...)
}

func save(command, runID, destination string, files map[string]string) (json.RawMessage, error) {
	model, err := execute(command, runID, files)
	if err != nil {
		return nil, err
	}
	// Core validates the fitted model and publishes without overwriting a file.
	return invoke(model, "native-multimodal-export", "--destination", destination)
}

func run(args []string) (json.RawMessage, error) {
	switch {
	case len(args) >= 3 && args[0] == "--workspace-operation":
		if len(args) == 3 || len(args) == 4 && args[3] == "--write" {
			return workspaceOperation(args[1], args[2], len(args) == 3)
		}
		return nil, usage
	case len(args) == 3 && args[0] == "--portable":
		return execute("portable-pipeline-run", "", map[string]string{"definition": args[1], "dataset": args[2]})
	case len(args) == 3 && args[0] == "--portable-yaml":
		return execute("portable-pipeline-run", "", map[string]string{"dataset": args[2]}, "--definition-yaml", args[1])
	case len(args) == 6 && args[0] == "--fit":
		return save("native-multimodal-run", args[1], args[5], map[string]string{
			"dataset": args[2], "pipeline": args[3], "source_policies": args[4],
		})
	case len(args) == 2 && args[0] == "--load":
		raw, err := os.ReadFile(args[1])
		if err != nil {
			return nil, err
		}
		return invoke(json.RawMessage(raw), "native-multimodal-load")
	case len(args) == 4 && args[0] == "--predict":
		return execute("native-multimodal-predict", args[1], map[string]string{"model": args[2], "dataset": args[3]})
	case len(args) == 5 && args[0] == "--retrain":
		return save("native-multimodal-retrain", args[1], args[4], map[string]string{"model": args[2], "dataset": args[3]})
	case len(args) > 0 && !strings.HasPrefix(args[0], "--") &&
		(len(args) <= 2 || len(args) == 3 && args[2] == "--plan" || len(args) == 4 && args[2] == "--revision"):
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
