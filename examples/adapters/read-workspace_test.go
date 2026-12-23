package main

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
)

func TestWorkspaceExperimentRevision(t *testing.T) {
	fixture := os.Getenv("NIRS4ALL_EXPERIMENT_FIXTURE")
	if fixture == "" || os.Getenv("NIRS4ALL_CORE_CLI") == "" {
		t.Skip("set NIRS4ALL_EXPERIMENT_FIXTURE and NIRS4ALL_CORE_CLI")
	}
	var projection struct {
		Manifest struct {
			RunID     string          `json:"run_id"`
			HostRefit json.RawMessage `json:"host_refit"`
		}
	}
	opened := filepath.Join(t.TempDir(), "results.json")
	err := exec.Command(os.Getenv("NIRS4ALL_CORE_CLI"), "experiment-open", "--input", fixture, "--output", opened).Run()
	if err != nil {
		t.Fatal(err)
	}
	original, err := os.ReadFile(opened)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(original, &projection); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	project, backup := filepath.Join(dir, "project"), filepath.Join(dir, "backup")
	call := func(project string, operation map[string]any, readOnly bool, revision *int64) json.RawMessage {
		t.Helper()
		result, err := workspace(project, operation, readOnly, revision)
		if err != nil {
			t.Fatal(err)
		}
		return result
	}
	decode := func(data json.RawMessage, target any) {
		t.Helper()
		if err := json.Unmarshal(data, target); err != nil {
			t.Fatal(err)
		}
	}
	var catalog struct {
		WorkspaceID string `json:"workspace_id"`
		Revision    int64
		Result      struct {
			Runs []struct {
				Members map[string]struct{ SHA256 string }
			}
		}
	}
	decode(call(project, map[string]any{"name": "create", "project_id": "experiment"}, false, nil), &catalog)
	initial := catalog.Revision
	operation := map[string]any{"name": "import_experiment", "artifact": fixture}
	if len(projection.Manifest.HostRefit) != 0 && string(projection.Manifest.HostRefit) != "null" {
		operation["name"] = "import_host_experiment"
		operation["workspace_id"] = catalog.WorkspaceID
	}
	call(project, operation, false, &initial)
	decode(call(project, map[string]any{"name": "list"}, true, nil), &catalog)
	if len(catalog.Result.Runs) != 1 {
		t.Fatal("expected one closed experiment")
	}
	call(project, map[string]any{"name": "backup", "destination": backup}, true, &catalog.Revision)
	if err := os.RemoveAll(project); err != nil {
		t.Fatal(err)
	}
	members := catalog.Result.Runs[0].Members
	model, exists := members["host_state"]
	if !exists {
		model = members["model.n4a"]
	}
	if model.SHA256 == "" {
		t.Fatal("fixture must retain a fitted model")
	}
	if err := os.Remove(filepath.Join(backup, "objects", model.SHA256)); err != nil {
		t.Fatal(err)
	}
	pinned := []string{backup, projection.Manifest.RunID, "--revision", strconv.FormatInt(catalog.Revision, 10)}
	response, err := run(pinned)
	if err != nil {
		t.Fatal(err)
	}
	var receipt struct {
		WorkspaceID string `json:"workspace_id"`
		Revision    int64
		Result      json.RawMessage
	}
	decode(response, &receipt)
	var expected, actual bytes.Buffer
	if err := json.Compact(&expected, original); err != nil {
		t.Fatal(err)
	}
	if err := json.Compact(&actual, receipt.Result); err != nil {
		t.Fatal(err)
	}
	if receipt.WorkspaceID != catalog.WorkspaceID || receipt.Revision != catalog.Revision ||
		!bytes.Equal(actual.Bytes(), expected.Bytes()) {
		t.Fatal("query must preserve the workspace revision and exact experiment projection")
	}
	pinned[3] = strconv.FormatInt(initial, 10)
	if stale, err := run(pinned); err == nil || len(stale) != 0 {
		t.Fatal("stale revision must refuse without a result")
	}
}
