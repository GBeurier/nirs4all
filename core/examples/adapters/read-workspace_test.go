package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

// NIRS4ALL_RESULTS_FIXTURE is a folder of results with one run, as `run --destination` writes it.
func TestWorkspaceRunRevision(t *testing.T) {
	fixture := os.Getenv("NIRS4ALL_RESULTS_FIXTURE")
	if fixture == "" || os.Getenv("NIRS4ALL_CORE_CLI") == "" {
		t.Skip("set NIRS4ALL_RESULTS_FIXTURE and NIRS4ALL_CORE_CLI")
	}
	project := filepath.Join(t.TempDir(), "project")
	call := func(operation map[string]any, target any) {
		t.Helper()
		response, err := workspace(project, operation, false, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(response, target); err != nil {
			t.Fatal(err)
		}
	}
	type entry struct {
		RunID string `json:"run_id"`
	}
	var created struct{ Revision int64 }
	call(map[string]any{"name": "create", "project_id": "results"}, &created)
	var added struct {
		Revision int64
		Result   struct{ Runs []entry }
	}
	call(map[string]any{"name": "add", "folder": fixture}, &added)
	if len(added.Result.Runs) != 1 {
		t.Fatal("expected one run")
	}
	pinned := []string{project, added.Result.Runs[0].RunID, "--revision", strconv.FormatInt(added.Revision, 10)}
	response, err := run(pinned)
	if err != nil {
		t.Fatal(err)
	}
	var found struct {
		Revision int64
		Result   []entry
	}
	if err := json.Unmarshal(response, &found); err != nil {
		t.Fatal(err)
	}
	if found.Revision != added.Revision || len(found.Result) != 1 || found.Result[0] != added.Result.Runs[0] {
		t.Fatal("the reader must give the run at the revision that was asked")
	}
	pinned[3] = strconv.FormatInt(created.Revision, 10)
	if stale, err := run(pinned); err == nil || len(stale) != 0 {
		t.Fatal("stale revision must refuse without a result")
	}
}
