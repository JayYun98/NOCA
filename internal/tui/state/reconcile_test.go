// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package state

import (
	"context"
	"testing"
	"time"
)

// A harness task that is still running on the sandbox after a TUI restart must
// be re-discovered ("adopted") so it shows as running again and can be tracked
// to completion / stopped — instead of being invisible while still blocking new
// task starts on that target.
func TestRuntimeReconcileAdoptsRunningHarnessTask(t *testing.T) {
	statuses := make(chan string, 1)
	statuses <- "running"
	backend := &fakeRuntimeBackend{
		refreshFn: func(context.Context) (LifecycleSnapshot, error) {
			return LifecycleSnapshot{
				Sandboxes:   []Sandbox{{ID: "sbx-live", Name: "sbx-live", State: SandboxReady}},
				ActiveTasks: []ActiveTaskInfo{{SandboxID: "sbx-live", TaskID: "task-abc", State: "running"}},
			}, nil
		},
		operationFn: func(_ context.Context, op Operation, _ ProgressFunc) (OperationResult, error) {
			switch op.ID {
			case "task.status":
				state := "running"
				select {
				case state = <-statuses:
				default:
				}
				return OperationResult{Output: []byte(`{"state":"` + state + `"}`)}, nil
			default:
				return OperationResult{}, nil
			}
		},
	}
	runtime := NewRuntime(RuntimeOptions{backend: backend})
	runtime.SetTaskPollInterval(25 * time.Millisecond)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go runtime.Run(ctx)

	// The orphaned task is adopted as a live, running row.
	waitForSnapshot(t, runtime, func(s Snapshot) bool {
		return snapshotHasTaskStatus(s, "task-abc", "sbx-live", TaskExecuting, TaskRunning)
	})

	// Re-attached: a live bridge channel exists so the task can be aborted
	// and progress can stream, exactly like a task started this session.
	if runtime.BridgeEvents("task-abc") == nil {
		t.Fatalf("adopted task should expose a live bridge channel for re-attach")
	}

	// The re-attached poller drives the task to terminal once the harness
	// reports completion.
	statuses <- "completed"
	waitForSnapshot(t, runtime, func(s Snapshot) bool {
		return snapshotHasTaskStatus(s, "task-abc", "", TaskDone)
	})
}

func snapshotHasTaskStatus(snapshot Snapshot, runID, sandboxID string, statuses ...TaskStatus) bool {
	for _, task := range snapshot.Tasks {
		if task.RunID != runID || (sandboxID != "" && task.SandboxID != sandboxID) {
			continue
		}
		for _, status := range statuses {
			if task.Status == status {
				return true
			}
		}
	}
	return false
}

// Once a task has a row (including an ended one), reconcile must not resurrect
// it into a second row even if the harness keeps reporting it for a tick.
func TestRuntimeReconcileDoesNotDuplicateTrackedTask(t *testing.T) {
	runtime := NewRuntime(RuntimeOptions{backend: &fakeRuntimeBackend{
		operationFn: func(_ context.Context, _ Operation, _ ProgressFunc) (OperationResult, error) {
			return OperationResult{Output: []byte(`{"state":"running"}`)}, nil
		},
	}})
	runtime.SetTaskPollInterval(time.Hour) // keep adopted pollers idle during the test

	live := LifecycleSnapshot{
		Sandboxes:   []Sandbox{{ID: "sbx-live", Name: "sbx-live", State: SandboxReady}},
		ActiveTasks: []ActiveTaskInfo{{SandboxID: "sbx-live", TaskID: "task-abc", State: "running"}},
	}
	runtime.applyLifecycleSnapshot(live)
	runtime.applyLifecycleSnapshot(live)

	count := 0
	for _, task := range runtime.snap.Tasks {
		if task.RunID == "task-abc" {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("reconcile created %d rows for task-abc, want exactly 1", count)
	}
}

// CLIBackend.Refresh reports the active harness task for ready sandboxes so the
// runtime can re-attach to tasks that survive a TUI restart.
func TestCLIBackendRefreshReportsActiveTask(t *testing.T) {
	runner := mappedCommandRunner{
		responses: map[string][]byte{
			"version":                                    []byte("noca 0.3.7\n"),
			"--output json sandbox list":                 []byte(`{"sandboxes":[{"id":"sbx1","name":"sbx1","state":"ready"}],"bindings":[]}`),
			"--output json vm list":                      []byte(`{"vms":[]}`),
			"--output json router status":                []byte(`{"healthy":true,"listen":":8090","metrics":[],"provider_stats":{},"route_metrics":{},"recent":[]}`),
			"--output json router provider list":         []byte(`{"providers":[]}`),
			"--output json router route list":            []byte(`{"routes":[]}`),
			"--output json task list sbx1 --active-only": []byte(`{"tasks":[{"task_id":"t-running","state":"running","original_query":"survey the desktop"}]}`),
		},
	}
	backend := &CLIBackend{Commands: runner}

	snap, err := backend.Refresh(context.Background())
	if err != nil {
		t.Fatalf("Refresh() error = %v", err)
	}
	if len(snap.ActiveTasks) != 1 {
		t.Fatalf("ActiveTasks len = %d, want 1: %#v", len(snap.ActiveTasks), snap.ActiveTasks)
	}
	got := snap.ActiveTasks[0]
	if got.SandboxID != "sbx1" || got.TaskID != "t-running" || got.State != "running" || got.Query != "survey the desktop" {
		t.Fatalf("ActiveTasks[0] = %#v, want sbx1/t-running/running", got)
	}
}

// A sandbox with no active harness task (only terminal ones) must not produce a
// phantom running row.
func TestCLIBackendRefreshIgnoresTerminalTasks(t *testing.T) {
	runner := mappedCommandRunner{
		responses: map[string][]byte{
			"version":                                    []byte("noca 0.3.7\n"),
			"--output json sandbox list":                 []byte(`{"sandboxes":[{"id":"sbx1","name":"sbx1","state":"ready"}],"bindings":[]}`),
			"--output json vm list":                      []byte(`{"vms":[]}`),
			"--output json router status":                []byte(`{"healthy":true,"listen":":8090","metrics":[],"provider_stats":{},"route_metrics":{},"recent":[]}`),
			"--output json router provider list":         []byte(`{"providers":[]}`),
			"--output json router route list":            []byte(`{"routes":[]}`),
			"--output json task list sbx1 --active-only": []byte(`{"tasks":[{"task_id":"t-done","state":"completed"}]}`),
		},
	}
	backend := &CLIBackend{Commands: runner}

	snap, err := backend.Refresh(context.Background())
	if err != nil {
		t.Fatalf("Refresh() error = %v", err)
	}
	if len(snap.ActiveTasks) != 0 {
		t.Fatalf("ActiveTasks len = %d, want 0: %#v", len(snap.ActiveTasks), snap.ActiveTasks)
	}
}

func TestCLIBackendRefreshIgnoresPausedTaskStoppedByOperator(t *testing.T) {
	runner := mappedCommandRunner{
		responses: map[string][]byte{
			"version":                                    []byte("noca 0.3.7\n"),
			"--output json sandbox list":                 []byte(`{"sandboxes":[{"id":"sbx1","name":"sbx1","state":"ready"}],"bindings":[]}`),
			"--output json vm list":                      []byte(`{"vms":[]}`),
			"--output json router status":                []byte(`{"healthy":true,"listen":":8090","metrics":[],"provider_stats":{},"route_metrics":{},"recent":[]}`),
			"--output json router provider list":         []byte(`{"providers":[]}`),
			"--output json router route list":            []byte(`{"routes":[]}`),
			"--output json task list sbx1 --active-only": []byte(`{"tasks":[{"task_id":"t-stopped","state":"paused","reason":"stopped"}]}`),
		},
	}
	backend := &CLIBackend{Commands: runner}

	snap, err := backend.Refresh(context.Background())
	if err != nil {
		t.Fatalf("Refresh() error = %v", err)
	}
	if len(snap.ActiveTasks) != 0 {
		t.Fatalf("ActiveTasks len = %d, want 0: %#v", len(snap.ActiveTasks), snap.ActiveTasks)
	}
}
