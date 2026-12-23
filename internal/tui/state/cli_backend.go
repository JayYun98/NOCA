// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package state

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/charmbracelet/x/ansi"
)

type CLIBackend struct {
	Commands         commandRunner
	ConfigFile       string
	ConfigFileOrigin string
}

func NewCLIBackendRunner() *CLIBackend {
	return &CLIBackend{}
}

func NewCLIBackend(binary string, baseArgs []string) *CLIBackend {
	configFile, configOrigin := configFileFromBaseArgs(baseArgs)
	return &CLIBackend{
		Commands: subprocessCommandRunner{
			Binary:   binary,
			BaseArgs: append([]string{}, baseArgs...),
		},
		ConfigFile:       configFile,
		ConfigFileOrigin: configOrigin,
	}
}

func (b *CLIBackend) Refresh(ctx context.Context) (LifecycleSnapshot, error) {
	if err := ctx.Err(); err != nil {
		return LifecycleSnapshot{}, err
	}
	if b == nil || b.Commands == nil {
		return LifecycleSnapshot{}, errors.New("CLI command runner is not configured")
	}

	build := b.cliBuild(ctx)
	gateway := b.cliGatewayStatus(ctx)
	sandboxResp, vmResp, err := b.lifecycleRecords(ctx)
	if err != nil {
		return LifecycleSnapshot{}, err
	}
	routerSnap, err := b.routerSnapshot(ctx)
	if err != nil {
		routerSnap = LifecycleSnapshot{
			Router:       "status unavailable",
			AuthStatus:   "unknown",
			RouterHealth: err.Error(),
		}
	}

	snap := b.snapshotFromCLIRecords(ctx, sandboxResp, vmResp, build, gateway)
	applyRouterLifecycleSnapshot(&snap, routerSnap)
	snap.Config = b.effectiveConfig(snap)
	return snap, nil
}

func (b *CLIBackend) cliBuild(ctx context.Context) string {
	raw, err := b.runCLI(ctx, nil, "version")
	if err != nil {
		return ""
	}
	return parseCLIVersion(raw)
}

func (b *CLIBackend) cliGatewayStatus(ctx context.Context) string {
	raw, err := b.runCLI(ctx, nil, "gateway", "status")
	if err == nil {
		return parseGatewayStatus(raw)
	}
	switch {
	case isGatewayStartingError(err):
		return "starting"
	case isGatewayConnectionRefusedError(err):
		return "stopped"
	case isNoActiveGatewayError(err):
		return "not configured"
	default:
		return ""
	}
}

func (b *CLIBackend) lifecycleRecords(ctx context.Context) (cliSandboxListResponse, cliVMListResponse, error) {
	var sandboxes cliSandboxListResponse
	if err := b.runCLIJSON(ctx, nil, &sandboxes, "sandbox", "list"); err != nil && !isInactiveGatewayError(err) {
		return sandboxes, cliVMListResponse{}, err
	}
	var vms cliVMListResponse
	if err := b.runCLIJSON(ctx, nil, &vms, "vm", "list"); err != nil {
		return sandboxes, vms, err
	}
	return sandboxes, vms, nil
}

func (b *CLIBackend) snapshotFromCLIRecords(ctx context.Context, sandboxResp cliSandboxListResponse, vmResp cliVMListResponse, build, gateway string) LifecycleSnapshot {
	snap := LifecycleSnapshot{
		Sandboxes: make([]Sandbox, 0, len(sandboxResp.Sandboxes)),
		BYOVMs:    make([]BYOVM, 0, len(vmResp.VMs)),
		Bindings:  make([]Binding, 0, len(sandboxResp.Bindings)),
		Build:     build,
		Gateway:   gateway,
	}
	for _, record := range sandboxResp.Sandboxes {
		sb := sandboxRecordToState(record)
		snap.Sandboxes = append(snap.Sandboxes, sb)
		if sb.State == SandboxReady {
			if info := b.activeTaskForSandbox(ctx, sb.ID); info != nil {
				snap.ActiveTasks = append(snap.ActiveTasks, *info)
			}
		}
	}
	for _, record := range vmResp.VMs {
		snap.BYOVMs = append(snap.BYOVMs, cliVMRecordToState(record))
	}
	for _, binding := range sandboxResp.Bindings {
		snap.Bindings = append(snap.Bindings, Binding{
			SandboxID: binding.SandboxID,
			VMID:      binding.VMID,
			Role:      BindingRole(binding.Role),
			Since:     binding.Since,
			Status:    BindingActive,
		})
	}
	return snap
}

func applyRouterLifecycleSnapshot(snap *LifecycleSnapshot, routerSnap LifecycleSnapshot) {
	snap.Providers = routerSnap.Providers
	snap.Routes = routerSnap.Routes
	snap.Metrics = routerSnap.Metrics
	snap.RouteMetrics = routerSnap.RouteMetrics
	snap.Recent = routerSnap.Recent
	snap.Router = routerSnap.Router
	snap.AuthStatus = routerSnap.AuthStatus
	snap.RouterHealth = routerSnap.RouterHealth
}

// activeTaskForSandbox asks the CLI for the harness task list on a target and
// returns the first task in an active state, or nil. It is best-effort: a
// missing or unreachable harness (or any decode error) yields nil rather than
// failing the whole refresh.
func (b *CLIBackend) activeTaskForSandbox(ctx context.Context, sandboxID string) *ActiveTaskInfo {
	var resp cliTaskListResponse
	if err := b.runCLIJSON(ctx, nil, &resp, "task", "list", sandboxID, "--active-only"); err != nil {
		return nil
	}
	for _, task := range resp.Tasks {
		if isActiveHarnessState(task.State, task.Reason) {
			return &ActiveTaskInfo{
				SandboxID: sandboxID,
				TaskID:    task.TaskID,
				State:     task.State,
				Query:     task.OriginalQuery,
			}
		}
	}
	return nil
}

func isActiveHarnessState(state, reason string) bool {
	state = strings.ToLower(strings.TrimSpace(state))
	reason = strings.ToLower(strings.TrimSpace(reason))
	if state == "paused" && reason == "stopped" {
		return false
	}
	switch state {
	case "starting", "running", "awaiting_feedback", "paused":
		return true
	default:
		return false
	}
}

func parseCLIVersion(raw []byte) string {
	fields := strings.Fields(strings.TrimSpace(string(raw)))
	if len(fields) >= 2 && fields[0] == "noca" {
		return fields[1]
	}
	return ""
}

func parseGatewayStatus(raw []byte) string {
	text := strings.TrimSpace(ansi.Strip(string(raw)))
	if text == "" {
		return ""
	}
	for _, line := range strings.Split(text, "\n") {
		label, value, ok := strings.Cut(strings.TrimSpace(line), ":")
		if !ok || !strings.EqualFold(strings.TrimSpace(label), "status") {
			continue
		}
		if status := strings.ToLower(strings.TrimSpace(value)); status != "" {
			return status
		}
	}
	if strings.Contains(strings.ToLower(text), "no gateway configured") {
		return "not configured"
	}
	return ""
}

func isNoActiveGatewayError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "no active gateway") || strings.Contains(msg, "no gateway metadata found")
}

func isGatewayConnectionRefusedError(err error) bool {
	if err == nil {
		return false
	}
	return strings.Contains(strings.ToLower(err.Error()), "connection refused")
}

func isGatewayStartingError(err error) bool {
	if err == nil {
		return false
	}
	return strings.Contains(strings.ToLower(err.Error()), "tls handshake eof")
}

func isInactiveGatewayError(err error) bool {
	return isNoActiveGatewayError(err) || isGatewayConnectionRefusedError(err) || isGatewayStartingError(err)
}

type cliSandboxListResponse struct {
	Sandboxes []cliSandboxRecord `json:"sandboxes"`
	Bindings  []cliBindingRecord `json:"bindings"`
}

type cliSandboxRecord struct {
	ID               string    `json:"id"`
	Name             string    `json:"name"`
	State            string    `json:"state"`
	Interface        string    `json:"interface"`
	Image            string    `json:"image"`
	Region           string    `json:"region"`
	Gateway          string    `json:"gateway"`
	SandboxPackage   string    `json:"sandbox_package"`
	OpenShellVersion string    `json:"openshell_version"`
	AgentVersion     string    `json:"agent_version"`
	ParserEnabled    bool      `json:"parser_enabled"`
	Agent            string    `json:"agent"`
	AgentRuntime     string    `json:"agent_runtime"`
	LastError        string    `json:"last_error"`
	VCPUs            int       `json:"vcpus"`
	RAMGi            int       `json:"ram_gib"`
	DiskGi           int       `json:"disk_gib"`
	BridgePort       int       `json:"bridge_port"`
	CreatedAt        time.Time `json:"created_at"`
	UpdatedAt        time.Time `json:"updated_at"`
	StateEntered     time.Time `json:"state_entered"`
	LastRefreshAt    time.Time `json:"last_refresh_at"`
}

type cliTaskListResponse struct {
	Tasks []cliHarnessTask `json:"tasks"`
}

type cliHarnessTask struct {
	TaskID        string `json:"task_id"`
	State         string `json:"state"`
	Reason        string `json:"reason"`
	OriginalQuery string `json:"original_query"`
}

type cliBindingRecord struct {
	SandboxID string    `json:"sandbox_id"`
	VMID      string    `json:"vm_id"`
	Role      string    `json:"role"`
	Since     time.Time `json:"since"`
}

type cliVMListResponse struct {
	VMs []cliVMRecord `json:"vms"`
}

type cliVMRecord struct {
	ID          string    `json:"id"`
	Kind        string    `json:"kind"`
	DisplayName string    `json:"display_name"`
	Address     string    `json:"address"`
	Port        int       `json:"port"`
	Username    string    `json:"username"`
	OS          string    `json:"os"`
	Status      string    `json:"status"`
	CreatedAt   time.Time `json:"created_at"`
	UpdatedAt   time.Time `json:"updated_at"`
}

func sandboxRecordToState(record cliSandboxRecord) Sandbox {
	createdAt := firstTime(record.CreatedAt, record.UpdatedAt)
	return Sandbox{
		ID:           record.ID,
		Name:         firstNonEmpty(record.Name, record.ID),
		Interface:    firstNonEmpty(record.Interface, "regular"),
		Region:       firstNonEmpty(record.Region, "local"),
		Image:        firstNonEmpty(record.Image, record.SandboxPackage, "managed"),
		Gateway:      firstNonEmpty(record.Gateway, "openshell"),
		State:        sandboxState(record.State),
		LastError:    record.LastError,
		AgentVersion: firstNonEmpty(record.AgentVersion, record.OpenShellVersion),
		VCPUs:        firstPositive(record.VCPUs, 8),
		RAMGi:        firstPositive(record.RAMGi, 16),
		DiskGi:       firstPositive(record.DiskGi, 80),
		BridgePort:   firstPositive(record.BridgePort, 8765),
		CreatedAt:    createdAt,
		StateEntered: firstTime(record.StateEntered, record.LastRefreshAt, record.UpdatedAt, createdAt),
	}
}

func firstPositive(values ...int) int {
	for _, value := range values {
		if value > 0 {
			return value
		}
	}
	return 0
}

func sandboxState(raw string) SandboxState {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "ready", "running", "created", "":
		return SandboxReady
	case "pulling":
		return SandboxPulling
	case "bootstrapping":
		return SandboxBootstrapping
	case "destroying":
		return SandboxDestroying
	case "failed", "missing":
		return SandboxFailed
	default:
		return SandboxProvisioning
	}
}

func cliVMRecordToState(record cliVMRecord) BYOVM {
	updatedAt := firstTime(record.UpdatedAt, record.CreatedAt)
	out := BYOVM{
		ID:           firstNonEmpty(record.ID, record.DisplayName),
		Name:         firstNonEmpty(record.DisplayName, record.ID),
		Host:         record.Address,
		Port:         vmPort(record.Port),
		User:         record.Username,
		KeyPath:      "(password auth)",
		SSH:          SSHUnknown,
		Agent:        AgentInstalling,
		Caps:         []string{"computer_use", "browser_use", "terminal_use"},
		LastSeen:     updatedAt,
		StateEntered: updatedAt,
	}
	switch strings.ToLower(strings.TrimSpace(record.Status)) {
	case "ready":
		out.SSH = SSHUp
		out.Agent = AgentInstalled
	case "stopped", "unreachable":
		out.SSH = SSHDown
		out.Agent = AgentFailed
	}
	return out
}
