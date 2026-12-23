// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/evaluation"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/simulation"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func seedSimTestRecords(t *testing.T, st store.Store) (string, string, string) {
	t.Helper()
	ctx := context.Background()
	cls := store.ClusterRecord{
		ID:             "cls-sim",
		Name:           "sim-h100",
		Ready:          true,
		K8sVersion:     "v1.31.0-stub",
		InventoryLevel: k8s.InventoryVerified,
		GPUs: []k8s.GPUGroup{
			{Vendor: "nvidia", ResourceName: "nvidia.com/gpu", NodeCount: 2, TotalGPUs: 8, AllocatableGPUs: 8},
		},
		CreatedAt: time.Now().UTC(),
	}
	if err := st.SaveCluster(ctx, cls); err != nil {
		t.Fatalf("save cluster: %v", err)
	}
	fixedDep := store.DeploymentRecord{
		ID:        "dep-fixed",
		Name:      "eval-disagg",
		ClusterID: cls.ID,
		Namespace: "gpuvortex-run-eval-disagg",
		Model:     "Qwen/Qwen3-8B",
		Preset:    "dynamo-disagg",
		Engine:    "vllm",
		Replicas:  2,
		TensorPar: 2,
		Roles: &store.DeploymentRoles{
			Prefill: &store.RoleConfig{Replicas: 1, TensorParallelSize: 2, PipelineParallelSize: 1, DataParallelSize: 1},
			Decode:  &store.RoleConfig{Replicas: 2, TensorParallelSize: 2, PipelineParallelSize: 1, DataParallelSize: 1},
		},
		Status:    "ready",
		CreatedAt: time.Now().UTC(),
	}
	if err := st.SaveDeployment(ctx, fixedDep); err != nil {
		t.Fatalf("save fixed deployment: %v", err)
	}
	autoDep := store.DeploymentRecord{
		ID:          "dep-auto",
		Name:        "eval-autoscaled",
		ClusterID:   cls.ID,
		Namespace:   "gpuvortex-run-eval-auto",
		Model:       "Qwen/Qwen3-8B",
		Preset:      "dynamo-agg",
		Engine:      "vllm",
		Replicas:    1,
		TensorPar:   1,
		Autoscaling: &store.AutoscalingConfig{Enabled: true, MinReplicas: 1, MaxReplicas: 4, TargetMetric: "gpu_cache_usage_perc", TargetValue: 0.8},
		Status:      "ready",
		CreatedAt:   time.Now().UTC(),
	}
	if err := st.SaveDeployment(ctx, autoDep); err != nil {
		t.Fatalf("save autoscaled deployment: %v", err)
	}
	return cls.ID, fixedDep.ID, autoDep.ID
}

func waitForSimulationTerminal(t *testing.T, srv *Server, simID string) map[string]any {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		res, payload := callTool(t, srv, "simulation_get", map[string]any{"simulation_id": simID})
		if res.IsError {
			t.Fatalf("simulation_get polling failed: %+v", payload)
		}
		status, _ := payload["status"].(string)
		if status == simulation.StatusSucceeded || status == simulation.StatusFailed || status == simulation.StatusStopped {
			return payload
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatalf("simulation %s did not reach terminal state in time", simID)
	return nil
}

func TestSimulationToolsWorkflowAnnotationsAndScope(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "sim-mcp.db")
	st, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore: %v", err)
	}
	defer func() { _ = st.Close() }()

	_, fixedDepID, autoDepID := seedSimTestRecords(t, st)
	kc := k8s.NewStubClient()
	runner := simulation.NewStubRunner(st)
	simH := simulation.NewHandler(st, kc, runner, simulation.HandlerOptions{
		SimulationMode: "stub",
	})
	evalH := evaluation.NewHandler(st, evaluation.HandlerOptions{})

	srv := NewServer(Options{
		Store:      st,
		K8s:        kc,
		Profiles:   []string{"simulation"},
		Simulation: simH,
		Evaluation: evalH,
	})

	// Verify annotations for all 5 simulation tools.
	list := srv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`1`),
		Method:  "tools/list",
	}).Result.(ListToolsResult)
	if len(list.Tools) != 5 {
		t.Fatalf("expected 5 simulation tools, got %d", len(list.Tools))
	}
	specs := make(map[string]ToolSpec, len(list.Tools))
	for _, sp := range list.Tools {
		specs[sp.Name] = sp
	}
	if !specs["trace_list"].Annotations.ReadOnlyHint || !specs["trace_list"].Annotations.IdempotentHint || specs["trace_list"].Annotations.DestructiveHint {
		t.Fatalf("unexpected trace_list annotations: %+v", specs["trace_list"].Annotations)
	}
	if specs["simulation_start"].Annotations.DestructiveHint || specs["simulation_start"].Annotations.OpenWorldHint {
		t.Fatalf("unexpected simulation_start annotations: %+v", specs["simulation_start"].Annotations)
	}
	if !specs["simulation_get"].Annotations.ReadOnlyHint || !specs["simulation_get"].Annotations.IdempotentHint {
		t.Fatalf("unexpected simulation_get annotations: %+v", specs["simulation_get"].Annotations)
	}
	if !specs["simulation_stop"].Annotations.DestructiveHint || !specs["simulation_stop"].Annotations.IdempotentHint {
		t.Fatalf("unexpected simulation_stop annotations: %+v", specs["simulation_stop"].Annotations)
	}
	if !specs["evaluation_compare"].Annotations.ReadOnlyHint || !specs["evaluation_compare"].Annotations.IdempotentHint {
		t.Fatalf("unexpected evaluation_compare annotations: %+v", specs["evaluation_compare"].Annotations)
	}

	// 1. trace_list.
	trRes, trPayload := callTool(t, srv, "trace_list", map[string]any{})
	if trRes.IsError || trPayload["count"].(float64) < 1 {
		t.Fatalf("trace_list failed: %+v", trPayload)
	}

	// 2. Evaluation autoscaling gate surfaced with 422 code, field, and hint.
	gateRes, gatePayload := callTool(t, srv, "simulation_start", map[string]any{
		"deployment_id": autoDepID,
		"trace_id":      "chat-short-1k",
	})
	if !gateRes.IsError || gatePayload["code"] != "autoscaling_disabled_for_evaluation" || gatePayload["field"] != "autoscaling" || gatePayload["hint"] == "" {
		t.Fatalf("expected autoscaling_disabled_for_evaluation with field+hint, got %+v", gatePayload)
	}

	// 3. simulation_start run 1 (low concurrency).
	start1Res, start1 := callTool(t, srv, "simulation_start", map[string]any{
		"deployment_id": fixedDepID,
		"trace_id":      "chat-short-1k",
		"concurrency":   4,
		"request_count": 32,
	})
	if start1Res.IsError {
		t.Fatalf("simulation_start run 1 failed: %+v", start1)
	}
	sim1ID := start1["id"].(string)
	run1Compact := waitForSimulationTerminal(t, srv, sim1ID)
	if run1Compact["status"] != simulation.StatusSucceeded || run1Compact["scope"] != "graph" {
		t.Fatalf("unexpected compact run 1: %+v", run1Compact)
	}
	if run1Compact["clientMetrics"] == nil {
		t.Fatalf("expected clientMetrics on compact succeeded run: %+v", run1Compact)
	}
	for _, omitted := range []string{"telemetry_live", "telemetry_post", "forensics"} {
		if _, exists := run1Compact[omitted]; exists {
			t.Fatalf("compact simulation_get must omit %q by default", omitted)
		}
	}

	// 4. Expanded simulation_get with include=[telemetry_live] and include=[telemetry_post, forensics].
	liveRes, livePayload := callTool(t, srv, "simulation_get", map[string]any{
		"simulation_id":  sim1ID,
		"include":        []string{"telemetry_live"},
		"window_seconds": 120,
		"step_seconds":   10,
	})
	if liveRes.IsError || livePayload["telemetry_live"] == nil {
		t.Fatalf("simulation_get telemetry_live failed: %+v", livePayload)
	}
	expRes, expPayload := callTool(t, srv, "simulation_get", map[string]any{
		"simulation_id": sim1ID,
		"include":       []string{"telemetry_post", "forensics"},
	})
	if expRes.IsError {
		t.Fatalf("simulation_get expanded failed: %+v", expPayload)
	}
	telPost, ok := expPayload["telemetry_post"].(map[string]any)
	if !ok {
		t.Fatalf("expected telemetry_post object, got %+v", expPayload)
	}
	graphScope, ok := telPost["graphScope"].(map[string]any)
	if !ok || graphScope["scope"] != "graph" || graphScope["nonAdditiveNote"] == "" {
		t.Fatalf("expected whole-graph graphScope separation, got %+v", telPost["graphScope"])
	}
	if _, ok := telPost["roles"].(map[string]any); !ok {
		t.Fatalf("expected per-role roles map separate from graphScope, got %+v", telPost)
	}
	forensics, ok := expPayload["forensics"].(map[string]any)
	if !ok || forensics["scope"] != "graph" {
		t.Fatalf("expected forensics scope=graph, got %+v", expPayload["forensics"])
	}
	if rawWarns, hasWarns := telPost["warnings"].([]any); hasWarns && len(rawWarns) > 0 {
		w0, ok := rawWarns[0].(map[string]any)
		if !ok || w0["untrustedText"] != true {
			t.Fatalf("expected telemetry warnings wrapped with untrustedText=true, got %+v", rawWarns[0])
		}
	}

	// Reject unknown include values cleanly.
	badIncRes, badInc := callTool(t, srv, "simulation_get", map[string]any{
		"simulation_id": sim1ID,
		"include":       []string{"raw_dump"},
	})
	if !badIncRes.IsError || badInc["code"] != "invalid_argument" || badInc["field"] != "include" {
		t.Fatalf("expected invalid_argument(include), got %+v", badInc)
	}

	// 5. simulation_start run 2 (higher concurrency) + evaluation_compare.
	start2Res, start2 := callTool(t, srv, "simulation_start", map[string]any{
		"deploymentId": fixedDepID,
		"traceId":      "chat-short-1k",
		"concurrency":  16,
		"requestCount": 64,
	})
	if start2Res.IsError {
		t.Fatalf("simulation_start run 2 failed: %+v", start2)
	}
	sim2ID := start2["id"].(string)
	waitForSimulationTerminal(t, srv, sim2ID)

	cmpRes, cmpPayload := callTool(t, srv, "evaluation_compare", map[string]any{
		"simulation_ids": []string{sim1ID, sim2ID},
		"baseline_id":    sim1ID,
		"slo_targets": map[string]any{
			"p95_ttft_ms": 200,
			"p95_tpot_ms": 50,
		},
	})
	if cmpRes.IsError || cmpPayload["scope"] != "graph" || cmpPayload["baselineId"] != sim1ID {
		t.Fatalf("evaluation_compare failed: %+v", cmpPayload)
	}
	runs, ok := cmpPayload["runs"].([]any)
	if !ok || len(runs) != 2 {
		t.Fatalf("expected 2 compared runs, got %+v", cmpPayload["runs"])
	}

	// 6. simulation_stop on delayed active run + idempotent second stop.
	runner.SetStepDelay(250 * time.Millisecond)
	actRes, actPayload := callTool(t, srv, "simulation_start", map[string]any{
		"deployment_id": fixedDepID,
		"trace_id":      "rag-shared-prefix-4k",
	})
	if actRes.IsError {
		t.Fatalf("simulation_start active run failed: %+v", actPayload)
	}
	actID := actPayload["id"].(string)
	stop1Res, stop1 := callTool(t, srv, "simulation_stop", map[string]any{"simulation_id": actID})
	if stop1Res.IsError || stop1["status"] != simulation.StatusStopped {
		t.Fatalf("simulation_stop failed: %+v", stop1)
	}
	fd, ok := stop1["failureDetail"].(map[string]any)
	if !ok || fd["untrustedText"] != true {
		t.Fatalf("expected failureDetail wrapped with untrustedText=true, got %+v", stop1["failureDetail"])
	}
	stop2Res, stop2 := callTool(t, srv, "simulation_stop", map[string]any{"simulation_id": actID})
	if stop2Res.IsError || stop2["status"] != simulation.StatusStopped {
		t.Fatalf("idempotent simulation_stop failed: %+v", stop2)
	}
}

func TestSimulationUnavailableErrorsRedactionAndSecrets(t *testing.T) {
	st := store.NewMemoryStore()
	_, fixedDepID, _ := seedSimTestRecords(t, st)
	kc := k8s.NewStubClient()

	// UnavailableRunner maps to structured unavailable error.
	unavailRunner := simulation.NewUnavailableRunner("in-cluster runner unreachable token=hf_LeakInRunnerError12345")
	unavailH := simulation.NewHandler(st, kc, unavailRunner, simulation.HandlerOptions{SimulationMode: "incluster"})
	srv := NewServer(Options{
		Store:      st,
		K8s:        kc,
		Profiles:   []string{"simulation"},
		Simulation: unavailH,
	})
	uRes, uPayload := callTool(t, srv, "simulation_start", map[string]any{
		"deployment_id": fixedDepID,
		"trace_id":      "chat-short-1k",
	})
	if !uRes.IsError || uPayload["code"] != "unavailable" || uPayload["field"] != "runner" {
		t.Fatalf("expected unavailable runner error, got %+v", uPayload)
	}
	if strings.Contains(uRes.Content[0].Text, "hf_LeakInRunnerError12345") {
		t.Fatalf("runner error leaked secret: %s", uRes.Content[0].Text)
	}

	// Secret in failureDetail is redacted and wrapped as untrustedText.
	leakyRun := store.SimulationRun{
		ID:            "sim-leaky",
		DeploymentID:  fixedDepID,
		ClusterID:     "cls-sim",
		Namespace:     "gpuvortex-run-eval-disagg",
		Status:        simulation.StatusFailed,
		FailureDetail: "pod crash Authorization: Bearer supersecretvalue123456",
		Artifacts:     []string{},
		CreatedAt:     time.Now().UTC(),
	}
	if err := st.CreateSimulationRun(context.Background(), leakyRun); err != nil {
		t.Fatalf("seed leaky run: %v", err)
	}
	gRes, gPayload := callTool(t, srv, "simulation_get", map[string]any{"id": leakyRun.ID})
	if gRes.IsError {
		t.Fatalf("simulation_get leaky run failed: %+v", gPayload)
	}
	if strings.Contains(gRes.Content[0].Text, "supersecretvalue123456") {
		t.Fatalf("simulation_get leaked secret: %s", gRes.Content[0].Text)
	}
	fd := gPayload["failureDetail"].(map[string]any)
	if fd["untrustedText"] != true {
		t.Fatalf("expected untrustedText=true on failureDetail, got %+v", fd)
	}

	// evaluation_compare validation cases.
	for name, args := range map[string]map[string]any{
		"empty":     {"simulation_ids": []string{}},
		"duplicate": {"simulation_ids": []string{leakyRun.ID, leakyRun.ID}},
		"baseline":  {"simulation_ids": []string{leakyRun.ID}, "baseline_id": "sim-other"},
		"slo":       {"simulation_ids": []string{leakyRun.ID}, "slo_targets": map[string]any{"p95_ttft_ms": -10}},
	} {
		res, payload := callTool(t, srv, "evaluation_compare", args)
		if !res.IsError || payload["code"] == "" || payload["field"] == "" {
			t.Fatalf("evaluation_compare(%s) expected structured error, got %+v", name, payload)
		}
	}

	// secret_in_argument across simulation tools.
	for _, tc := range []struct {
		name string
		args map[string]any
	}{
		{"simulation_start", map[string]any{"deployment_id": fixedDepID, "target_url": "https://user:pass@example.com"}},
		{"simulation_get", map[string]any{"simulation_id": "hf_SecretTokenInArg12345"}},
		{"simulation_stop", map[string]any{"simulation_id": "sk-1234567890abcdefghij"}},
		{"evaluation_compare", map[string]any{"simulation_ids": []string{"gv-tok-0123456789abcdef.SecretPayload1234567890abcdef"}}},
	} {
		res, payload := callTool(t, srv, tc.name, tc.args)
		if !res.IsError || payload["code"] != ErrCodeSecretInArgument {
			t.Fatalf("%s expected secret_in_argument, got %+v", tc.name, payload)
		}
	}
}
