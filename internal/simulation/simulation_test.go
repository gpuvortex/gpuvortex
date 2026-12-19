// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"errors"
	"net/http"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func seedClusterAndDeployment(t *testing.T, st store.Store, preset string, autoscaling *store.AutoscalingConfig) (store.ClusterRecord, store.DeploymentRecord) {
	t.Helper()
	ctx := context.Background()
	now := time.Now().UTC()
	cls := store.ClusterRecord{
		ID:        "cls-sim",
		Name:      "h100-sim",
		Ready:     true,
		CreatedAt: now,
	}
	if err := st.SaveCluster(ctx, cls); err != nil {
		t.Fatalf("SaveCluster: %v", err)
	}
	dep := store.DeploymentRecord{
		ID:          "dep-sim",
		Name:        "qwen3-eval",
		ClusterID:   cls.ID,
		Namespace:   "gpuvortex-run-qwen3-eval",
		Model:       "Qwen/Qwen3-8B",
		Preset:      preset,
		Engine:      "vllm",
		Replicas:    2,
		TensorPar:   2,
		Autoscaling: autoscaling,
		Status:      "ready",
		EndpointURL: "http://dynamo-frontend.gpuvortex-run-qwen3-eval.svc.cluster.local:8000",
		CreatedAt:   now,
	}
	if err := st.SaveDeployment(ctx, dep); err != nil {
		t.Fatalf("SaveDeployment: %v", err)
	}
	return cls, dep
}

func TestTraceRegistryAndTargetResolution(t *testing.T) {
	traces := ListTraces()
	wantIDs := []string{"chat-short-1k", "rag-shared-prefix-4k", "code-gen-8k", "long-context-16k"}
	if len(traces) != len(wantIDs) {
		t.Fatalf("expected %d built-in traces, got %d", len(wantIDs), len(traces))
	}
	for i, id := range wantIDs {
		if traces[i].ID != id {
			t.Fatalf("expected trace[%d]=%q, got %q", i, id, traces[i].ID)
		}
		got, ok := GetTrace(id)
		if !ok || got.InputTokensMean <= 0 || got.OutputTokensMean <= 0 || got.DefaultConcurrency <= 0 || got.DefaultRequestCount <= 0 {
			t.Fatalf("invalid metadata for trace %q: %+v ok=%v", id, got, ok)
		}
	}
	// Mutating returned copy must not alter built-in registry.
	traces[0].Name = "mutated"
	if orig, _ := GetTrace("chat-short-1k"); orig.Name == "mutated" {
		t.Fatal("ListTraces must return a defensive copy")
	}

	dep := store.DeploymentRecord{Namespace: "gpuvortex-run-qwen3"}
	defaultURL, err := ResolveTargetURL(dep, "")
	if err != nil || defaultURL != "http://dynamo-frontend.gpuvortex-run-qwen3.svc.cluster.local:8000" {
		t.Fatalf("unexpected default target URL: %q err=%v", defaultURL, err)
	}
	overrideURL, err := ResolveTargetURL(dep, "https://gateway.internal:8443/v1/")
	if err != nil || overrideURL != "https://gateway.internal:8443/v1" {
		t.Fatalf("unexpected override target URL: %q err=%v", overrideURL, err)
	}
	for _, bad := range []string{"ftp://host:21", "http://", "http://bad host:8000", "dynamo-frontend:8000"} {
		if _, err := ResolveTargetURL(dep, bad); err == nil {
			t.Fatalf("expected ResolveTargetURL to reject %q", bad)
		}
	}
}

func TestEvaluationAutoscalingGate(t *testing.T) {
	if err := ValidateEvaluationAutoscalingGate(store.DeploymentRecord{}); err != nil {
		t.Fatalf("expected nil autoscaling allowed, got %v", err)
	}
	if err := ValidateEvaluationAutoscalingGate(store.DeploymentRecord{Autoscaling: &store.AutoscalingConfig{Enabled: false}}); err != nil {
		t.Fatalf("expected disabled autoscaling allowed, got %v", err)
	}
	err := ValidateEvaluationAutoscalingGate(store.DeploymentRecord{Autoscaling: &store.AutoscalingConfig{Enabled: true, MinReplicas: 1, MaxReplicas: 4}})
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusUnprocessableEntity || apiErr.Code != "autoscaling_disabled_for_evaluation" {
		t.Fatalf("expected 422 autoscaling_disabled_for_evaluation, got %v", err)
	}
}

func TestParseAIPerfMetricsNestedAndFlat(t *testing.T) {
	nested := []byte(`{
		"time_to_first_token": {"avg": 0.045, "p95": 0.080, "p99": 0.110, "unit": "s"},
		"time_per_output_token": {"avg": 12.5, "p95": 16.0, "p99": 19.2, "unit": "ms"},
		"request_latency": {"avg": 3245.0, "p95": 3890.0, "p99": 4120.0, "unit": "ms"},
		"output_token_throughput": {"avg": 850.5},
		"request_throughput": {"avg": 3.4},
		"request_count": {"avg": 96},
		"error_request_count": {"avg": 4}
	}`)
	m, err := ParseAIPerfMetrics(nested)
	if err != nil {
		t.Fatalf("ParseAIPerfMetrics nested: %v", err)
	}
	if m.TTFTAvgMs != 45 || m.TTFTP95Ms != 80 || m.TPOTAvgMs != 12.5 || m.CompletedRequests != 96 || m.FailedRequests != 4 || m.ErrorRate != 0.04 {
		t.Fatalf("unexpected parsed nested metrics: %+v", m)
	}

	flat := []byte(`{"ttftAvgMs":22.3,"outputThroughputTokSec":999.1,"completedRequests":64,"failedRequests":0,"errorRate":0}`)
	fm, err := ParseAIPerfMetrics(flat)
	if err != nil || fm.TTFTAvgMs != 22.3 || fm.OutputThroughputTokSec != 999.1 {
		t.Fatalf("unexpected parsed flat metrics: %+v err=%v", fm, err)
	}
}

func TestInClusterRunnerSuccessAndGuaranteedCleanup(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	stub := k8s.NewStubClient()
	cls, dep := seedClusterAndDeployment(t, st, "dynamo-disagg", nil)
	trace, _ := GetTrace("rag-shared-prefix-4k")

	dataDir := t.TempDir()
	runner := NewInClusterRunner(st, stub, InClusterOptions{
		AIPerfImage:           "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0",
		DefaultStartupTimeout: 5 * time.Second,
		DataDir:               dataDir,
		PollInterval:          10 * time.Millisecond,
		CleanupTimeout:        2 * time.Second,
	})

	run := SimulationRunRecord{
		ID:           "sim-ok01",
		DeploymentID: dep.ID,
		ClusterID:    cls.ID,
		Namespace:    dep.Namespace,
		Status:       StatusPending,
		Config: SimulationConfig{
			DeploymentID:          dep.ID,
			TraceID:               trace.ID,
			Concurrency:           8,
			RequestCount:          64,
			InputTokens:           trace.InputTokensMean,
			OutputTokens:          trace.OutputTokensMean,
			Streaming:             true,
			TargetURL:             dep.EndpointURL,
			StartupTimeoutSeconds: 5,
		},
		Artifacts: []string{},
		CreatedAt: time.Now().UTC(),
	}
	if err := st.CreateSimulationRun(ctx, run); err != nil {
		t.Fatalf("CreateSimulationRun: %v", err)
	}

	if err := runner.Start(ctx, RunRequest{Run: run, Cluster: cls, Deployment: dep, Trace: trace, StartupTimeout: 5 * time.Second, DataDir: dataDir}); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if err := runner.Wait(ctx, run.ID); err != nil {
		t.Fatalf("Wait: %v", err)
	}

	got, ok, err := st.GetSimulationRun(ctx, run.ID)
	if err != nil || !ok {
		t.Fatalf("GetSimulationRun: ok=%v err=%v", ok, err)
	}
	if got.Status != StatusSucceeded {
		t.Fatalf("expected succeeded, got %s (failureDetail=%q)", got.Status, got.FailureDetail)
	}
	if got.ClientMetrics == nil || got.ClientMetrics.TTFTAvgMs <= 0 || got.ClientMetrics.CompletedRequests != 64 {
		t.Fatalf("expected parsed AIPerf clientMetrics, got %+v", got.ClientMetrics)
	}
	if len(got.Artifacts) != 1 || got.Artifacts[0] != "profile_export_aiperf.json" {
		t.Fatalf("unexpected artifacts: %v", got.Artifacts)
	}
	reqs := stub.RecordedRunnerPodRequests()
	if len(reqs) != 1 || reqs[0].Image != "nvcr.io/nvidia/ai-dynamo/aiperf:0.14.0" || reqs[0].Env["AIPERF_URL"] != dep.EndpointURL {
		t.Fatalf("unexpected runner pod request: %+v", reqs)
	}
	if copied := stub.RecordedCopiedArtifactPods(); len(copied) != 1 {
		t.Fatalf("expected CopyPodArtifacts called once, got %v", copied)
	}
	if deleted := stub.RecordedDeletedPods(); len(deleted) != 1 || deleted[0] != dep.Namespace+"/gv-sim-sim-ok01" {
		t.Fatalf("expected guaranteed DeletePod, got %v", deleted)
	}
}

func TestInClusterRunnerImagePullBackOffAndTimeoutSkipArtifactsAndCleanup(t *testing.T) {
	now := time.Now().UTC()
	cases := []struct {
		name      string
		inject    func(stub *k8s.StubClient, ns string)
		wantToken string
	}{
		{
			name: "ImagePullBackOff",
			inject: func(stub *k8s.StubClient, ns string) {
				stub.InjectRunnerImagePullBackOff(ns, "", "Back-off pulling https://u:pullpw@nvcr.io/img", []k8s.ClusterEvent{
					{Type: "Warning", Reason: "Failed", Message: "err1 Authorization: Bearer evtok1", LastSeen: now.Add(1 * time.Second)},
					{Type: "Warning", Reason: "BackOff", Message: "err2 HF_TOKEN=hf_secrettok123456", LastSeen: now.Add(2 * time.Second)},
					{Type: "Warning", Reason: "ImagePull", Message: "err3 password=evpass3", LastSeen: now.Add(3 * time.Second)},
					{Type: "Warning", Reason: "OldEvent", Message: "should be dropped", LastSeen: now.Add(-1 * time.Minute)},
				})
			},
			wantToken: "ImagePullBackOff",
		},
		{
			name: "StartupTimeout",
			inject: func(stub *k8s.StubClient, ns string) {
				stub.InjectRunnerStartupTimeout(ns, "", []k8s.ClusterEvent{
					{Type: "Warning", Reason: "Scheduling", Message: "insufficient cpu api_key=schedsecret", LastSeen: now.Add(1 * time.Second)},
					{Type: "Normal", Reason: "Pulling", Message: "pulling image", LastSeen: now.Add(2 * time.Second)},
					{Type: "Warning", Reason: "TimeoutEv", Message: "still pending Bearer toktimeout", LastSeen: now.Add(3 * time.Second)},
					{Type: "Normal", Reason: "OldEv", Message: "older event", LastSeen: now.Add(-1 * time.Minute)},
				})
			},
			wantToken: "startup timeout",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			st := store.NewMemoryStore()
			stub := k8s.NewStubClient()
			cls, dep := seedClusterAndDeployment(t, st, "dynamo-agg", nil)
			trace, _ := GetTrace("chat-short-1k")
			tc.inject(stub, dep.Namespace)

			dataDir := t.TempDir()
			runner := NewInClusterRunner(st, stub, InClusterOptions{
				DefaultStartupTimeout: 5 * time.Second,
				DataDir:               dataDir,
				PollInterval:          10 * time.Millisecond,
				CleanupTimeout:        2 * time.Second,
			})
			run := SimulationRunRecord{
				ID:           "sim-" + strings.ToLower(tc.name),
				DeploymentID: dep.ID,
				ClusterID:    cls.ID,
				Namespace:    dep.Namespace,
				Status:       StatusPending,
				Config: SimulationConfig{
					DeploymentID:          dep.ID,
					TraceID:               trace.ID,
					Concurrency:           4,
					RequestCount:          16,
					TargetURL:             dep.EndpointURL,
					StartupTimeoutSeconds: 5,
				},
				Artifacts: []string{},
				CreatedAt: now,
			}
			_ = st.CreateSimulationRun(ctx, run)
			if err := runner.Start(ctx, RunRequest{Run: run, Cluster: cls, Deployment: dep, Trace: trace, StartupTimeout: 5 * time.Second, DataDir: dataDir}); err != nil {
				t.Fatalf("Start: %v", err)
			}
			_ = runner.Wait(ctx, run.ID)

			got, _, _ := st.GetSimulationRun(ctx, run.ID)
			if got.Status != StatusFailed {
				t.Fatalf("expected failed status, got %s", got.Status)
			}
			if !strings.Contains(got.FailureDetail, tc.wantToken) {
				t.Fatalf("expected %q in FailureDetail: %q", tc.wantToken, got.FailureDetail)
			}
			if strings.Contains(got.FailureDetail, "OldEvent") || strings.Contains(got.FailureDetail, "OldEv") {
				t.Fatalf("expected only last 3 events in FailureDetail: %q", got.FailureDetail)
			}
			if redact.ContainsPlaintextSecret(got.FailureDetail) {
				t.Fatalf("FailureDetail leaked plaintext secret: %q", got.FailureDetail)
			}
			// CRITICAL: CopyPodArtifacts MUST be skipped when runner never started.
			if copied := stub.RecordedCopiedArtifactPods(); len(copied) != 0 {
				t.Fatalf("CopyPodArtifacts MUST be skipped when runner never started, got %v", copied)
			}
			// CRITICAL: DeletePod MUST always execute even on failure/timeout.
			if deleted := stub.RecordedDeletedPods(); len(deleted) != 1 {
				t.Fatalf("expected guaranteed DeletePod on %s, got %v", tc.name, deleted)
			}
		})
	}
}

func TestInClusterRunnerStopAndArtifactTraversalRejection(t *testing.T) {
	ctx := context.Background()

	// 1. Stop cancellation while runner stays Running MUST mark stopped and DeletePod.
	stStop := store.NewMemoryStore()
	stubStop := k8s.NewStubClient()
	stubStop.SetRunnerHoldRunning(true)
	cls, dep := seedClusterAndDeployment(t, stStop, "dynamo-agg", nil)
	trace, _ := GetTrace("chat-short-1k")
	runnerStop := NewInClusterRunner(stStop, stubStop, InClusterOptions{
		DefaultStartupTimeout: 5 * time.Second,
		DataDir:               t.TempDir(),
		PollInterval:          15 * time.Millisecond,
		CleanupTimeout:        2 * time.Second,
	})
	stopRun := SimulationRunRecord{
		ID:           "sim-stop01",
		DeploymentID: dep.ID,
		ClusterID:    cls.ID,
		Namespace:    dep.Namespace,
		Status:       StatusPending,
		Config:       SimulationConfig{DeploymentID: dep.ID, TraceID: trace.ID, Concurrency: 4, RequestCount: 16, TargetURL: dep.EndpointURL},
		Artifacts:    []string{},
		CreatedAt:    time.Now().UTC(),
	}
	_ = stStop.CreateSimulationRun(ctx, stopRun)
	_ = runnerStop.Start(ctx, RunRequest{Run: stopRun, Cluster: cls, Deployment: dep, Trace: trace, StartupTimeout: 5 * time.Second})

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		cur, _, _ := stStop.GetSimulationRun(ctx, stopRun.ID)
		if cur.Status == StatusRunning {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if err := runnerStop.Stop(ctx, stopRun.ID); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	gotStop, _, _ := stStop.GetSimulationRun(ctx, stopRun.ID)
	if gotStop.Status != StatusStopped {
		t.Fatalf("expected stopped status, got %s (%q)", gotStop.Status, gotStop.FailureDetail)
	}
	if deleted := stubStop.RecordedDeletedPods(); len(deleted) != 1 || deleted[0] != dep.Namespace+"/gv-sim-sim-stop01" {
		t.Fatalf("expected guaranteed DeletePod after Stop, got %v", deleted)
	}

	// 2. Artifact traversal payload fails cleanly and still deletes pod.
	stBad := store.NewMemoryStore()
	stubBad := k8s.NewStubClient()
	cls2, dep2 := seedClusterAndDeployment(t, stBad, "dynamo-agg", nil)
	stubBad.SetRunnerArtifacts(dep2.Namespace, "gv-sim-sim-trav", map[string][]byte{
		"../../escape.json": []byte(`{}`),
	})
	badDir := filepath.Join(t.TempDir(), "sims")
	runnerBad := NewInClusterRunner(stBad, stubBad, InClusterOptions{
		DefaultStartupTimeout: 5 * time.Second,
		DataDir:               badDir,
		PollInterval:          10 * time.Millisecond,
		CleanupTimeout:        2 * time.Second,
	})
	travRun := SimulationRunRecord{
		ID:           "sim-trav",
		DeploymentID: dep2.ID,
		ClusterID:    cls2.ID,
		Namespace:    dep2.Namespace,
		Status:       StatusPending,
		Config:       SimulationConfig{DeploymentID: dep2.ID, TraceID: trace.ID, Concurrency: 4, RequestCount: 16, TargetURL: dep2.EndpointURL},
		Artifacts:    []string{},
		CreatedAt:    time.Now().UTC(),
	}
	_ = stBad.CreateSimulationRun(ctx, travRun)
	_ = runnerBad.Start(ctx, RunRequest{Run: travRun, Cluster: cls2, Deployment: dep2, Trace: trace, StartupTimeout: 5 * time.Second, DataDir: badDir})
	_ = runnerBad.Wait(ctx, travRun.ID)
	gotBad, _, _ := stBad.GetSimulationRun(ctx, travRun.ID)
	if gotBad.Status != StatusFailed || !strings.Contains(gotBad.FailureDetail, "traversal") {
		t.Fatalf("expected traversal failure, got %+v", gotBad)
	}
	if deleted := stubBad.RecordedDeletedPods(); len(deleted) != 1 {
		t.Fatalf("expected DeletePod after traversal failure, got %v", deleted)
	}
}

func TestStubRunnerDeterminismAndStopCancellation(t *testing.T) {
	ctx := context.Background()
	traceRAG, _ := GetTrace("rag-shared-prefix-4k")
	traceLong, _ := GetTrace("long-context-16k")

	aggDep := store.DeploymentRecord{Preset: "dynamo-agg", Replicas: 2, TensorPar: 2}
	kvDep := store.DeploymentRecord{Preset: "dynamo-kv-router", Replicas: 2, TensorPar: 2}
	disaggDep := store.DeploymentRecord{Preset: "dynamo-disagg", Replicas: 2, TensorPar: 2}
	cfg := SimulationConfig{TraceID: traceRAG.ID, Concurrency: 8, RequestCount: 64, Streaming: true}

	m1 := ComputeDeterministicStubMetrics(aggDep, cfg, traceRAG)
	m2 := ComputeDeterministicStubMetrics(aggDep, cfg, traceRAG)
	if m1 != m2 {
		t.Fatalf("expected deterministic metrics, got %+v vs %+v", m1, m2)
	}
	mKV := ComputeDeterministicStubMetrics(kvDep, cfg, traceRAG)
	mDisagg := ComputeDeterministicStubMetrics(disaggDep, cfg, traceRAG)
	if mKV.TTFTAvgMs >= m1.TTFTAvgMs || mDisagg.TTFTAvgMs >= m1.TTFTAvgMs {
		t.Fatalf("expected Dynamo kv-router and disagg to improve TTFT over agg: agg=%+v kv=%+v disagg=%+v", m1, mKV, mDisagg)
	}
	mLong := ComputeDeterministicStubMetrics(aggDep, SimulationConfig{TraceID: traceLong.ID, Concurrency: 8, RequestCount: 32, Streaming: true}, traceLong)
	if mLong.TTFTAvgMs <= m1.TTFTAvgMs {
		t.Fatalf("expected long-context trace to have higher TTFT than RAG 4k: rag=%+v long=%+v", m1, mLong)
	}

	// Stop cancellation transitions cleanly to stopped.
	st := store.NewMemoryStore()
	cls, dep := seedClusterAndDeployment(t, st, "dynamo-disagg", nil)
	stubRunner := NewStubRunner(st)
	stubRunner.SetStepDelay(500 * time.Millisecond)

	run := SimulationRunRecord{
		ID:           "sim-stub-stop",
		DeploymentID: dep.ID,
		ClusterID:    cls.ID,
		Namespace:    dep.Namespace,
		Status:       StatusPending,
		Config:       cfg,
		Artifacts:    []string{},
		CreatedAt:    time.Now().UTC(),
	}
	_ = st.CreateSimulationRun(ctx, run)
	if err := stubRunner.Start(ctx, RunRequest{Run: run, Cluster: cls, Deployment: dep, Trace: traceRAG}); err != nil {
		t.Fatalf("StubRunner Start: %v", err)
	}
	time.Sleep(25 * time.Millisecond)
	start := time.Now()
	if err := stubRunner.Stop(ctx, run.ID); err != nil {
		t.Fatalf("StubRunner Stop: %v", err)
	}
	if time.Since(start) > 250*time.Millisecond {
		t.Fatalf("expected prompt Stop cancellation, took %s", time.Since(start))
	}
	got, _, _ := st.GetSimulationRun(ctx, run.ID)
	if got.Status != StatusStopped {
		t.Fatalf("expected stopped status, got %+v", got)
	}
}
