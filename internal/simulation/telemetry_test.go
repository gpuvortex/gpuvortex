// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
	"github.com/gpuvortex/gpuvortex/internal/telemetry"
)

func TestSimulationTelemetryLiveAndPostWithClockSkewAndDCGM(t *testing.T) {
	ctx := context.Background()
	localNow := time.Date(2026, 12, 19, 14, 0, 0, 0, time.UTC)
	remoteNow := localNow.Add(30 * time.Second)
	runStart := localNow.Add(-4 * time.Minute)
	runEnd := localNow

	var mu sync.Mutex
	var recordedStarts []float64
	var recordedEnds []float64

	promSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		q := r.URL.Query().Get("query")
		switch r.URL.Path {
		case "/api/v1/query":
			if q == "time()" {
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"scalar","result":[%d,"%d"]}}`, remoteNow.Unix(), remoteNow.Unix())))
				return
			}
			_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"vector","result":[]}}`))
		case "/api/v1/query_range":
			sVal, _ := strconv.ParseFloat(r.URL.Query().Get("start"), 64)
			eVal, _ := strconv.ParseFloat(r.URL.Query().Get("end"), 64)
			mu.Lock()
			recordedStarts = append(recordedStarts, sVal)
			recordedEnds = append(recordedEnds, eVal)
			mu.Unlock()

			t1 := remoteNow.Add(-2 * time.Minute).Unix()
			t2 := remoteNow.Unix()
			switch {
			case strings.Contains(q, "DCGM_FI_DEV_GPU_UTIL"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"instance":"H100-NODE-0.cluster.local:9400","exported_pod":"dynamo-prefill-0"},"values":[[%d,"80"],[%d,"92"]]},
					{"metric":{"instance":"H100-NODE-1.cluster.local:9400"},"values":[[%d,"60"],[%d,"72"]]}
				]}}`, t1, t2, t1, t2)))
			case strings.Contains(q, "DCGM_FI_DEV_FB_USED"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"instance":"h100-node-0","exported_pod":"dynamo-prefill-0"},"values":[[%d,"40000"],[%d,"50000"]]},
					{"metric":{"instance":"h100-node-1"},"values":[[%d,"60000"],[%d,"64000"]]}
				]}}`, t1, t2, t1, t2)))
			case strings.Contains(q, "DCGM_FI_DEV_FB_FREE"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"instance":"h100-node-0","exported_pod":"dynamo-prefill-0"},"values":[[%d,"40000"],[%d,"30000"]]},
					{"metric":{"instance":"h100-node-1"},"values":[[%d,"20000"],[%d,"16000"]]}
				]}}`, t1, t2, t1, t2)))
			case strings.Contains(q, "DCGM_FI_DEV_POWER_USAGE"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"instance":"h100-node-0","exported_pod":"dynamo-prefill-0"},"values":[[%d,"500"],[%d,"540"]]},
					{"metric":{"instance":"h100-node-1"},"values":[[%d,"380"],[%d,"420"]]}
				]}}`, t1, t2, t1, t2)))
			case strings.Contains(q, "DCGM_FI_DEV_GPU_TEMP"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"instance":"h100-node-0","exported_pod":"dynamo-prefill-0"},"values":[[%d,"64"],[%d,"70"]]},
					{"metric":{"instance":"h100-node-1"},"values":[[%d,"58"],[%d,"62"]]}
				]}}`, t1, t2, t1, t2)))
			case strings.Contains(q, "num_requests_running"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"pod":"dynamo-prefill-0"},"values":[[%d,"2"],[%d,"4"]]},
					{"metric":{"pod":"dynamo-decode-0"},"values":[[%d,"6"],[%d,"10"]]}
				]}}`, t1, t2, t1, t2)))
			case strings.Contains(q, "num_requests_waiting"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"pod":"dynamo-decode-0"},"values":[[%d,"1"],[%d,"3"]]}
				]}}`, t1, t2)))
			case strings.Contains(q, "kv_cache_usage_perc"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"pod":"dynamo-decode-0"},"values":[[%d,"60"],[%d,"80"]]}
				]}}`, t1, t2)))
			case strings.Contains(q, "prefix_cache_hit_rate"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"pod":"dynamo-prefill-0"},"values":[[%d,"0.40"],[%d,"0.60"]]}
				]}}`, t1, t2)))
			case strings.Contains(q, "generation_tokens_total"):
				_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"matrix","result":[
					{"metric":{"pod":"dynamo-decode-0"},"values":[[%d,"700"],[%d,"900"]]}
				]}}`, t1, t2)))
			default:
				_, _ = w.Write([]byte(`{"status":"success","data":{"resultType":"matrix","result":[]}}`))
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer promSrv.Close()

	stub := k8s.NewStubClient()
	ns := "gpuvortex-run-pd-prom"
	stub.SetStubPods(ns, []k8s.PodDiagnostic{
		{Name: "dynamo-frontend-0", Namespace: ns, Role: "frontend", Phase: "Running", NodeName: "h100-node-0", RequestedGPUs: 0},
		{Name: "dynamo-prefill-0", Namespace: ns, Role: "prefill", Phase: "Running", NodeName: "h100-node-0", RequestedGPUs: 0, DRAClaims: []string{"pf-claim"}},
		{Name: "dynamo-decode-0", Namespace: ns, Role: "decode", Phase: "Running", NodeName: "h100-node-1", RequestedGPUs: 2},
	})
	stub.SetDRAAllocations(ns, "resource.k8s.io/v1", []k8s.DRAClaimAllocation{
		{Name: "pf-claim", Namespace: ns, APIVersion: "resource.k8s.io/v1", Allocated: true, DeviceCount: 2},
	}, nil)

	dep := store.DeploymentRecord{
		ID:        "dep-pd",
		ClusterID: "cls-1",
		Namespace: ns,
		Preset:    "dynamo-disagg",
		Engine:    "vllm",
		Replicas:  1,
		TensorPar: 2,
	}
	cls := store.ClusterRecord{ID: "cls-1", Name: "prod"}
	run := SimulationRunRecord{
		ID:           "sim-pd-1",
		DeploymentID: dep.ID,
		ClusterID:    cls.ID,
		Namespace:    ns,
		Status:       StatusSucceeded,
		StartedAt:    runStart.Format(time.RFC3339),
		FinishedAt:   runEnd.Format(time.RFC3339),
		ClientMetrics: &ClientMetrics{
			TTFTAvgMs:              28.5,
			TTFTP95Ms:              41.2,
			TTFTP99Ms:              55.0,
			TPOTAvgMs:              11.0,
			TPOTP95Ms:              14.5,
			TPOTP99Ms:              17.8,
			OutputThroughputTokSec: 812.4,
		},
		CreatedAt: runStart,
	}

	promClient := telemetry.NewPrometheusClient(promSrv.URL, 2*time.Second)
	opts := TelemetryCollectorOptions{
		Window:                    4 * time.Minute,
		Step:                      30 * time.Second,
		SimulationMode:            "incluster",
		ClockSkewThresholdSeconds: 5.0,
		NowFunc:                   func() time.Time { return localNow },
	}

	// Live mode uses latest sample in the clock-shifted window.
	live := CollectLiveTelemetry(ctx, run, dep, cls, stub, promClient, opts)
	if live.ClockSkewSeconds != 30 || live.ClockSkewWarning == "" {
		t.Fatalf("expected +30s clock skew warning, got skew=%v warn=%q", live.ClockSkewSeconds, live.ClockSkewWarning)
	}
	if len(recordedStarts) == 0 || math.Abs(recordedEnds[0]-float64(remoteNow.Unix())) > 0.5 || math.Abs(recordedStarts[0]-float64(runStart.Add(30*time.Second).Unix())) > 0.5 {
		t.Fatalf("expected PromQL query_range shifted by +30s, got starts=%v ends=%v", recordedStarts, recordedEnds)
	}
	if live.Roles["prefill"].Hardware.GPUUtilizationPct != 92 || live.Roles["decode"].Hardware.GPUUtilizationPct != 72 {
		t.Fatalf("expected live latest GPU util (prefill=92, decode=72), got prefill=%+v decode=%+v", live.Roles["prefill"].Hardware, live.Roles["decode"].Hardware)
	}
	if live.Roles["decode"].Serving.KVCacheUsageRatio != 0.8 || live.Roles["decode"].Hardware.GPUMemoryTotalMiB != 80000 {
		t.Fatalf("expected ratio normalization (0.8) and memory total (80000), got %+v", live.Roles["decode"])
	}
	if live.Roles["decode"].Serving.QueueDepth != 3 || live.Roles["decode"].Serving.WaitingRequests != 3 {
		t.Fatalf("expected queueDepth mirrored from waitingRequests=3, got %+v", live.Roles["decode"].Serving)
	}
	if live.GraphScope.Scope != "graph" || live.GraphScope.TotalGPUs != 4 || live.GraphScope.ClientMetrics == nil || live.GraphScope.ClientMetrics.TTFTP99Ms != 55.0 || live.GraphScope.NonAdditiveNote == "" {
		t.Fatalf("unexpected graphScope: %+v", live.GraphScope)
	}
	roleBytes, _ := json.Marshal(live.Roles)
	lowerRoleJSON := strings.ToLower(string(roleBytes))
	for _, forbidden := range []string{"ttftp95", "ttftp99", "tpotp95", "tpotp99", "e2ep95", "e2ep99"} {
		if strings.Contains(lowerRoleJSON, forbidden) {
			t.Fatalf("per-role telemetry must not contain graph-scoped percentile field %q: %s", forbidden, lowerRoleJSON)
		}
	}

	// Post-run mode uses window mean across the full simulation execution window.
	post := CollectPostRunTelemetry(ctx, run, dep, cls, stub, promClient, opts)
	if post.Roles["prefill"].Hardware.GPUUtilizationPct != 86 || post.Roles["decode"].Hardware.GPUUtilizationPct != 66 {
		t.Fatalf("expected post-run mean GPU util (prefill=86, decode=66), got prefill=%+v decode=%+v", post.Roles["prefill"].Hardware, post.Roles["decode"].Hardware)
	}
	if post.Roles["decode"].Serving.ThroughputTokSec != 800 || post.GraphScope.AggregateThroughputTokSec != 812.4 {
		t.Fatalf("expected decode mean throughput 800 and graph throughput from clientMetrics 812.4, got decode=%v graph=%v", post.Roles["decode"].Serving.ThroughputTokSec, post.GraphScope.AggregateThroughputTokSec)
	}
}

func TestSimulationTelemetryStubDeterminismAndRoleDifferentiation(t *testing.T) {
	ctx := context.Background()
	now := time.Date(2026, 12, 19, 15, 0, 0, 0, time.UTC)
	opts := TelemetryCollectorOptions{
		Window:         2 * time.Minute,
		Step:           30 * time.Second,
		SimulationMode: "stub",
		NowFunc:        func() time.Time { return now },
	}
	cls := store.ClusterRecord{ID: "cls-stub", Name: "stub"}

	// Disaggregated deployment differentiates prefill vs decode.
	disaggDep := store.DeploymentRecord{
		ID:        "dep-disagg",
		Namespace: "gpuvortex-run-disagg",
		Preset:    "dynamo-disagg",
		Engine:    "vllm",
		Replicas:  2,
		TensorPar: 2,
	}
	disaggRun := SimulationRunRecord{
		ID:           "sim-disagg",
		DeploymentID: disaggDep.ID,
		ClusterID:    cls.ID,
		Namespace:    disaggDep.Namespace,
		Status:       StatusRunning,
		Config:       SimulationConfig{Concurrency: 8},
		StartedAt:    now.Add(-2 * time.Minute).Format(time.RFC3339),
		CreatedAt:    now.Add(-2 * time.Minute),
	}
	stub1 := CollectLiveTelemetry(ctx, disaggRun, disaggDep, cls, nil, nil, opts)
	stub2 := CollectLiveTelemetry(ctx, disaggRun, disaggDep, cls, nil, nil, opts)
	b1, _ := json.Marshal(stub1)
	b2, _ := json.Marshal(stub2)
	if string(b1) != string(b2) {
		t.Fatalf("expected deterministic stub telemetry")
	}
	if _, ok := stub1.Roles["prefill"]; !ok {
		t.Fatalf("expected prefill role in dynamo-disagg telemetry: %+v", stub1.Roles)
	}
	if _, ok := stub1.Roles["decode"]; !ok {
		t.Fatalf("expected decode role in dynamo-disagg telemetry: %+v", stub1.Roles)
	}
	if stub1.Roles["prefill"].Hardware.GPUUtilizationPct == stub1.Roles["decode"].Hardware.GPUUtilizationPct {
		t.Fatalf("expected prefill and decode hardware profiles to differ")
	}
	if stub1.GraphScope.Scope != "graph" || stub1.GraphScope.TotalGPUs != 6 {
		t.Fatalf("expected disagg stub totalGPUs=6 (1x2 prefill + 2x2 decode), got %+v", stub1.GraphScope)
	}

	// KV-router deployment produces worker role with higher prefix cache hit ratio than agg.
	aggDep := store.DeploymentRecord{ID: "dep-agg", Namespace: "gpuvortex-run-agg", Preset: "dynamo-agg", Replicas: 1, TensorPar: 2}
	kvDep := store.DeploymentRecord{ID: "dep-kv", Namespace: "gpuvortex-run-kv", Preset: "dynamo-kv-router", Replicas: 1, TensorPar: 2}
	aggRes := CollectPostRunTelemetry(ctx, SimulationRunRecord{ID: "sim-a", DeploymentID: aggDep.ID, Status: StatusSucceeded, Config: SimulationConfig{Concurrency: 8}, StartedAt: now.Add(-2 * time.Minute).Format(time.RFC3339), FinishedAt: now.Format(time.RFC3339)}, aggDep, cls, nil, nil, opts)
	kvRes := CollectPostRunTelemetry(ctx, SimulationRunRecord{ID: "sim-k", DeploymentID: kvDep.ID, Status: StatusSucceeded, Config: SimulationConfig{Concurrency: 8}, StartedAt: now.Add(-2 * time.Minute).Format(time.RFC3339), FinishedAt: now.Format(time.RFC3339)}, kvDep, cls, nil, nil, opts)
	if _, ok := aggRes.Roles["worker"]; !ok {
		t.Fatalf("expected worker role for dynamo-agg")
	}
	if kvRes.Roles["worker"].Serving.PrefixCacheHitRatio <= aggRes.Roles["worker"].Serving.PrefixCacheHitRatio {
		t.Fatalf("expected dynamo-kv-router higher prefixCacheHitRatio than agg: kv=%v agg=%v", kvRes.Roles["worker"].Serving.PrefixCacheHitRatio, aggRes.Roles["worker"].Serving.PrefixCacheHitRatio)
	}
}
