// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package simulation

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func TestAnalyzeForensicsAllCategoriesAndDeterminism(t *testing.T) {
	now := time.Date(2026, 12, 19, 16, 0, 0, 0, time.UTC)
	u1, u2 := 95.0, 35.0
	kvTransfer := 125.0

	input := ForensicsInput{
		Run: SimulationRunRecord{
			ID:           "sim-all",
			DeploymentID: "dep-pd",
			Config:       SimulationConfig{InputTokens: 4096, OutputTokens: 512},
			ClientMetrics: &ClientMetrics{
				TTFTAvgMs: 280,
				TTFTP95Ms: 420,
				TPOTAvgMs: 1.8,
				E2EAvgMs:  1200,
			},
		},
		Deployment: store.DeploymentRecord{ID: "dep-pd", Preset: "dynamo-disagg"},
		Telemetry: SimulationTelemetryResponse{
			ClockSkewSeconds: 75,
			ClockSkewWarning: "clock skew detected: +75s",
			Roles: map[string]RoleTelemetry{
				"prefill": {
					Role:    "prefill",
					Serving: ServingMetrics{WaitingRequests: 20, RunningRequests: 4, KVCacheUsageRatio: 0.92},
					Hardware: HardwareMetrics{
						GPUUtilizationPct: 94,
						GPUMemoryUsedMiB:  76000,
						GPUMemoryTotalMiB: 80000,
						GPUPowerWatts:     650,
						GPUTemperatureC:   88,
					},
				},
				"decode": {
					Role:    "decode",
					Serving: ServingMetrics{WaitingRequests: 6, RunningRequests: 8, KVCacheUsageRatio: 0.88},
					Hardware: HardwareMetrics{
						GPUUtilizationPct: 70,
						GPUMemoryUsedMiB:  60000,
						GPUMemoryTotalMiB: 80000,
						GPUPowerWatts:     440,
						GPUTemperatureC:   68,
					},
				},
			},
		},
		PodSamples: []PodMetricSample{
			{PodName: "dynamo-prefill-0", Role: "prefill", GPUUtilizationPct: &u1},
			{PodName: "dynamo-prefill-1", Role: "prefill", GPUUtilizationPct: &u2},
		},
		KVTransferMs: &kvTransfer,
		GeneratedAt:  now,
	}

	r1 := AnalyzeForensics(input)
	// Reverse pod sample order to verify deterministic output.
	input.PodSamples = []PodMetricSample{input.PodSamples[1], input.PodSamples[0]}
	r2 := AnalyzeForensics(input)

	b1, _ := json.Marshal(r1)
	b2, _ := json.Marshal(r2)
	if string(b1) != string(b2) {
		t.Fatalf("expected deterministic forensics output across shuffled inputs")
	}

	if r1.Scope != "graph" || !r1.KVTransferSaturated {
		t.Fatalf("expected graph scope and KVTransferSaturated=true: %+v", r1)
	}
	if r1.PodSkewRatio == nil || *r1.PodSkewRatio != 1.462 {
		t.Fatalf("expected podSkewRatio=1.462 (95/65), got %v", r1.PodSkewRatio)
	}
	shareSum := r1.LatencyBreakdown.QueueShare + r1.LatencyBreakdown.PrefillShare + r1.LatencyBreakdown.KVTransferShare + r1.LatencyBreakdown.DecodeShare
	if math.Abs(shareSum-1.0) > 0.001 {
		t.Fatalf("expected latency breakdown shares summing to 1.0, got %f (%+v)", shareSum, r1.LatencyBreakdown)
	}
	if r1.PrimaryBottleneck == nil || r1.PrimaryBottleneck.Rank != 1 || r1.PrimaryBottleneck.Severity != SeverityCritical {
		t.Fatalf("expected ranked critical primary bottleneck, got %+v", r1.PrimaryBottleneck)
	}

	cats := make(map[string]bool)
	for i, f := range r1.Findings {
		if f.Rank != i+1 {
			t.Fatalf("expected sequential rank %d, got %d", i+1, f.Rank)
		}
		if len(f.Evidence) == 0 || f.Recommendation == "" {
			t.Fatalf("finding %s missing evidence or recommendation: %+v", f.Category, f)
		}
		cats[f.Category] = true
	}
	for _, want := range []string{
		BottleneckKVTransferSaturation,
		BottleneckQueueContention,
		BottleneckPrefillBound,
		BottleneckPodSkew,
		BottleneckMemoryPressure,
		BottleneckThermalThrottle,
		BottleneckClockSkew,
	} {
		if !cats[want] {
			t.Fatalf("expected finding category %q in %+v", want, r1.Findings)
		}
	}

	// Verify deterministic tie-breaking across multiple critical findings (category asc).
	for i := 1; i < len(r1.Findings); i++ {
		prev, cur := r1.Findings[i-1], r1.Findings[i]
		if severityRank(prev.Severity) == severityRank(cur.Severity) && prev.Category > cur.Category {
			t.Fatalf("expected tie-break sorted by category asc, got %s before %s", prev.Category, cur.Category)
		}
	}
}

func TestAnalyzeForensicsDecodeBoundAndMissingTelemetryWarnings(t *testing.T) {
	now := time.Date(2026, 12, 19, 16, 0, 0, 0, time.UTC)

	// Missing client metrics and role telemetry degrade cleanly with warnings.
	empty := AnalyzeForensics(ForensicsInput{
		Run:          SimulationRunRecord{ID: "sim-empty", DeploymentID: "dep-1"},
		Telemetry:    SimulationTelemetryResponse{HardwareAllocation: []RoleHardwareAllocation{{Role: "worker", PodCount: 2}}},
		GeneratedAt:  now,
	})
	if empty.LatencyBreakdown.TotalMs != nil || empty.PodSkewRatio != nil || len(empty.Warnings) < 3 {
		t.Fatalf("expected clean degradation warnings for missing telemetry, got %+v", empty)
	}
	if empty.Findings == nil {
		t.Fatalf("expected non-nil empty findings slice")
	}

	// Decode-bound aggregated worker detection.
	dec := AnalyzeForensics(ForensicsInput{
		Run: SimulationRunRecord{
			ID:           "sim-dec",
			DeploymentID: "dep-agg",
			ClientMetrics: &ClientMetrics{
				TTFTAvgMs: 40,
				TPOTAvgMs: 55,
				E2EAvgMs:  1500,
			},
		},
		Deployment: store.DeploymentRecord{ID: "dep-agg", Preset: "dynamo-agg"},
		Telemetry: SimulationTelemetryResponse{
			Roles: map[string]RoleTelemetry{
				"worker": {
					Role:     "worker",
					Hardware: HardwareMetrics{GPUUtilizationPct: 91},
				},
			},
		},
		GeneratedAt: now,
	})
	if dec.PrimaryBottleneck == nil || dec.PrimaryBottleneck.Category != BottleneckDecodeBound || dec.PrimaryBottleneck.Severity != SeverityCritical {
		t.Fatalf("expected critical decode_bound finding, got %+v", dec.PrimaryBottleneck)
	}
}

func TestSimulationForensicsHTTP200And404(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	_ = st.SaveCluster(ctx, store.ClusterRecord{ID: "cls-1", Name: "stub"})
	_ = st.SaveDeployment(ctx, store.DeploymentRecord{
		ID:        "dep-1",
		ClusterID: "cls-1",
		Namespace: "gpuvortex-run-test",
		Preset:    "dynamo-disagg",
		Engine:    "vllm",
		Replicas:  1,
		TensorPar: 2,
	})
	_ = st.CreateSimulationRun(ctx, store.SimulationRun{
		ID:           "sim-ok",
		DeploymentID: "dep-1",
		ClusterID:    "cls-1",
		Namespace:    "gpuvortex-run-test",
		Status:       StatusSucceeded,
		Config:       SimulationConfig{Concurrency: 8, InputTokens: 4096, OutputTokens: 256},
		ClientMetrics: &ClientMetrics{
			TTFTAvgMs:              65,
			TTFTP95Ms:              98,
			TPOTAvgMs:              14,
			E2EAvgMs:               850,
			OutputThroughputTokSec: 720,
			RequestRateRps:         3.1,
		},
		StartedAt: time.Now().UTC().Add(-2 * time.Minute).Format(time.RFC3339),
		FinishedAt: time.Now().UTC().Format(time.RFC3339),
		CreatedAt: time.Now().UTC().Add(-2 * time.Minute),
	})

	h := NewHandler(st, k8s.NewStubClient(), nil, HandlerOptions{SimulationMode: "stub"})
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/v1/simulations/{id}/forensics", h.Forensics)

	rec404 := httptest.NewRecorder()
	mux.ServeHTTP(rec404, httptest.NewRequest(http.MethodGet, "/api/v1/simulations/missing/forensics", nil))
	if rec404.Code != http.StatusNotFound {
		t.Fatalf("expected 404, got %d", rec404.Code)
	}

	rec200 := httptest.NewRecorder()
	mux.ServeHTTP(rec200, httptest.NewRequest(http.MethodGet, "/api/v1/simulations/sim-ok/forensics", nil))
	if rec200.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec200.Code, rec200.Body.String())
	}
	var report ForensicsReport
	if err := json.Unmarshal(rec200.Body.Bytes(), &report); err != nil {
		t.Fatalf("decode forensics report: %v", err)
	}
	if report.SimulationID != "sim-ok" || report.Scope != "graph" || report.LatencyBreakdown.TotalMs == nil {
		t.Fatalf("unexpected forensics response: %+v", report)
	}
	if !strings.Contains(rec200.Body.String(), `"findings"`) {
		t.Fatalf("expected findings field in JSON: %s", rec200.Body.String())
	}
}
