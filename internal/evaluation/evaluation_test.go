// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package evaluation

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/store"
)

func fptr(v float64) *float64 {
	return &v
}

func TestEvaluateRunSLOAllNineTargetsAndGuards(t *testing.T) {
	baseMetrics := &store.ClientMetrics{
		TTFTAvgMs:      40,
		TTFTP95Ms:      60,
		TTFTP99Ms:      80,
		TPOTAvgMs:      15,
		TPOTP95Ms:      20,
		TPOTP99Ms:      25,
		E2EAvgMs:       400,
		E2EP95Ms:       600,
		E2EP99Ms:       800,
		RequestRateRps: 10,
		ErrorRate:      0.1,
	}

	tests := []struct {
		name            string
		targets         SLOTargets
		metrics         *store.ClientMetrics
		wantConfigured  bool
		wantAllMet      *bool
		wantMetric      string
		wantUtil        *float64
		wantMargin      *float64
		wantMissingLen  int
	}{
		{
			name:           "avgTtftMs met",
			targets:        SLOTargets{AvgTTFTMs: fptr(50)},
			metrics:        baseMetrics,
			wantConfigured: true,
			wantAllMet:     boolPtr(true),
			wantMetric:     "avgTtftMs",
			wantUtil:       fptr(0.8),
			wantMargin:     fptr(10),
		},
		{
			name:           "p95TtftMs exact boundary met",
			targets:        SLOTargets{P95TTFTMs: fptr(60)},
			metrics:        baseMetrics,
			wantConfigured: true,
			wantAllMet:     boolPtr(true),
			wantMetric:     "p95TtftMs",
			wantUtil:       fptr(1),
			wantMargin:     fptr(0),
		},
		{
			name:           "p99TtftMs violated",
			targets:        SLOTargets{P99TTFTMs: fptr(50)},
			metrics:        baseMetrics,
			wantConfigured: true,
			wantAllMet:     boolPtr(false),
			wantMetric:     "p99TtftMs",
			wantUtil:       fptr(1.6),
			wantMargin:     fptr(-30),
		},
		{
			name:           "avgTpotMs met",
			targets:        SLOTargets{AvgTPOTMs: fptr(20)},
			metrics:        baseMetrics,
			wantConfigured: true,
			wantAllMet:     boolPtr(true),
			wantMetric:     "avgTpotMs",
			wantUtil:       fptr(0.75),
			wantMargin:     fptr(5),
		},
		{
			name:           "p95TpotMs violated",
			targets:        SLOTargets{P95TPOTMs: fptr(10)},
			metrics:        baseMetrics,
			wantConfigured: true,
			wantAllMet:     boolPtr(false),
			wantMetric:     "p95TpotMs",
			wantUtil:       fptr(2),
			wantMargin:     fptr(-10),
		},
		{
			name:           "p99TpotMs met",
			targets:        SLOTargets{P99TPOTMs: fptr(50)},
			metrics:        baseMetrics,
			wantConfigured: true,
			wantAllMet:     boolPtr(true),
			wantMetric:     "p99TpotMs",
			wantUtil:       fptr(0.5),
			wantMargin:     fptr(25),
		},
		{
			name:           "avgE2eMs met",
			targets:        SLOTargets{AvgE2EMs: fptr(500)},
			metrics:        baseMetrics,
			wantConfigured: true,
			wantAllMet:     boolPtr(true),
			wantMetric:     "avgE2eMs",
			wantUtil:       fptr(0.8),
			wantMargin:     fptr(100),
		},
		{
			name:           "p95E2eMs violated",
			targets:        SLOTargets{P95E2EMs: fptr(500)},
			metrics:        baseMetrics,
			wantConfigured: true,
			wantAllMet:     boolPtr(false),
			wantMetric:     "p95E2eMs",
			wantUtil:       fptr(1.2),
			wantMargin:     fptr(-100),
		},
		{
			name:           "p99E2eMs met",
			targets:        SLOTargets{P99E2EMs: fptr(1000)},
			metrics:        baseMetrics,
			wantConfigured: true,
			wantAllMet:     boolPtr(true),
			wantMetric:     "p99E2eMs",
			wantUtil:       fptr(0.8),
			wantMargin:     fptr(200),
		},
		{
			name:           "zero and negative thresholds ignored safely",
			targets:        SLOTargets{AvgTTFTMs: fptr(0), P95TTFTMs: fptr(-10), P99E2EMs: fptr(math.NaN()), AvgE2EMs: fptr(math.Inf(1))},
			metrics:        baseMetrics,
			wantConfigured: false,
			wantAllMet:     nil,
		},
		{
			name:           "missing client metrics yields nil allMet and missing list",
			targets:        SLOTargets{AvgTTFTMs: fptr(50), P95E2EMs: fptr(500)},
			metrics:        nil,
			wantConfigured: true,
			wantAllMet:     nil,
			wantMissingLen: 2,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := EvaluateRunSLO("sim-test", tc.metrics, tc.targets)
			if got.SLOConfigured != tc.wantConfigured {
				t.Fatalf("SLOConfigured=%v, want %v", got.SLOConfigured, tc.wantConfigured)
			}
			if (got.AllMet == nil) != (tc.wantAllMet == nil) {
				t.Fatalf("AllMet=%v, want %v", got.AllMet, tc.wantAllMet)
			}
			if got.AllMet != nil && *got.AllMet != *tc.wantAllMet {
				t.Fatalf("*AllMet=%v, want %v", *got.AllMet, *tc.wantAllMet)
			}
			if len(got.MissingMetrics) != tc.wantMissingLen {
				t.Fatalf("MissingMetrics=%v, want len %d", got.MissingMetrics, tc.wantMissingLen)
			}
			if tc.wantMetric != "" {
				if len(got.Checks) != 1 || got.Checks[0].Metric != tc.wantMetric {
					t.Fatalf("unexpected checks: %+v", got.Checks)
				}
				chk := got.Checks[0]
				if chk.Utilization == nil || *chk.Utilization != *tc.wantUtil {
					t.Fatalf("Utilization=%v, want %v", chk.Utilization, *tc.wantUtil)
				}
				if chk.MarginMs == nil || *chk.MarginMs != *tc.wantMargin {
					t.Fatalf("MarginMs=%v, want %v", chk.MarginMs, *tc.wantMargin)
				}
			}
		})
	}

	if err := (SLOTargets{AvgTTFTMs: fptr(0)}).Validate(); err == nil {
		t.Fatalf("expected Validate error for zero threshold")
	}
	if err := (SLOTargets{P95TPOTMs: fptr(-5)}).Validate(); err == nil {
		t.Fatalf("expected Validate error for negative threshold")
	}
	if err := (SLOTargets{P99E2EMs: fptr(math.Inf(1))}).Validate(); err == nil {
		t.Fatalf("expected Validate error for Inf threshold")
	}
	if got := GoodputRps(baseMetrics); got == nil || *got != 9 {
		t.Fatalf("expected GoodputRps=9, got %v", got)
	}
	if got := GoodputRps(nil); got != nil {
		t.Fatalf("expected nil GoodputRps for nil metrics")
	}
}

func TestDeriveOperatingPointsBranches(t *testing.T) {
	targets := SLOTargets{P95TTFTMs: fptr(100), P95TPOTMs: fptr(25)}

	t.Run("not configured", func(t *testing.T) {
		op := DeriveOperatingPoints([]SimulationSummary{{SimulationID: "s1", Concurrency: 4}}, SLOTargets{})
		if op.SLOConfigured || op.SLOMetLoad != nil || op.SLOBoundaryLocated || op.SLONeverMet {
			t.Fatalf("unexpected unconfigured operating points: %+v", op)
		}
		if op.RecommendedDynamoPreset != PresetAggregated {
			t.Fatalf("expected dynamo-agg, got %q", op.RecommendedDynamoPreset)
		}
	})

	t.Run("empty runs", func(t *testing.T) {
		op := DeriveOperatingPoints(nil, targets)
		if !op.SLOConfigured || op.SLOBoundaryLocated || op.SLONeverMet || op.SLOViolationPoint != nil {
			t.Fatalf("unexpected empty operating points: %+v", op)
		}
	})

	t.Run("single passing run", func(t *testing.T) {
		runs := []SimulationSummary{{
			SimulationID: "s1",
			Load:         4,
			ClientMetrics: &store.ClientMetrics{
				TTFTP95Ms:      60,
				TPOTP95Ms:      20,
				RequestRateRps: 2.5,
				ErrorRate:      0,
			},
		}}
		op := DeriveOperatingPoints(runs, targets)
		if op.SLOBoundaryLocated || op.SLONeverMet || op.SLOMetLoad == nil || *op.SLOMetLoad != 4 {
			t.Fatalf("unexpected single passing operating points: %+v", op)
		}
		if op.SLOUtilization == nil || *op.SLOUtilization != 0.8 || op.SLOGoodputRps == nil || *op.SLOGoodputRps != 2.5 {
			t.Fatalf("unexpected util/goodput: %+v", op)
		}
	})

	t.Run("unsorted sweep locates knee boundary", func(t *testing.T) {
		runs := []SimulationSummary{
			{
				SimulationID: "s-16",
				Load:         16,
				InputTokens:  1024,
				OutputTokens: 256,
				TraceID:      "chat-short-1k",
				ClientMetrics: &store.ClientMetrics{
					TTFTAvgMs:      120,
					TTFTP95Ms:      180,
					TPOTP95Ms:      30,
					E2EAvgMs:       450,
					RequestRateRps: 8,
					ErrorRate:      0.05,
				},
			},
			{
				SimulationID: "s-4",
				Load:         4,
				InputTokens:  1024,
				OutputTokens: 256,
				TraceID:      "chat-short-1k",
				ClientMetrics: &store.ClientMetrics{
					TTFTP95Ms:      55,
					TPOTP95Ms:      15,
					RequestRateRps: 3,
				},
			},
			{
				SimulationID: "s-8",
				Load:         8,
				InputTokens:  1024,
				OutputTokens: 256,
				TraceID:      "chat-short-1k",
				ClientMetrics: &store.ClientMetrics{
					TTFTP95Ms:      90,
					TPOTP95Ms:      20,
					RequestRateRps: 5,
					ErrorRate:      0.0,
				},
			},
		}
		op := DeriveOperatingPoints(runs, targets)
		// Verify caller slice was not mutated.
		if runs[0].SimulationID != "s-16" {
			t.Fatalf("DeriveOperatingPoints mutated input slice order")
		}
		if !op.SLOBoundaryLocated || op.SLONeverMet {
			t.Fatalf("expected boundary located, got %+v", op)
		}
		if op.SLOMetLoad == nil || *op.SLOMetLoad != 8 || op.SLOUtilization == nil || *op.SLOUtilization != 0.9 || op.SLOGoodputRps == nil || *op.SLOGoodputRps != 5 {
			t.Fatalf("unexpected knee metrics: %+v", op)
		}
		if op.SLOViolationPoint == nil || op.SLOViolationPoint.SimulationID != "s-16" || op.SLOViolationPoint.Load != 16 {
			t.Fatalf("unexpected violation point: %+v", op.SLOViolationPoint)
		}
		if strings.Join(op.SLOViolationPoint.ViolatedMetrics, ",") != "p95TpotMs,p95TtftMs" {
			t.Fatalf("unexpected violatedMetrics: %v", op.SLOViolationPoint.ViolatedMetrics)
		}
		if op.RecommendedDynamoPreset != PresetDisaggregated {
			t.Fatalf("expected dynamo-disagg when both TTFT and TPOT violated, got %q", op.RecommendedDynamoPreset)
		}
	})

	t.Run("slo never met and preset recommendations", func(t *testing.T) {
		runs := []SimulationSummary{{
			SimulationID: "s-fail",
			Load:         4,
			TraceID:      "rag-shared-prefix-4k",
			InputTokens:  2048,
			ClientMetrics: &store.ClientMetrics{
				TTFTP95Ms:      130,
				TPOTP95Ms:      15,
				RequestRateRps: 2,
			},
		}}
		op := DeriveOperatingPoints(runs, targets)
		if !op.SLONeverMet || op.SLOBoundaryLocated || op.SLOMetLoad != nil {
			t.Fatalf("expected SLONeverMet=true, got %+v", op)
		}
		if op.RecommendedDynamoPreset != PresetKVRouter {
			t.Fatalf("expected dynamo-kv-router for RAG prefix trace, got %q", op.RecommendedDynamoPreset)
		}

		// Missing metrics must NOT report SLONeverMet.
		missingOp := DeriveOperatingPoints([]SimulationSummary{{SimulationID: "s-empty", Load: 2}}, targets)
		if missingOp.SLONeverMet {
			t.Fatalf("expected SLONeverMet=false when no run has evaluated metrics, got %+v", missingOp)
		}
	})
}

func TestCompareHTTPValidationDeltasAndWarnings(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()

	depA := store.DeploymentRecord{
		ID:        "dep-a",
		Name:      "agg-a",
		ClusterID: "cls-1",
		Model:     "Qwen/Qwen3-8B",
		Preset:    PresetAggregated,
		Engine:    "vllm",
		Replicas:  2,
		TensorPar: 2,
	}
	depB := store.DeploymentRecord{
		ID:        "dep-b",
		Name:      "disagg-b",
		ClusterID: "cls-2",
		Model:     "meta-llama/Llama-3.1-8B",
		Preset:    PresetDisaggregated,
		Engine:    "sglang",
		Replicas:  1,
		TensorPar: 2,
		Roles: &store.DeploymentRoles{
			Prefill: &store.RoleConfig{Replicas: 1, TensorParallelSize: 2},
			Decode:  &store.RoleConfig{Replicas: 2, TensorParallelSize: 2},
		},
	}
	_ = st.SaveDeployment(ctx, depA)
	_ = st.SaveDeployment(ctx, depB)

	_ = st.CreateSimulationRun(ctx, store.SimulationRun{
		ID:           "sim-1",
		DeploymentID: depA.ID,
		ClusterID:    depA.ClusterID,
		Status:       "succeeded",
		Config:       store.SimulationConfig{TraceID: "chat-short-1k", Concurrency: 4, InputTokens: 896, OutputTokens: 256},
		ClientMetrics: &store.ClientMetrics{
			TTFTAvgMs:              50,
			TTFTP95Ms:              80,
			TTFTP99Ms:              100,
			TPOTAvgMs:              10,
			TPOTP95Ms:              15,
			TPOTP99Ms:              20,
			E2EAvgMs:               500,
			E2EP95Ms:               700,
			E2EP99Ms:               900,
			OutputThroughputTokSec: 1000,
			RequestRateRps:         4,
			ErrorRate:              0,
		},
		CreatedAt: time.Now().UTC(),
	})
	_ = st.CreateSimulationRun(ctx, store.SimulationRun{
		ID:           "sim-2",
		DeploymentID: depB.ID,
		ClusterID:    depB.ClusterID,
		Status:       "succeeded",
		Config:       store.SimulationConfig{TraceID: "rag-shared-prefix-4k", Concurrency: 8, InputTokens: 4096, OutputTokens: 384},
		ClientMetrics: &store.ClientMetrics{
			TTFTAvgMs:              40,
			TTFTP95Ms:              120,
			TTFTP99Ms:              150,
			TPOTAvgMs:              12,
			TPOTP95Ms:              18,
			TPOTP99Ms:              24,
			E2EAvgMs:               600,
			E2EP95Ms:               840,
			E2EP99Ms:               1080,
			OutputThroughputTokSec: 1500,
			RequestRateRps:         6,
			ErrorRate:              0,
		},
		CreatedAt: time.Now().UTC(),
	})

	localNow := time.Date(2026, 12, 19, 14, 0, 0, 0, time.UTC)
	remoteNow := localNow.Add(20 * time.Second)
	promSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(fmt.Sprintf(`{"status":"success","data":{"resultType":"scalar","result":[%d,"%d"]}}`, remoteNow.Unix(), remoteNow.Unix())))
	}))
	defer promSrv.Close()

	h := NewHandler(st, HandlerOptions{
		PrometheusURL:             promSrv.URL,
		ClockSkewThresholdSeconds: 5,
		NowFunc:                   func() time.Time { return localNow },
	})

	postCompare := func(payload any) *httptest.ResponseRecorder {
		body, _ := json.Marshal(payload)
		req := httptest.NewRequest(http.MethodPost, "/api/v1/evaluations/compare", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.Compare(rec, req)
		return rec
	}

	tooMany := make([]string, 21)
	for i := range tooMany {
		tooMany[i] = fmt.Sprintf("sim-%d", i)
	}
	badCases := []struct {
		name    string
		payload CompareRequest
		status  int
	}{
		{"empty ids", CompareRequest{SimulationIDs: []string{}}, http.StatusBadRequest},
		{"more than 20 ids", CompareRequest{SimulationIDs: tooMany}, http.StatusBadRequest},
		{"empty id entry", CompareRequest{SimulationIDs: []string{"sim-1", "   "}}, http.StatusBadRequest},
		{"duplicate ids", CompareRequest{SimulationIDs: []string{"sim-1", "sim-1"}}, http.StatusBadRequest},
		{"invalid baseline", CompareRequest{SimulationIDs: []string{"sim-1", "sim-2"}, BaselineID: "sim-999"}, http.StatusBadRequest},
		{"invalid zero slo target", CompareRequest{SimulationIDs: []string{"sim-1"}, SLOTargets: &SLOTargets{AvgTTFTMs: fptr(0)}}, http.StatusBadRequest},
		{"missing simulation", CompareRequest{SimulationIDs: []string{"sim-1", "sim-missing"}}, http.StatusNotFound},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			rec := postCompare(tc.payload)
			if rec.Code != tc.status {
				t.Fatalf("got status %d, want %d: %s", rec.Code, tc.status, rec.Body.String())
			}
		})
	}

	rec := postCompare(CompareRequest{
		SimulationIDs: []string{"sim-1", "sim-2"},
		SLOTargets:    &SLOTargets{P95TTFTMs: fptr(100)},
	})
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d: %s", rec.Code, rec.Body.String())
	}
	var resp CompareResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.BaselineID != "sim-1" || resp.Scope != "graph" || len(resp.Runs) != 2 {
		t.Fatalf("unexpected compare envelope: %+v", resp)
	}
	r2 := resp.Runs[1]
	if r2.DeltaVsBaseline == nil || r2.DeltaVsBaseline.TTFTAvgMs == nil || r2.DeltaVsBaseline.TTFTAvgMs.Absolute != -10 || *r2.DeltaVsBaseline.TTFTAvgMs.Percent != -20 {
		t.Fatalf("unexpected TTFT delta: %+v", r2.DeltaVsBaseline)
	}
	if r2.DeltaVsBaseline.OutputThroughputTokSec == nil || r2.DeltaVsBaseline.OutputThroughputTokSec.Absolute != 500 || *r2.DeltaVsBaseline.OutputThroughputTokSec.Percent != 50 {
		t.Fatalf("unexpected throughput delta: %+v", r2.DeltaVsBaseline.OutputThroughputTokSec)
	}
	if r2.GraphScope.TotalGPUs != 6 || resp.Runs[0].GraphScope.TotalGPUs != 4 {
		t.Fatalf("unexpected GPU totals: r0=%d r1=%d", resp.Runs[0].GraphScope.TotalGPUs, r2.GraphScope.TotalGPUs)
	}
	if !resp.OperatingPoints.SLOBoundaryLocated || resp.OperatingPoints.RecommendedDynamoPreset != PresetKVRouter {
		t.Fatalf("unexpected operating points: %+v", resp.OperatingPoints)
	}
	joinedWarnings := strings.Join(resp.Warnings, " | ")
	for _, want := range []string{"mixed models", "mixed clusters", "differing deployment modes", "mixed inference engines", "differing workload traces", "clock skew detected"} {
		if !strings.Contains(joinedWarnings, want) {
			t.Fatalf("expected warning containing %q in %q", want, joinedWarnings)
		}
	}

	// Zero-baseline guard produces nil percent delta.
	zeroDelta := computeMetricDelta(0, 42)
	if zeroDelta == nil || zeroDelta.Absolute != 42 || zeroDelta.Percent != nil {
		t.Fatalf("expected nil percent for zero baseline, got %+v", zeroDelta)
	}
}
