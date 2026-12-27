// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package estimate

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/config"
	"github.com/gpuvortex/gpuvortex/internal/k8s"
	"github.com/gpuvortex/gpuvortex/internal/redact"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

func intPtr(v int) *int         { return &v }
func floatPtr(v float64) *float64 { return &v }

func newEstimateMux(svc *Service) *http.ServeMux {
	h := NewHandler(svc)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/v1/estimate/status", h.Status)
	mux.HandleFunc("POST /api/v1/estimate/support", h.Support)
	mux.HandleFunc("POST /api/v1/estimate/replay", h.Replay)
	mux.HandleFunc("POST /api/v1/estimate/recommend", h.Recommend)
	mux.HandleFunc("GET /api/v1/estimate/runs", h.ListRuns)
	mux.HandleFunc("GET /api/v1/estimate/runs/{id}", h.GetRun)
	return mux
}

func postJSON(t *testing.T, h http.Handler, path string, body any) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(body); err != nil {
		t.Fatalf("encode request: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, path, &buf)
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestStubProviderDeterministicReplayAndRecommend(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	svc := NewService(NewStubProvider(), st, ServiceOptions{
		Mode:           config.AISimulateModeStub,
		MaxConcurrency: 2,
		Timeout:        30 * time.Second,
	})
	mux := newEstimateMux(svc)

	statusRec := httptest.NewRecorder()
	mux.ServeHTTP(statusRec, httptest.NewRequest(http.MethodGet, "/api/v1/estimate/status", nil))
	if statusRec.Code != http.StatusOK {
		t.Fatalf("status HTTP %d: %s", statusRec.Code, statusRec.Body.String())
	}
	var status EstimateStatusResponse
	if err := json.Unmarshal(statusRec.Body.Bytes(), &status); err != nil {
		t.Fatalf("unmarshal status: %v", err)
	}
	if !status.Available || status.Mode != "stub" || status.RuntimeProfile != RuntimeProfileEngineReplayV1 || status.MaxConcurrency != 2 || status.TimeoutSeconds != 30 {
		t.Fatalf("unexpected status response: %+v", status)
	}

	// Support valid + unsupported engine.
	supOK := postJSON(t, mux, "/api/v1/estimate/support", SupportRequest{
		ClusterID: "cls-1",
		Model:     "Qwen/Qwen3-8B",
		GPUSku:    "H100-80GB",
		Engine:    EngineVLLM,
		Preset:    PresetDisaggregated,
	})
	if supOK.Code != http.StatusOK {
		t.Fatalf("support valid HTTP %d: %s", supOK.Code, supOK.Body.String())
	}
	var supOKResp SupportResponse
	_ = json.Unmarshal(supOK.Body.Bytes(), &supOKResp)
	if !supOKResp.Supported || supOKResp.RunID == "" || supOKResp.RuntimeProfile != RuntimeProfileEngineReplayV1 {
		t.Fatalf("unexpected support response: %+v", supOKResp)
	}

	supBad := postJSON(t, mux, "/api/v1/estimate/support", SupportRequest{
		Model:  "Qwen/Qwen3-8B",
		Engine: "unknown-engine",
	})
	if supBad.Code != http.StatusOK {
		t.Fatalf("support unsupported engine HTTP %d: %s", supBad.Code, supBad.Body.String())
	}
	var supBadResp SupportResponse
	_ = json.Unmarshal(supBad.Body.Bytes(), &supBadResp)
	if supBadResp.Supported || supBadResp.Reason == "" {
		t.Fatalf("expected unsupported=true with reason, got %+v", supBadResp)
	}

	// Replay is strictly deterministic.
	replayReq := ReplayRequest{
		ClusterID:    "cls-1",
		Model:        "Qwen/Qwen3-8B",
		GPUSku:       "H100-80GB",
		Preset:       PresetDisaggregated,
		Engine:       EngineVLLM,
		Quantization: "bf16",
		Roles: &DeploymentRoles{
			Prefill: &RoleConfig{Replicas: 1, TensorParallelSize: 2},
			Decode:  &RoleConfig{Replicas: 1, TensorParallelSize: 2},
		},
		Workload: WorkloadConfig{
			InputTokens:       1024,
			OutputTokens:      256,
			TargetConcurrency: intPtr(16),
		},
	}
	r1, err := svc.Replay(ctx, replayReq)
	if err != nil {
		t.Fatalf("Replay 1: %v", err)
	}
	r2, err := svc.Replay(ctx, replayReq)
	if err != nil {
		t.Fatalf("Replay 2: %v", err)
	}
	if r1.RunID == "" || r2.RunID == "" || r1.RunID == r2.RunID {
		t.Fatalf("expected unique run IDs, got %q and %q", r1.RunID, r2.RunID)
	}
	if r1.TTFTMs != r2.TTFTMs || r1.TPOTMs != r2.TPOTMs || r1.ITLMs != r2.ITLMs || r1.E2EMs != r2.E2EMs || r1.ThroughputTokensPerSec != r2.ThroughputTokensPerSec || r1.TotalGPUs != 4 {
		t.Fatalf("expected deterministic identical replay metrics, got r1=%+v r2=%+v", r1, r2)
	}
	if r1.RequestAccounting.CompletedRequests <= 0 || r1.RequestAccounting.TotalOutputTokens <= 0 {
		t.Fatalf("expected positive token accounting, got %+v", r1.RequestAccounting)
	}

	// Valid vLLM CPU offload increases prefix reuse and records offloaded tokens.
	offloadReq := replayReq
	offloadReq.Offload = &OffloadConfig{
		Enabled:              true,
		CPUKVCacheGiB:        64,
		PrefixCachingEnabled: true,
	}
	offResp, err := svc.Replay(ctx, offloadReq)
	if err != nil {
		t.Fatalf("Replay with offload: %v", err)
	}
	if offResp.PrefixCacheReusedRatio <= r1.PrefixCacheReusedRatio || offResp.RequestAccounting.OffloadedTokens <= 0 {
		t.Fatalf("expected offload to boost reuse and track offloadedTokens, base=%+v offload=%+v", r1, offResp)
	}

	// Recommend returns Dynamo-ready aggregate and disaggregated candidates across strategies/objectives.
	recPareto, err := svc.Recommend(ctx, RecommendRequest{
		ClusterID: "cls-1",
		Model:     "Qwen/Qwen3-8B",
		GPUSku:    "H100-80GB",
		Objective: ObjectiveFindConfiguration,
		Strategy:  StrategyPareto,
		Workload: WorkloadConfig{
			InputTokens:       512,
			OutputTokens:      128,
			TargetConcurrency: intPtr(16),
		},
		SLA: &SLAConfig{
			TTFTTargetMs: floatPtr(200),
			TPOTTargetMs: floatPtr(40),
		},
		SearchSpace: &SearchSpaceConfig{
			MaxTotalGPUs: 8,
		},
		MaxCandidates: 6,
	})
	if err != nil {
		t.Fatalf("Recommend pareto: %v", err)
	}
	if len(recPareto.Candidates) == 0 || len(recPareto.Candidates) > 6 {
		t.Fatalf("unexpected pareto candidate count: %d", len(recPareto.Candidates))
	}
	var sawAgg, sawDisagg bool
	for i, c := range recPareto.Candidates {
		if c.Rank != i+1 {
			t.Fatalf("expected 1-based rank %d, got %d", i+1, c.Rank)
		}
		if c.Preset == PresetDisaggregated {
			sawDisagg = true
			if c.Roles.Prefill == nil || c.Roles.Decode == nil {
				t.Fatalf("disaggregated candidate missing prefill/decode roles: %+v", c)
			}
		} else {
			sawAgg = true
			if c.Roles.Worker == nil {
				t.Fatalf("aggregated candidate missing worker role: %+v", c)
			}
		}
	}
	if !sawAgg || !sawDisagg {
		t.Fatalf("expected both aggregate and disaggregated candidates, sawAgg=%v sawDisagg=%v", sawAgg, sawDisagg)
	}

	recMinGPU, err := svc.Recommend(ctx, RecommendRequest{
		ClusterID: "cls-1",
		Model:     "Qwen/Qwen3-8B",
		GPUSku:    "H100-80GB",
		Objective: ObjectiveFindCapacity,
		Strategy:  StrategyMinGPUs,
		Workload: WorkloadConfig{
			InputTokens:  512,
			OutputTokens: 128,
		},
		SLA: &SLAConfig{
			E2ETargetMs: floatPtr(5000),
		},
		SearchSpace: &SearchSpaceConfig{
			MaxTotalGPUs: 8,
		},
		MaxCandidates: 4,
	})
	if err != nil {
		t.Fatalf("Recommend min_gpus: %v", err)
	}
	if len(recMinGPU.Candidates) == 0 {
		t.Fatal("expected min_gpus candidates")
	}
	for i := 1; i < len(recMinGPU.Candidates); i++ {
		prev, cur := recMinGPU.Candidates[i-1], recMinGPU.Candidates[i]
		if prev.SLAMet == cur.SLAMet && prev.TotalGPUs > cur.TotalGPUs {
			t.Fatalf("expected min_gpus ascending TotalGPUs order, got %d before %d", prev.TotalGPUs, cur.TotalGPUs)
		}
	}

	// List/filter/get runs and 404 on missing run ID.
	runsRec := httptest.NewRecorder()
	mux.ServeHTTP(runsRec, httptest.NewRequest(http.MethodGet, "/api/v1/estimate/runs?kind=recommend&clusterId=cls-1&limit=1", nil))
	if runsRec.Code != http.StatusOK {
		t.Fatalf("list runs HTTP %d: %s", runsRec.Code, runsRec.Body.String())
	}
	var listResp struct {
		Items []EstimateRunRecord `json:"items"`
	}
	if err := json.Unmarshal(runsRec.Body.Bytes(), &listResp); err != nil {
		t.Fatalf("unmarshal runs: %v", err)
	}
	if len(listResp.Items) != 1 || listResp.Items[0].Kind != RunKindRecommend || listResp.Items[0].Status != RunStatusSucceeded {
		t.Fatalf("unexpected filtered runs: %+v", listResp.Items)
	}

	getRec := httptest.NewRecorder()
	mux.ServeHTTP(getRec, httptest.NewRequest(http.MethodGet, "/api/v1/estimate/runs/"+r1.RunID, nil))
	if getRec.Code != http.StatusOK || !strings.Contains(getRec.Body.String(), `"kind":"replay"`) {
		t.Fatalf("expected 200 getting replay run %s, got %d: %s", r1.RunID, getRec.Code, getRec.Body.String())
	}

	missingRec := httptest.NewRecorder()
	mux.ServeHTTP(missingRec, httptest.NewRequest(http.MethodGet, "/api/v1/estimate/runs/est-missing", nil))
	if missingRec.Code != http.StatusNotFound || !strings.Contains(missingRec.Body.String(), "estimate_run_not_found") {
		t.Fatalf("expected 404 estimate_run_not_found, got %d: %s", missingRec.Code, missingRec.Body.String())
	}
}

func TestValidationWorkloadOffloadAndEnums(t *testing.T) {
	st := store.NewMemoryStore()
	svc := NewService(NewStubProvider(), st, ServiceOptions{Mode: config.AISimulateModeStub})
	mux := newEstimateMux(svc)

	// Mutually exclusive targetConcurrency and targetRequestRate -> 400 invalid_workload.
	for _, path := range []string{"/api/v1/estimate/replay", "/api/v1/estimate/recommend"} {
		rec := postJSON(t, mux, path, map[string]any{
			"model": "Qwen/Qwen3-8B",
			"workload": map[string]any{
				"inputTokens":       512,
				"outputTokens":      128,
				"targetConcurrency": 8,
				"targetRequestRate": 2.5,
			},
		})
		if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "invalid_workload") {
			t.Fatalf("%s: expected 400 invalid_workload, got %d: %s", path, rec.Code, rec.Body.String())
		}
	}

	// Offload validation -> 422 invalid_offload_config.
	offloadCases := []struct {
		name string
		path string
		body map[string]any
	}{
		{
			name: "replay non-vllm sglang",
			path: "/api/v1/estimate/replay",
			body: map[string]any{
				"model":  "Qwen/Qwen3-8B",
				"engine": EngineSGLang,
				"offload": map[string]any{
					"enabled":              true,
					"prefixCachingEnabled": true,
					"cpuKvCacheGiB":        32,
				},
			},
		},
		{
			name: "replay non-vllm trtllm",
			path: "/api/v1/estimate/replay",
			body: map[string]any{
				"model":  "Qwen/Qwen3-8B",
				"engine": EngineTRTLLM,
				"offload": map[string]any{
					"enabled":              true,
					"prefixCachingEnabled": true,
					"cpuKvCacheGiB":        32,
				},
			},
		},
		{
			name: "replay prefix caching disabled",
			path: "/api/v1/estimate/replay",
			body: map[string]any{
				"model":  "Qwen/Qwen3-8B",
				"engine": EngineVLLM,
				"offload": map[string]any{
					"enabled":              true,
					"prefixCachingEnabled": false,
					"cpuKvCacheGiB":        32,
				},
			},
		},
		{
			name: "replay zero cpuKvCacheGiB",
			path: "/api/v1/estimate/replay",
			body: map[string]any{
				"model":  "Qwen/Qwen3-8B",
				"engine": EngineVLLM,
				"offload": map[string]any{
					"enabled":              true,
					"prefixCachingEnabled": true,
					"cpuKvCacheGiB":        0,
				},
			},
		},
		{
			name: "recommend searchSpace includes non-vllm",
			path: "/api/v1/estimate/recommend",
			body: map[string]any{
				"model": "Qwen/Qwen3-8B",
				"searchSpace": map[string]any{
					"engines": []string{EngineVLLM, EngineSGLang},
				},
				"offload": map[string]any{
					"enabled":              true,
					"prefixCachingEnabled": true,
					"cpuKvCacheGiB":        16,
				},
			},
		},
	}
	for _, tc := range offloadCases {
		rec := postJSON(t, mux, tc.path, tc.body)
		if rec.Code != http.StatusUnprocessableEntity || !strings.Contains(rec.Body.String(), "invalid_offload_config") {
			t.Fatalf("%s: expected 422 invalid_offload_config, got %d: %s", tc.name, rec.Code, rec.Body.String())
		}
	}

	// Unknown preset, objective, and strategy -> 400.
	badPreset := postJSON(t, mux, "/api/v1/estimate/replay", map[string]any{
		"model":  "Qwen/Qwen3-8B",
		"preset": "invalid-preset",
	})
	if badPreset.Code != http.StatusBadRequest || !strings.Contains(badPreset.Body.String(), "invalid_preset") {
		t.Fatalf("expected 400 invalid_preset, got %d: %s", badPreset.Code, badPreset.Body.String())
	}

	badObj := postJSON(t, mux, "/api/v1/estimate/recommend", map[string]any{
		"model":     "Qwen/Qwen3-8B",
		"objective": "invalid-objective",
	})
	if badObj.Code != http.StatusBadRequest || !strings.Contains(badObj.Body.String(), "invalid_objective") {
		t.Fatalf("expected 400 invalid_objective, got %d: %s", badObj.Code, badObj.Body.String())
	}

	badStrat := postJSON(t, mux, "/api/v1/estimate/recommend", map[string]any{
		"model":    "Qwen/Qwen3-8B",
		"strategy": "invalid-strategy",
	})
	if badStrat.Code != http.StatusBadRequest || !strings.Contains(badStrat.Body.String(), "invalid_strategy") {
		t.Fatalf("expected 400 invalid_strategy, got %d: %s", badStrat.Code, badStrat.Body.String())
	}
}

func TestConcurrencyAdmissionSaturation(t *testing.T) {
	for _, maxConc := range []int{1, 2} {
		started := make(chan string, maxConc+1)
		release := make(chan struct{})
		provider := NewStubProviderWithOptions(StubOptions{
			Started: started,
			Hook: func(ctx context.Context, _ string) error {
				select {
				case <-release:
					return nil
				case <-ctx.Done():
					return ctx.Err()
				}
			},
		})
		st := store.NewMemoryStore()
		svc := NewService(provider, st, ServiceOptions{
			Mode:           config.AISimulateModeStub,
			MaxConcurrency: maxConc,
			Timeout:        5 * time.Second,
		})
		mux := newEstimateMux(svc)

		var wg sync.WaitGroup
		results := make(chan int, maxConc)
		for i := 0; i < maxConc; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				rec := postJSON(t, mux, "/api/v1/estimate/replay", ReplayRequest{Model: "Qwen/Qwen3-8B"})
				results <- rec.Code
			}()
		}
		for i := 0; i < maxConc; i++ {
			select {
			case <-started:
			case <-time.After(2 * time.Second):
				t.Fatalf("maxConc=%d: timed out waiting for worker %d to start", maxConc, i)
			}
		}

		busy := postJSON(t, mux, "/api/v1/estimate/replay", ReplayRequest{Model: "Qwen/Qwen3-8B"})
		if busy.Code != http.StatusTooManyRequests || !strings.Contains(busy.Body.String(), "estimate_busy") {
			close(release)
			wg.Wait()
			t.Fatalf("maxConc=%d: expected 429 estimate_busy, got %d: %s", maxConc, busy.Code, busy.Body.String())
		}

		close(release)
		wg.Wait()
		close(results)
		for code := range results {
			if code != http.StatusOK {
				t.Fatalf("maxConc=%d: expected in-flight request 200, got %d", maxConc, code)
			}
		}

		// Slot must be released after completion.
		after := postJSON(t, mux, "/api/v1/estimate/replay", ReplayRequest{Model: "Qwen/Qwen3-8B"})
		if after.Code != http.StatusOK {
			t.Fatalf("maxConc=%d: expected 200 after slots freed, got %d: %s", maxConc, after.Code, after.Body.String())
		}
	}
}

func TestClientDisconnectCancellationAndDeadline(t *testing.T) {
	t.Run("client disconnect cancels provider and persists canceled run", func(t *testing.T) {
		started := make(chan string, 1)
		sawCanceled := make(chan bool, 1)
		provider := NewStubProviderWithOptions(StubOptions{
			Started: started,
			Hook: func(ctx context.Context, _ string) error {
				<-ctx.Done()
				sawCanceled <- errors.Is(ctx.Err(), context.Canceled)
				return ctx.Err()
			},
		})
		st := store.NewMemoryStore()
		svc := NewService(provider, st, ServiceOptions{
			Mode:           config.AISimulateModeStub,
			MaxConcurrency: 1,
			Timeout:        10 * time.Second,
		})
		mux := newEstimateMux(svc)

		reqCtx, cancel := context.WithCancel(context.Background())
		var buf bytes.Buffer
		_ = json.NewEncoder(&buf).Encode(ReplayRequest{Model: "Qwen/Qwen3-8B"})
		req := httptest.NewRequest(http.MethodPost, "/api/v1/estimate/replay", &buf).WithContext(reqCtx)
		req.Header.Set("Content-Type", "application/json")

		done := make(chan *httptest.ResponseRecorder, 1)
		go func() {
			rec := httptest.NewRecorder()
			mux.ServeHTTP(rec, req)
			done <- rec
		}()

		select {
		case <-started:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for provider start")
		}
		cancel()

		rec := <-done
		if rec.Code != 499 || !strings.Contains(rec.Body.String(), "estimate_canceled") {
			t.Fatalf("expected 499 estimate_canceled, got %d: %s", rec.Code, rec.Body.String())
		}
		if got := <-sawCanceled; !got {
			t.Fatal("expected provider to observe context.Canceled")
		}

		runs, err := st.ListEstimateRuns(context.Background())
		if err != nil || len(runs) != 1 || runs[0].Status != RunStatusCanceled {
			t.Fatalf("expected persisted canceled run, got runs=%+v err=%v", runs, err)
		}

		// Semaphore slot must be freed after cancellation.
		if len(svc.sem) != 0 {
			t.Fatalf("expected semaphore slot freed, occupied=%d", len(svc.sem))
		}
	})

	t.Run("hard deadline returns 504 and persists failed run", func(t *testing.T) {
		provider := NewStubProviderWithOptions(StubOptions{
			Delay: 2 * time.Second,
		})
		st := store.NewMemoryStore()
		svc := NewService(provider, st, ServiceOptions{
			Mode:           config.AISimulateModeStub,
			MaxConcurrency: 1,
			Timeout:        50 * time.Millisecond,
		})
		mux := newEstimateMux(svc)

		rec := postJSON(t, mux, "/api/v1/estimate/replay", ReplayRequest{Model: "Qwen/Qwen3-8B"})
		if rec.Code != http.StatusGatewayTimeout || !strings.Contains(rec.Body.String(), "estimate_timeout") {
			t.Fatalf("expected 504 estimate_timeout, got %d: %s", rec.Code, rec.Body.String())
		}
		runs, err := st.ListEstimateRuns(context.Background())
		if err != nil || len(runs) != 1 || runs[0].Status != RunStatusFailed {
			t.Fatalf("expected persisted failed timeout run, got runs=%+v err=%v", runs, err)
		}
		if len(svc.sem) != 0 {
			t.Fatalf("expected semaphore slot freed after timeout, occupied=%d", len(svc.sem))
		}
	})
}

func TestUnavailableAndProviderErrorsZeroFallbackAndRedaction(t *testing.T) {
	closedSrv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	closedURL := closedSrv.URL
	closedSrv.Close()

	cases := []struct {
		name string
		cfg  config.Config
	}{
		{
			name: "unconfigured http",
			cfg:  config.Config{AISimulateMode: config.AISimulateModeHTTP},
		},
		{
			name: "unconfigured subprocess",
			cfg:  config.Config{AISimulateMode: config.AISimulateModeSubprocess},
		},
		{
			name: "unreachable http",
			cfg: config.Config{
				AISimulateMode: config.AISimulateModeHTTP,
				AISimulateURL:  closedURL,
			},
		},
		{
			name: "missing subprocess binary",
			cfg: config.Config{
				AISimulateMode: config.AISimulateModeSubprocess,
				AISimulateBin:  "/nonexistent/gpuvortex-aisim-bin",
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			st := store.NewMemoryStore()
			provider := NewProviderFromConfig(tc.cfg)
			svc := NewService(provider, st, ServiceOptions{Mode: tc.cfg.AISimulateMode, MaxConcurrency: 2, Timeout: 10 * time.Second})
			mux := newEstimateMux(svc)

			statusRec := httptest.NewRecorder()
			mux.ServeHTTP(statusRec, httptest.NewRequest(http.MethodGet, "/api/v1/estimate/status", nil))
			var status EstimateStatusResponse
			_ = json.Unmarshal(statusRec.Body.Bytes(), &status)
			if status.Available || status.Mode != tc.cfg.AISimulateMode {
				t.Fatalf("expected available=false mode=%s, got %+v", tc.cfg.AISimulateMode, status)
			}

			for _, req := range []struct {
				path string
				body any
			}{
				{"/api/v1/estimate/support", SupportRequest{Model: "Qwen/Qwen3-8B"}},
				{"/api/v1/estimate/replay", ReplayRequest{Model: "Qwen/Qwen3-8B"}},
				{"/api/v1/estimate/recommend", RecommendRequest{Model: "Qwen/Qwen3-8B"}},
			} {
				rec := postJSON(t, mux, req.path, req.body)
				if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), "estimate_provider_unavailable") {
					t.Fatalf("%s: expected 503 estimate_provider_unavailable, got %d: %s", req.path, rec.Code, rec.Body.String())
				}
				if strings.Contains(rec.Body.String(), "ttftMs") || strings.Contains(rec.Body.String(), "candidates") {
					t.Fatalf("%s: unexpected fallback payload in error response: %s", req.path, rec.Body.String())
				}
			}

			runs, err := st.ListEstimateRuns(context.Background())
			if err != nil || len(runs) != 3 {
				t.Fatalf("expected 3 persisted failed runs, got %d err=%v", len(runs), err)
			}
			for _, r := range runs {
				if r.Status != RunStatusFailed {
					t.Fatalf("expected failed status, got %+v", r)
				}
			}
		})
	}

	// Provider runtime error with embedded secrets returns 502 redacted with zero fallback.
	const leakedToken = "hf_1234567890abcdef"
	const leakedURL = "https://admin:topsecret@sim.local/api"
	errProvider := NewStubProviderWithOptions(StubOptions{
		Hook: func(_ context.Context, _ string) error {
			return errors.New("upstream failed token=" + leakedToken + " url=" + leakedURL)
		},
	})
	st := store.NewMemoryStore()
	svc := NewService(errProvider, st, ServiceOptions{Mode: config.AISimulateModeStub})
	mux := newEstimateMux(svc)

	rec := postJSON(t, mux, "/api/v1/estimate/replay", ReplayRequest{Model: "Qwen/Qwen3-8B"})
	if rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "estimate_provider_failed") {
		t.Fatalf("expected 502 estimate_provider_failed, got %d: %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), leakedToken) || strings.Contains(rec.Body.String(), "topsecret") || redact.ContainsPlaintextSecret(rec.Body.String()) {
		t.Fatalf("expected redacted HTTP error body, got %s", rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), "ttftMs") || strings.Contains(rec.Body.String(), "throughputTokensPerSec") {
		t.Fatalf("unexpected fallback metrics in 502 response: %s", rec.Body.String())
	}

	runs, err := st.ListEstimateRuns(context.Background())
	if err != nil || len(runs) != 1 || runs[0].Status != RunStatusFailed {
		t.Fatalf("expected 1 failed persisted run, got %+v err=%v", runs, err)
	}
	if strings.Contains(runs[0].ErrorDetail, leakedToken) || strings.Contains(runs[0].ErrorDetail, "topsecret") || redact.ContainsPlaintextSecret(runs[0].ErrorDetail) {
		t.Fatalf("expected redacted persisted errorDetail, got %q", runs[0].ErrorDetail)
	}
}

type captureRecommendProvider struct {
	mu       sync.Mutex
	lastReq  RecommendRequest
	recResp  RecommendResponse
	recErr   error
	replays  []ReplayRequest
	replayFn func(ctx context.Context, req ReplayRequest) (ReplayResponse, error)
}

func (p *captureRecommendProvider) Health(_ context.Context) EstimateStatusResponse {
	return EstimateStatusResponse{Mode: "stub", Provider: "capture", Available: true, RuntimeProfile: RuntimeProfileEngineReplayV1}
}

func (p *captureRecommendProvider) Support(_ context.Context, _ SupportRequest) (SupportResponse, error) {
	return SupportResponse{Supported: true, RuntimeProfile: RuntimeProfileEngineReplayV1}, nil
}

func (p *captureRecommendProvider) Replay(ctx context.Context, req ReplayRequest) (ReplayResponse, error) {
	p.mu.Lock()
	p.replays = append(p.replays, req)
	fn := p.replayFn
	p.mu.Unlock()
	if fn != nil {
		return fn(ctx, req)
	}
	return NewStubProvider().Replay(ctx, req)
}

func (p *captureRecommendProvider) Recommend(_ context.Context, req RecommendRequest) (RecommendResponse, error) {
	p.mu.Lock()
	p.lastReq = req
	resp := p.recResp
	err := p.recErr
	p.mu.Unlock()
	return resp, err
}

func TestJointSearchPresetsOffloadAndReasons(t *testing.T) {
	ctx := context.Background()
	svc := NewService(NewStubProvider(), store.NewMemoryStore(), ServiceOptions{Mode: config.AISimulateModeStub})

	resp, err := svc.Recommend(ctx, RecommendRequest{
		Model:         "Qwen/Qwen3-8B",
		GPUSku:        "H100-80GB",
		JointSearch:   true,
		Strategy:      StrategyPareto,
		MaxCandidates: 8,
	})
	if err != nil {
		t.Fatalf("JointSearch recommend: %v", err)
	}
	if len(resp.Candidates) == 0 {
		t.Fatal("expected non-empty joint search candidates")
	}
	var sawAgg, sawKV, sawDisagg, sawOffload bool
	for i, c := range resp.Candidates {
		if c.Rank != i+1 {
			t.Fatalf("expected 1-based rank %d, got %d", i+1, c.Rank)
		}
		if c.ScoreSource != ScoreSourceAISimulate || c.Score <= 0 {
			t.Fatalf("expected positive scoreSource=%q, got score=%v source=%q", ScoreSourceAISimulate, c.Score, c.ScoreSource)
		}
		if i == 0 {
			if c.SelectionReason == "" || c.AlternativeReason != "" {
				t.Fatalf("expected selectionReason only on rank #1, got %+v", c)
			}
		} else {
			if c.AlternativeReason == "" || c.SelectionReason != "" {
				t.Fatalf("expected alternativeReason only on rank #%d, got %+v", i+1, c)
			}
		}
		switch c.Preset {
		case PresetAggregated:
			sawAgg = true
		case PresetKVRouter:
			sawKV = true
		case PresetDisaggregated:
			sawDisagg = true
		}
		if c.Offload != nil && c.Offload.Enabled {
			sawOffload = true
			if c.Engine != EngineVLLM {
				t.Fatalf("expected offload only on vllm, got %q", c.Engine)
			}
			if !containsString(c.EstablishedOptimizations, "cpu_kv_offload") || !containsString(c.EstablishedOptimizations, "prefix_caching") {
				t.Fatalf("expected cpu_kv_offload and prefix_caching in establishedOptimizations, got %+v", c.EstablishedOptimizations)
			}
		}
	}
	if !sawAgg || !sawKV || !sawDisagg || !sawOffload {
		t.Fatalf("expected all 3 presets + vllm offload, got agg=%v kv=%v disagg=%v offload=%v", sawAgg, sawKV, sawDisagg, sawOffload)
	}

	// sglang jointSearch must not emit CPU KV-cache offload candidates.
	sglangResp, err := svc.Recommend(ctx, RecommendRequest{
		Model:         "Qwen/Qwen3-8B",
		Engine:        EngineSGLang,
		JointSearch:   true,
		MaxCandidates: 8,
	})
	if err != nil {
		t.Fatalf("sglang JointSearch recommend: %v", err)
	}
	for _, c := range sglangResp.Candidates {
		if c.Offload != nil && c.Offload.Enabled {
			t.Fatalf("unexpected offload candidate on sglang: %+v", c)
		}
		if containsString(c.EstablishedOptimizations, "cpu_kv_offload") {
			t.Fatalf("unexpected cpu_kv_offload claim on sglang: %+v", c)
		}
	}
}

func TestOneDecimalTieBreakFavorsMoreOptimizationsAndSecondaryKeys(t *testing.T) {
	ctx := context.Background()
	svc := NewService(NewStubProviderWithOptions(StubOptions{ForceTieBreakPair: true}), store.NewMemoryStore(), ServiceOptions{Mode: config.AISimulateModeStub})

	resp, err := svc.Recommend(ctx, RecommendRequest{
		Model:       "Qwen/Qwen3-8B",
		JointSearch: true,
	})
	if err != nil {
		t.Fatalf("ForceTieBreakPair recommend: %v", err)
	}
	if len(resp.Candidates) != 2 {
		t.Fatalf("expected 2 tie-break candidates, got %d", len(resp.Candidates))
	}
	first, second := resp.Candidates[0], resp.Candidates[1]
	if first.Preset != PresetKVRouter || first.Score != 99.41 {
		t.Fatalf("expected dynamo-kv-router (99.41) to beat dynamo-agg (99.44) via 1-decimal tie-break, got rank1=%+v rank2=%+v", first, second)
	}
	if len(first.EstablishedOptimizations) <= len(second.EstablishedOptimizations) {
		t.Fatalf("expected rank #1 to carry more optimizations, got %v vs %v", first.EstablishedOptimizations, second.EstablishedOptimizations)
	}
	if !strings.Contains(first.SelectionReason, "1-decimal tie-break") {
		t.Fatalf("expected 1-decimal tie-break note in selectionReason, got %q", first.SelectionReason)
	}
	if !strings.Contains(second.AlternativeReason, "fewer established optimizations") {
		t.Fatalf("expected fewer established optimizations note in alternativeReason, got %q", second.AlternativeReason)
	}

	// Verify secondary tie-breakers: totalGpus asc, throughput desc, e2eMs asc, preset/engine asc.
	tieCands := []RecommendationCandidate{
		{Preset: PresetAggregated, Engine: EngineVLLM, Quantization: "bf16", TotalGPUs: 4, SLAMet: true, Score: 90.02, PredictedMetrics: PredictedMetrics{ThroughputTokensPerSec: 1500, E2EMs: 1200}},
		{Preset: PresetAggregated, Engine: EngineVLLM, Quantization: "bf16", TotalGPUs: 2, SLAMet: true, Score: 90.01, PredictedMetrics: PredictedMetrics{ThroughputTokensPerSec: 1200, E2EMs: 1300}},
		{Preset: PresetKVRouter, Engine: EngineVLLM, Quantization: "bf16", TotalGPUs: 2, SLAMet: true, Score: 90.03, PredictedMetrics: PredictedMetrics{ThroughputTokensPerSec: 1400, E2EMs: 1300}},
		{Preset: PresetAggregated, Engine: EngineTRTLLM, Quantization: "bf16", TotalGPUs: 2, SLAMet: true, Score: 90.00, PredictedMetrics: PredictedMetrics{ThroughputTokensPerSec: 1400, E2EMs: 1250}},
		{Preset: PresetAggregated, Engine: EngineSGLang, Quantization: "bf16", TotalGPUs: 2, SLAMet: true, Score: 90.00, PredictedMetrics: PredictedMetrics{ThroughputTokensPerSec: 1400, E2EMs: 1250}},
	}
	for i := range tieCands {
		tieCands[i].EstablishedOptimizations = deriveEstablishedOptimizations(tieCands[i])
	}
	ranked := finalizeCandidates(tieCands, StrategyPareto, ObjectiveFindConfiguration, 10, false)
	if ranked[0].Preset != PresetKVRouter || ranked[0].TotalGPUs != 2 || ranked[0].PredictedMetrics.ThroughputTokensPerSec != 1400 {
		t.Fatalf("expected kv-router 2-GPU 1400 tok/s first, got %+v", ranked[0])
	}
	// Note: kv-router has 1 optimization (kv_aware_routing) so it beats 0-opt agg.
	// Among 2-GPU 1400 tok/s 1250ms agg candidates, sglang precedes trtllm deterministically.
	if ranked[1].Engine != EngineSGLang || ranked[2].Engine != EngineTRTLLM {
		t.Fatalf("expected sglang before trtllm on final tie-break, got rank2=%s rank3=%s", ranked[1].Engine, ranked[2].Engine)
	}
	if ranked[3].TotalGPUs != 2 || ranked[4].TotalGPUs != 4 {
		t.Fatalf("expected 2-GPU before 4-GPU, got rank4=%d rank5=%d", ranked[3].TotalGPUs, ranked[4].TotalGPUs)
	}
}

func TestSearchSpaceExclusionAndHonestEmptyResponse(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()

	// Inject invalid candidates alongside valid stub candidates -> invalid ones excluded cleanly.
	prov := NewStubProviderWithOptions(StubOptions{
		InjectCandidates: func(_ RecommendRequest) []RecommendationCandidate {
			return []RecommendationCandidate{
				{
					Preset:           "invalid-preset",
					Engine:           EngineVLLM,
					TotalGPUs:        2,
					Roles:            DeploymentRoles{Worker: &RoleConfig{Replicas: 2, TensorParallelSize: 1}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 20, TPOTMs: 8, ITLMs: 8.4, E2EMs: 1000, ThroughputTokensPerSec: 1200},
				},
				{
					Preset:           PresetAggregated,
					Engine:           EngineVLLM,
					TotalGPUs:        16,
					Roles:            DeploymentRoles{Worker: &RoleConfig{Replicas: 4, TensorParallelSize: 4}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 20, TPOTMs: 8, ITLMs: 8.4, E2EMs: 1000, ThroughputTokensPerSec: 1200},
				},
				{
					Preset:           PresetAggregated,
					Engine:           EngineVLLM,
					TotalGPUs:        2,
					Roles:            DeploymentRoles{Worker: &RoleConfig{Replicas: 2, TensorParallelSize: 1, PipelineParallelSize: 3}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 20, TPOTMs: 8, ITLMs: 8.4, E2EMs: 1000, ThroughputTokensPerSec: 1200},
				},
				{
					Preset:           PresetAggregated,
					Engine:           EngineSGLang,
					TotalGPUs:        2,
					Offload:          &OffloadConfig{Enabled: true, CPUKVCacheGiB: 32, PrefixCachingEnabled: true},
					Roles:            DeploymentRoles{Worker: &RoleConfig{Replicas: 2, TensorParallelSize: 1}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 20, TPOTMs: 8, ITLMs: 8.4, E2EMs: 1000, ThroughputTokensPerSec: 1200},
				},
				{
					Preset:           PresetAggregated,
					Engine:           EngineVLLM,
					TotalGPUs:        2,
					Offload:          &OffloadConfig{Enabled: true, CPUKVCacheGiB: 32, PrefixCachingEnabled: false},
					Roles:            DeploymentRoles{Worker: &RoleConfig{Replicas: 2, TensorParallelSize: 1}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 20, TPOTMs: 8, ITLMs: 8.4, E2EMs: 1000, ThroughputTokensPerSec: 1200},
				},
			}
		},
	})
	svc := NewService(prov, st, ServiceOptions{Mode: config.AISimulateModeStub})
	resp, err := svc.Recommend(ctx, RecommendRequest{
		Model: "Qwen/Qwen3-8B",
		SearchSpace: &SearchSpaceConfig{
			Engines:      []string{EngineVLLM, EngineSGLang},
			MaxTotalGPUs: 4,
			Worker: &RoleSearchBounds{
				TensorParallelSize:   IntBounds{Min: 1, Max: 2},
				PipelineParallelSize: IntBounds{Min: 1, Max: 1},
			},
		},
	})
	if err != nil {
		t.Fatalf("Recommend with injected invalid candidates: %v", err)
	}
	if len(resp.ExcludedCandidates) != 5 {
		t.Fatalf("expected 5 excluded candidates, got %d: %+v", len(resp.ExcludedCandidates), resp.ExcludedCandidates)
	}
	if len(resp.Candidates) == 0 {
		t.Fatal("expected valid surviving candidates alongside excluded list")
	}

	// Zero surviving candidates returns [] with excludedCandidates and warning (zero fabricated drafts).
	allBad := &captureRecommendProvider{
		recResp: RecommendResponse{
			RuntimeProfile: RuntimeProfileEngineReplayV1,
			Candidates: []RecommendationCandidate{
				{
					Preset:           PresetAggregated,
					Engine:           EngineVLLM,
					TotalGPUs:        64,
					Roles:            DeploymentRoles{Worker: &RoleConfig{Replicas: 8, TensorParallelSize: 8}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 20, TPOTMs: 8, ITLMs: 8.4, E2EMs: 1000, ThroughputTokensPerSec: 5000},
				},
			},
		},
	}
	emptySvc := NewService(allBad, st, ServiceOptions{Mode: config.AISimulateModeStub})
	emptyResp, err := emptySvc.Recommend(ctx, RecommendRequest{
		Model:       "Qwen/Qwen3-8B",
		SearchSpace: &SearchSpaceConfig{MaxTotalGPUs: 8},
	})
	if err != nil {
		t.Fatalf("all-excluded Recommend: %v", err)
	}
	if emptyResp.Candidates == nil || len(emptyResp.Candidates) != 0 {
		t.Fatalf("expected empty non-nil candidates slice, got %+v", emptyResp.Candidates)
	}
	if len(emptyResp.ExcludedCandidates) != 1 || len(emptyResp.Warnings) == 0 {
		t.Fatalf("expected excludedCandidates and warning on zero survivors, got %+v", emptyResp)
	}
	if !strings.Contains(strings.Join(emptyResp.Warnings, " "), "zero candidates satisfied") {
		t.Fatalf("expected honest zero-candidates warning, got %+v", emptyResp.Warnings)
	}
}

func TestSyntheticDefaultsQPSOnlyAndClusterGPUCapping(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	capProv := &captureRecommendProvider{
		recResp: RecommendResponse{
			RuntimeProfile: RuntimeProfileEngineReplayV1,
			Candidates: []RecommendationCandidate{
				{
					Preset:           PresetAggregated,
					Engine:           EngineVLLM,
					Quantization:     "bf16",
					TotalGPUs:        2,
					SLAMet:           true,
					Roles:            DeploymentRoles{Worker: &RoleConfig{Replicas: 2, TensorParallelSize: 1}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 20, TPOTMs: 8, ITLMs: 8.4, E2EMs: 1000, ThroughputTokensPerSec: 1200},
				},
			},
		},
	}
	svc := NewService(capProv, st, ServiceOptions{Mode: config.AISimulateModeStub})

	// 1. Omitted workload fields apply aligned synthetic defaults 1024 / 128 / 0 / 10 / maxTotalGpus=32.
	resp, err := svc.Recommend(ctx, RecommendRequest{Model: "Qwen/Qwen3-8B"})
	if err != nil {
		t.Fatalf("default Recommend: %v", err)
	}
	if capProv.lastReq.Workload.InputTokens != 1024 ||
		capProv.lastReq.Workload.OutputTokens != 128 ||
		capProv.lastReq.Workload.CachedPrefixTokens != 0 ||
		capProv.lastReq.Workload.TargetConcurrency == nil || *capProv.lastReq.Workload.TargetConcurrency != 10 ||
		capProv.lastReq.SearchSpace == nil || capProv.lastReq.SearchSpace.MaxTotalGPUs != 32 {
		t.Fatalf("unexpected synthetic defaults sent to provider: wl=%+v space=%+v", capProv.lastReq.Workload, capProv.lastReq.SearchSpace)
	}
	defaultsJoined := strings.Join(resp.DefaultsApplied, "\n")
	for _, needle := range []string{"inputTokens=1024", "outputTokens=128", "cachedPrefixTokens=0", "targetConcurrency=10", "maxTotalGpus=32", "not observed"} {
		if !strings.Contains(defaultsJoined, needle) {
			t.Fatalf("expected %q in defaultsApplied, got %+v", needle, resp.DefaultsApplied)
		}
	}

	// 2. QPS-only does NOT set targetConcurrency=10.
	if _, err := svc.Recommend(ctx, RecommendRequest{
		Model:    "Qwen/Qwen3-8B",
		Workload: WorkloadConfig{TargetRequestRate: floatPtr(6.5)},
	}); err != nil {
		t.Fatalf("QPS-only Recommend: %v", err)
	}
	if capProv.lastReq.Workload.TargetConcurrency != nil || capProv.lastReq.Workload.TargetRequestRate == nil || *capProv.lastReq.Workload.TargetRequestRate != 6.5 {
		t.Fatalf("expected QPS-only workload untouched, got %+v", capProv.lastReq.Workload)
	}

	// 3. Cluster healthy GPU capping (4 allocatable GPUs caps default 32 -> 4).
	_ = st.SaveCluster(ctx, store.ClusterRecord{
		ID:    "cls-small",
		Name:  "small",
		Ready: true,
		GPUs:  []k8s.GPUGroup{{Vendor: "nvidia", ResourceName: "nvidia.com/gpu", NodeCount: 1, TotalGPUs: 4, AllocatableGPUs: 4}},
	})
	cappedResp, err := svc.Recommend(ctx, RecommendRequest{
		ClusterID: "cls-small",
		Model:     "Qwen/Qwen3-8B",
	})
	if err != nil {
		t.Fatalf("cluster-capped Recommend: %v", err)
	}
	if capProv.lastReq.SearchSpace.MaxTotalGPUs != 4 {
		t.Fatalf("expected maxTotalGpus capped to 4, got %d", capProv.lastReq.SearchSpace.MaxTotalGPUs)
	}
	if !strings.Contains(strings.Join(cappedResp.DefaultsApplied, " "), "maxTotalGpus=4") ||
		!strings.Contains(strings.Join(cappedResp.Warnings, " "), "capped to 4") {
		t.Fatalf("expected capping recorded in defaultsApplied and warnings, got defaults=%+v warnings=%+v", cappedResp.DefaultsApplied, cappedResp.Warnings)
	}

	// 4. Partial unhealthy nodes scale allocatable GPUs proportionally (16 * 2/4 = 8).
	_ = st.SaveCluster(ctx, store.ClusterRecord{
		ID:    "cls-partial",
		Name:  "partial",
		Ready: true,
		GPUs:  []k8s.GPUGroup{{Vendor: "nvidia", ResourceName: "nvidia.com/gpu", NodeCount: 4, TotalGPUs: 16, AllocatableGPUs: 16}},
		NodeSummary: k8s.ClusterNodeSummary{
			TotalNodes:       4,
			ReadyNodes:       2,
			SchedulableNodes: 2,
		},
	})
	if _, err := svc.Recommend(ctx, RecommendRequest{
		ClusterID:   "cls-partial",
		Model:       "Qwen/Qwen3-8B",
		SearchSpace: &SearchSpaceConfig{MaxTotalGPUs: 16},
	}); err != nil {
		t.Fatalf("partial-node capped Recommend: %v", err)
	}
	if capProv.lastReq.SearchSpace.MaxTotalGPUs != 8 {
		t.Fatalf("expected partial-node cap of 8, got %d", capProv.lastReq.SearchSpace.MaxTotalGPUs)
	}
}

func TestValidateAdaptationsReplayReCheckAndStrategies(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()

	// MaxConcurrency=1 verifies Service.Recommend calls s.provider.Replay directly without semaphore deadlock.
	capProv := &captureRecommendProvider{
		recResp: RecommendResponse{
			RuntimeProfile: RuntimeProfileEngineReplayV1,
			Candidates: []RecommendationCandidate{
				{
					Preset:           PresetAggregated,
					Engine:           EngineVLLM,
					Quantization:     "bf16",
					CapacityAdapted:  true,
					TotalGPUs:        2,
					Roles:            DeploymentRoles{Worker: &RoleConfig{Replicas: 2, TensorParallelSize: 1}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 25, TPOTMs: 9, ITLMs: 9.4, E2EMs: 1170, ThroughputTokensPerSec: 1800},
				},
				{
					Preset:           PresetKVRouter,
					Engine:           EngineVLLM,
					Quantization:     "bf16",
					CapacityAdapted:  true,
					TotalGPUs:        2,
					Roles:            DeploymentRoles{Worker: &RoleConfig{Replicas: 2, TensorParallelSize: 1}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 25, TPOTMs: 9, ITLMs: 9.4, E2EMs: 1170, ThroughputTokensPerSec: 1900},
				},
				{
					Preset:           PresetDisaggregated,
					Engine:           EngineVLLM,
					Quantization:     "bf16",
					CapacityAdapted:  true,
					TotalGPUs:        4,
					Roles:            DeploymentRoles{Prefill: &RoleConfig{Replicas: 1, TensorParallelSize: 2}, Decode: &RoleConfig{Replicas: 1, TensorParallelSize: 2}},
					PredictedMetrics: PredictedMetrics{TTFTMs: 25, TPOTMs: 9, ITLMs: 9.4, E2EMs: 1170, ThroughputTokensPerSec: 2200},
				},
			},
		},
		replayFn: func(_ context.Context, req ReplayRequest) (ReplayResponse, error) {
			switch req.Preset {
			case PresetAggregated:
				return ReplayResponse{TotalGPUs: 2, TTFTMs: 20, TPOTMs: 8, ITLMs: 8.3, E2EMs: 1030, ThroughputTokensPerSec: 2100}, nil
			case PresetKVRouter:
				return ReplayResponse{TotalGPUs: 2, TTFTMs: 450, TPOTMs: 12, ITLMs: 12.5, E2EMs: 1900, ThroughputTokensPerSec: 1400}, nil // SLA violated
			default:
				return ReplayResponse{}, errors.New("replay boom")
			}
		},
	}
	svc := NewService(capProv, st, ServiceOptions{Mode: config.AISimulateModeStub, MaxConcurrency: 1, Timeout: 10 * time.Second})
	resp, err := svc.Recommend(ctx, RecommendRequest{
		Model:               "Qwen/Qwen3-8B",
		ValidateAdaptations: true,
		SLA:                 &SLAConfig{TTFTTargetMs: floatPtr(100)},
	})
	if err != nil {
		t.Fatalf("ValidateAdaptations Recommend: %v", err)
	}
	if len(capProv.replays) != 3 {
		t.Fatalf("expected 3 adaptation replay calls, got %d", len(capProv.replays))
	}
	if len(resp.Candidates) != 1 || resp.Candidates[0].Preset != PresetAggregated || resp.Candidates[0].PredictedMetrics.ThroughputTokensPerSec != 2100 {
		t.Fatalf("expected only replay-verified dynamo-agg with updated metrics, got %+v", resp.Candidates)
	}
	if len(resp.ExcludedCandidates) != 2 {
		t.Fatalf("expected 2 excluded adapted candidates, got %+v", resp.ExcludedCandidates)
	}

	// Replay returning ErrProviderUnavailable must fail with 503 (never swallowed or fabricated).
	capProv.replayFn = func(_ context.Context, _ ReplayRequest) (ReplayResponse, error) {
		return ReplayResponse{}, ErrProviderUnavailable
	}
	_, unavailErr := svc.Recommend(ctx, RecommendRequest{
		Model:               "Qwen/Qwen3-8B",
		ValidateAdaptations: true,
	})
	var apiErr *APIError
	if !errors.As(unavailErr, &apiErr) || apiErr.Status != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when adaptation replay provider is unavailable, got %v", unavailErr)
	}

	// All 5 pure AISimulate strategies succeed; unknown returns 400.
	stubSvc := NewService(NewStubProvider(), st, ServiceOptions{Mode: config.AISimulateModeStub})
	for _, strat := range []string{StrategyPareto, StrategyMinGPUs, StrategyThroughputPerGPU, StrategyE2ELatency, StrategyThroughput} {
		sr, sErr := stubSvc.Recommend(ctx, RecommendRequest{Model: "Qwen/Qwen3-8B", Strategy: strat})
		if sErr != nil || sr.Strategy != strat || len(sr.Candidates) == 0 {
			t.Fatalf("strategy %s failed: resp=%+v err=%v", strat, sr, sErr)
		}
	}
	if _, badErr := stubSvc.Recommend(ctx, RecommendRequest{Model: "Qwen/Qwen3-8B", Strategy: "bogus"}); !errors.As(badErr, &apiErr) || apiErr.Status != http.StatusBadRequest || apiErr.Code != "invalid_strategy" {
		t.Fatalf("expected 400 invalid_strategy, got %v", badErr)
	}

	// UnavailableProvider with JointSearch + ValidateAdaptations still returns 503 with zero fallback.
	unavailSvc := NewService(NewUnavailableProvider("http", "", "down"), st, ServiceOptions{Mode: config.AISimulateModeHTTP})
	_, jsErr := unavailSvc.Recommend(ctx, RecommendRequest{Model: "Qwen/Qwen3-8B", JointSearch: true, ValidateAdaptations: true})
	if !errors.As(jsErr, &apiErr) || apiErr.Status != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 on unavailable jointSearch, got %v", jsErr)
	}
}

func TestWideEPExplicitOptInAndValidation(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	svc := NewService(NewStubProvider(), st, ServiceOptions{Mode: config.AISimulateModeStub})

	sup, err := svc.Support(ctx, SupportRequest{
		Model:  "mistralai/Mixtral-8x7B-Instruct-v0.1",
		GPUSku: "H100-80GB",
		Engine: EngineVLLM,
		Preset: PresetWideEP,
	})
	if err != nil || !sup.Supported {
		t.Fatalf("expected Wide-EP support in stub provider, got %+v err=%v", sup, err)
	}

	rep, err := svc.Replay(ctx, ReplayRequest{
		Model:        "mistralai/Mixtral-8x7B-Instruct-v0.1",
		GPUSku:       "H100-80GB",
		Preset:       PresetWideEP,
		Engine:       EngineVLLM,
		Quantization: "bf16",
		Roles: &DeploymentRoles{
			Worker: &RoleConfig{
				Replicas:           1,
				TensorParallelSize: 2,
				DataParallelSize:   2,
				ExpertParallelSize: 4,
				DPAttention:        true,
				WideEPBackend:      "deepep",
				WideEPNumSlots:     16,
			},
		},
		Workload: WorkloadConfig{InputTokens: 512, OutputTokens: 128, TargetConcurrency: intPtr(16)},
	})
	if err != nil || rep.Preset != PresetWideEP || rep.TotalGPUs != 4 {
		t.Fatalf("expected Wide-EP replay success, got %+v err=%v", rep, err)
	}

	// Default recommend MUST NOT auto-select dynamo-wide-ep.
	defaultRec, err := svc.Recommend(ctx, RecommendRequest{
		Model:    "mistralai/Mixtral-8x7B-Instruct-v0.1",
		GPUSku:   "H100-80GB",
		Workload: WorkloadConfig{InputTokens: 512, OutputTokens: 128, TargetConcurrency: intPtr(16)},
	})
	if err != nil {
		t.Fatalf("default recommend: %v", err)
	}
	for _, c := range defaultRec.Candidates {
		if c.Preset == PresetWideEP {
			t.Fatalf("default recommend must never auto-select dynamo-wide-ep: %+v", c)
		}
	}

	// Explicit recommend with dynamo-wide-ep returns Wide-EP candidates.
	wideRec, err := svc.Recommend(ctx, RecommendRequest{
		Model:    "mistralai/Mixtral-8x7B-Instruct-v0.1",
		GPUSku:   "H100-80GB",
		Preset:   PresetWideEP,
		Workload: WorkloadConfig{InputTokens: 512, OutputTokens: 128, TargetConcurrency: intPtr(16)},
	})
	if err != nil || len(wideRec.Candidates) == 0 || wideRec.Candidates[0].Preset != PresetWideEP {
		t.Fatalf("expected explicit Wide-EP recommend candidates, got %+v err=%v", wideRec, err)
	}

	// Invalid wideEpBackend returns 400 invalid_roles.
	_, err = svc.Replay(ctx, ReplayRequest{
		Model:  "mistralai/Mixtral-8x7B-Instruct-v0.1",
		Preset: PresetWideEP,
		Engine: EngineVLLM,
		Roles: &DeploymentRoles{
			Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 2, WideEPBackend: "bogus"},
		},
		Workload: WorkloadConfig{InputTokens: 512, OutputTokens: 128, TargetConcurrency: intPtr(8)},
	})
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.Status != http.StatusBadRequest || apiErr.Code != "invalid_roles" {
		t.Fatalf("expected 400 invalid_roles for bogus wideEpBackend, got %v", err)
	}
}
