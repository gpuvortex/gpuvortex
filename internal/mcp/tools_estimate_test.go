// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gpuvortex/gpuvortex/internal/estimate"
	"github.com/gpuvortex/gpuvortex/internal/store"
)

type blockingEstimateProvider struct {
	started chan struct{}
	release chan struct{}
	once    sync.Once
}

func (p *blockingEstimateProvider) Health(_ context.Context) estimate.EstimateStatusResponse {
	return estimate.EstimateStatusResponse{
		Mode:           "stub",
		Provider:       "blocking-stub",
		Available:      true,
		RuntimeProfile: estimate.RuntimeProfileEngineReplayV1,
	}
}

func (p *blockingEstimateProvider) Support(ctx context.Context, _ estimate.SupportRequest) (estimate.SupportResponse, error) {
	p.once.Do(func() { close(p.started) })
	select {
	case <-p.release:
		return estimate.SupportResponse{
			Supported:           true,
			SupportedEngines:    []string{"vllm"},
			SupportedTopologies: []string{"dynamo-agg"},
			GPUSku:              "H100-80GB",
			RuntimeProfile:      estimate.RuntimeProfileEngineReplayV1,
		}, nil
	case <-ctx.Done():
		return estimate.SupportResponse{}, ctx.Err()
	}
}

func (p *blockingEstimateProvider) Replay(ctx context.Context, _ estimate.ReplayRequest) (estimate.ReplayResponse, error) {
	return estimate.ReplayResponse{}, ctx.Err()
}

func (p *blockingEstimateProvider) Recommend(ctx context.Context, _ estimate.RecommendRequest) (estimate.RecommendResponse, error) {
	return estimate.RecommendResponse{}, ctx.Err()
}

type leakyEstimateProvider struct{}

func (p *leakyEstimateProvider) Health(_ context.Context) estimate.EstimateStatusResponse {
	return estimate.EstimateStatusResponse{
		Mode:           "stub",
		Provider:       "leaky-stub",
		Available:      true,
		RuntimeProfile: estimate.RuntimeProfileEngineReplayV1,
	}
}

func (p *leakyEstimateProvider) Support(_ context.Context, _ estimate.SupportRequest) (estimate.SupportResponse, error) {
	return estimate.SupportResponse{
		Supported:           true,
		Reason:              "token=hf_SecretLeakValue1234567890",
		SupportedEngines:    []string{"vllm"},
		SupportedTopologies: []string{"dynamo-agg"},
		GPUSku:              "H100-80GB",
	}, nil
}

func (p *leakyEstimateProvider) Replay(_ context.Context, _ estimate.ReplayRequest) (estimate.ReplayResponse, error) {
	return estimate.ReplayResponse{}, nil
}

func (p *leakyEstimateProvider) Recommend(_ context.Context, _ estimate.RecommendRequest) (estimate.RecommendResponse, error) {
	return estimate.RecommendResponse{}, nil
}

func TestFourProfileFilteringAndScopeRequired(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	estSvc := estimate.NewService(estimate.NewStubProvider(), st, estimate.ServiceOptions{Mode: "stub"})

	coreSrv := NewServer(Options{
		Store:    st,
		Profiles: []string{"core"},
		Estimate: estSvc,
	})
	coreList := coreSrv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`1`),
		Method:  "tools/list",
	}).Result.(ListToolsResult)
	if len(coreList.Tools) != 16 {
		t.Fatalf("expected 16 core tools, got %d", len(coreList.Tools))
	}
	for _, spec := range coreList.Tools {
		switch spec.Name {
		case "estimate_support", "estimate_replay", "estimate_recommend",
			"trace_list", "simulation_start", "simulation_get", "simulation_stop", "evaluation_compare",
			"storage_volume_list", "catalog_model_list":
			t.Fatalf("out-of-profile tool %q must not appear in core tools/list", spec.Name)
		}
	}

	for name, wantProfile := range map[string]string{
		"storage_volume_list": "storage",
		"catalog_model_list":  "storage",
		"estimate_support":    "estimate",
		"estimate_replay":     "estimate",
		"estimate_recommend":  "estimate",
		"trace_list":          "simulation",
		"simulation_start":    "simulation",
		"simulation_get":      "simulation",
		"simulation_stop":     "simulation",
		"evaluation_compare":  "simulation",
	} {
		res, payload := callTool(t, coreSrv, name, map[string]any{})
		if !res.IsError || payload["code"] != ErrCodeScopeRequired {
			t.Fatalf("expected scope_required for %s, got %+v", name, payload)
		}
		if payload["field"] != "profile" || !strings.Contains(payload["hint"].(string), wantProfile) {
			t.Fatalf("expected scope_required hint mentioning %q for %s, got %+v", wantProfile, name, payload)
		}
	}

	allSrv := NewServer(Options{
		Store:    st,
		Profiles: []string{"core", "storage", "estimate", "simulation"},
		Estimate: estSvc,
	})
	allList := allSrv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`2`),
		Method:  "tools/list",
	}).Result.(ListToolsResult)
	if len(allList.Tools) != 30 {
		t.Fatalf("expected 30 tools across all 4 profiles, got %d", len(allList.Tools))
	}
	byName := make(map[string]ToolSpec, len(allList.Tools))
	for _, spec := range allList.Tools {
		if spec.Annotations == nil {
			t.Fatalf("tool %s missing annotations", spec.Name)
		}
		byName[spec.Name] = spec
	}
	if !byName["estimate_support"].Annotations.ReadOnlyHint || !byName["estimate_support"].Annotations.IdempotentHint || byName["estimate_support"].Annotations.DestructiveHint || byName["estimate_support"].Annotations.OpenWorldHint {
		t.Fatalf("unexpected estimate_support annotations: %+v", byName["estimate_support"].Annotations)
	}
	if byName["estimate_replay"].Annotations.ReadOnlyHint || byName["estimate_replay"].Annotations.DestructiveHint || byName["estimate_replay"].Annotations.OpenWorldHint {
		t.Fatalf("unexpected estimate_replay annotations: %+v", byName["estimate_replay"].Annotations)
	}
	if byName["estimate_recommend"].Annotations.ReadOnlyHint || byName["estimate_recommend"].Annotations.DestructiveHint || byName["estimate_recommend"].Annotations.OpenWorldHint {
		t.Fatalf("unexpected estimate_recommend annotations: %+v", byName["estimate_recommend"].Annotations)
	}
}

func TestEstimateRoundTripSQLitePersistence(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "est-mcp.db")
	st, err := store.NewSQLiteStore(ctx, dbPath)
	if err != nil {
		t.Fatalf("NewSQLiteStore: %v", err)
	}
	defer func() { _ = st.Close() }()

	estSvc := estimate.NewService(estimate.NewStubProvider(), st, estimate.ServiceOptions{Mode: "stub"})
	srv := NewServer(Options{
		Store:    st,
		Profiles: []string{"estimate"},
		Estimate: estSvc,
	})

	// 1. estimate_support (snake_case).
	supRes, sup := callTool(t, srv, "estimate_support", map[string]any{
		"model":   "Qwen/Qwen3-8B",
		"gpu_sku": "H100-80GB",
		"engine":  "vllm",
		"preset":  "dynamo-disagg",
	})
	if supRes.IsError || sup["supported"] != true {
		t.Fatalf("estimate_support failed: %+v", sup)
	}
	if disc, _ := sup["disclaimer"].(string); !strings.Contains(strings.ToLower(disc), "simulated") {
		t.Fatalf("expected simulated disclaimer on estimate_support, got %+v", sup)
	}
	supRunID, _ := sup["runId"].(string)
	if supRunID == "" {
		t.Fatalf("expected runId from estimate_support, got %+v", sup)
	}

	// 2. estimate_replay (camelCase + roles).
	repRes, rep := callTool(t, srv, "estimate_replay", map[string]any{
		"model":        "Qwen/Qwen3-8B",
		"gpuSku":       "H100-80GB",
		"preset":       "dynamo-disagg",
		"engine":       "vllm",
		"quantization": "fp8",
		"roles": map[string]any{
			"prefill": map[string]any{"replicas": 1, "tensorParallelSize": 2},
			"decode":  map[string]any{"replicas": 2, "tensorParallelSize": 2},
		},
		"workload": map[string]any{
			"inputTokens":       1024,
			"outputTokens":      256,
			"targetConcurrency": 16,
		},
	})
	if repRes.IsError || rep["totalGpus"] != float64(6) {
		t.Fatalf("estimate_replay failed: %+v", rep)
	}
	if disc, _ := rep["disclaimer"].(string); !strings.Contains(strings.ToLower(disc), "simulated") {
		t.Fatalf("expected simulated disclaimer on estimate_replay, got %+v", rep)
	}

	// 3. estimate_recommend (snake_case + SLA + search_space + offload on vllm).
	recRes, rec := callTool(t, srv, "estimate_recommend", map[string]any{
		"model":     "Qwen/Qwen3-8B",
		"gpu_sku":   "H100-80GB",
		"objective": "find_configuration",
		"strategy":  "pareto",
		"engine":    "vllm",
		"workload": map[string]any{
			"input_tokens":        2048,
			"output_tokens":       256,
			"target_request_rate": 4.0,
		},
		"offload": map[string]any{
			"enabled":                true,
			"cpu_kv_cache_gib":       64,
			"prefix_caching_enabled": true,
		},
		"sla": map[string]any{
			"ttft_target_ms": 500,
			"tpot_target_ms": 40,
		},
		"search_space": map[string]any{
			"presets":        []string{"dynamo-agg", "dynamo-disagg"},
			"engines":        []string{"vllm"},
			"max_total_gpus": 8,
		},
		"max_candidates": 3,
	})
	if recRes.IsError {
		t.Fatalf("estimate_recommend failed: %+v", rec)
	}
	candidates, ok := rec["candidates"].([]any)
	if !ok || len(candidates) == 0 {
		t.Fatalf("expected non-empty candidates, got %+v", rec)
	}
	if disc, _ := rec["disclaimer"].(string); !strings.Contains(strings.ToLower(disc), "simulated") {
		t.Fatalf("expected simulated disclaimer on estimate_recommend, got %+v", rec)
	}

	runs, err := st.ListEstimateRuns(ctx)
	if err != nil {
		t.Fatalf("ListEstimateRuns: %v", err)
	}
	if len(runs) != 3 {
		t.Fatalf("expected 3 persisted estimate runs in SQLite, got %d", len(runs))
	}
}

func TestEstimateValidationUnavailableBusyAndRedaction(t *testing.T) {
	st := store.NewMemoryStore()
	srv := NewServer(Options{
		Store:    st,
		Profiles: []string{"estimate"},
		Estimate: estimate.NewService(estimate.NewStubProvider(), st, estimate.ServiceOptions{Mode: "stub"}),
	})

	// Mutually exclusive target_concurrency vs target_request_rate.
	exRes, exPayload := callTool(t, srv, "estimate_replay", map[string]any{
		"model": "Qwen/Qwen3-8B",
		"workload": map[string]any{
			"target_concurrency":  8,
			"target_request_rate": 2.5,
		},
	})
	if !exRes.IsError || exPayload["code"] != "invalid_workload" || exPayload["field"] != "workload.target_concurrency" {
		t.Fatalf("expected invalid_workload for mutually exclusive targets, got %+v", exPayload)
	}

	// Offload enabled on non-vllm engine rejected.
	offEngRes, offEng := callTool(t, srv, "estimate_replay", map[string]any{
		"model":  "Qwen/Qwen3-8B",
		"engine": "sglang",
		"offload": map[string]any{
			"enabled":                true,
			"cpu_kv_cache_gib":       32,
			"prefix_caching_enabled": true,
		},
	})
	if !offEngRes.IsError || offEng["code"] != "invalid_offload_config" || offEng["field"] != "offload" {
		t.Fatalf("expected invalid_offload_config for sglang offload, got %+v", offEng)
	}

	// Offload enabled without prefix caching rejected.
	offPCRes, offPC := callTool(t, srv, "estimate_replay", map[string]any{
		"model":  "Qwen/Qwen3-8B",
		"engine": "vllm",
		"offload": map[string]any{
			"enabled":                true,
			"cpu_kv_cache_gib":       32,
			"prefix_caching_enabled": false,
		},
	})
	if !offPCRes.IsError || offPC["code"] != "invalid_offload_config" {
		t.Fatalf("expected invalid_offload_config without prefix caching, got %+v", offPC)
	}

	// Missing model rejected.
	modRes, modPayload := callTool(t, srv, "estimate_support", map[string]any{
		"model": "",
	})
	if !modRes.IsError || modPayload["code"] != "invalid_request" || modPayload["field"] != "model" {
		t.Fatalf("expected invalid_request(model), got %+v", modPayload)
	}

	// Secret in argument blocked.
	secRes, secPayload := callTool(t, srv, "estimate_support", map[string]any{
		"model":   "hf_AbCdEf1234567890xyz",
		"gpu_sku": "H100-80GB",
	})
	if !secRes.IsError || secPayload["code"] != ErrCodeSecretInArgument {
		t.Fatalf("expected secret_in_argument, got %+v", secPayload)
	}

	// UnavailableProvider returns structured unavailable with zero heuristic fallback.
	unavailSrv := NewServer(Options{
		Store:    st,
		Profiles: []string{"estimate"},
		Estimate: estimate.NewService(estimate.NewUnavailableProvider("http", "", "sidecar down"), st, estimate.ServiceOptions{Mode: "http"}),
	})
	for _, tool := range []struct {
		name string
		args map[string]any
	}{
		{"estimate_support", map[string]any{"model": "Qwen/Qwen3-8B"}},
		{"estimate_replay", map[string]any{"model": "Qwen/Qwen3-8B"}},
		{"estimate_recommend", map[string]any{"model": "Qwen/Qwen3-8B"}},
	} {
		res, payload := callTool(t, unavailSrv, tool.name, tool.args)
		if !res.IsError || payload["code"] != "unavailable" || payload["field"] != "provider" {
			t.Fatalf("%s with UnavailableProvider expected unavailable, got %+v", tool.name, payload)
		}
		if _, hasTTFT := payload["ttftMs"]; hasTTFT {
			t.Fatalf("%s leaked heuristic ttftMs when provider unavailable", tool.name)
		}
	}

	// Concurrency saturation returns estimate_busy.
	blocker := &blockingEstimateProvider{
		started: make(chan struct{}),
		release: make(chan struct{}),
	}
	busySrv := NewServer(Options{
		Store:    st,
		Profiles: []string{"estimate"},
		Estimate: estimate.NewService(blocker, st, estimate.ServiceOptions{
			Mode:           "stub",
			MaxConcurrency: 1,
			Timeout:        5 * time.Second,
		}),
	})
	done := make(chan CallToolResult, 1)
	go func() {
		r, _ := callTool(t, busySrv, "estimate_support", map[string]any{"model": "Qwen/Qwen3-8B"})
		done <- r
	}()
	<-blocker.started
	busyRes, busyPayload := callTool(t, busySrv, "estimate_support", map[string]any{"model": "Qwen/Qwen3-8B"})
	close(blocker.release)
	firstRes := <-done
	if firstRes.IsError {
		t.Fatalf("expected first estimate_support to succeed, got %+v", firstRes)
	}
	if !busyRes.IsError || busyPayload["code"] != "estimate_busy" || busyPayload["field"] != "concurrency" {
		t.Fatalf("expected estimate_busy under saturation, got %+v", busyPayload)
	}

	// Output redaction strips leaked secret from provider response.
	leakySrv := NewServer(Options{
		Store:    st,
		Profiles: []string{"estimate"},
		Estimate: estimate.NewService(&leakyEstimateProvider{}, st, estimate.ServiceOptions{Mode: "stub"}),
	})
	leakRes, _ := callTool(t, leakySrv, "estimate_support", map[string]any{"model": "Qwen/Qwen3-8B"})
	if leakRes.IsError || strings.Contains(leakRes.Content[0].Text, "hf_SecretLeakValue1234567890") {
		t.Fatalf("expected leaked secret to be redacted, got %q", leakRes.Content[0].Text)
	}
}

func TestEstimateRecommendJointSearchSchemaDefaultsAndErrors(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	estSvc := estimate.NewService(estimate.NewStubProvider(), st, estimate.ServiceOptions{Mode: "stub"})
	srv := NewServer(Options{
		Store:    st,
		Profiles: []string{"core", "storage", "estimate", "simulation"},
		Estimate: estSvc,
	})

	// 1. Tool count stays 30 total, schema exposes joint_search, validate_adaptations, and 5 strategies.
	listRes := srv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`99`),
		Method:  "tools/list",
	}).Result.(ListToolsResult)
	if len(listRes.Tools) != 30 {
		t.Fatalf("expected 30 tools, got %d", len(listRes.Tools))
	}
	var recSpec *ToolSpec
	for i := range listRes.Tools {
		if listRes.Tools[i].Name == "estimate_recommend" {
			recSpec = &listRes.Tools[i]
			break
		}
	}
	if recSpec == nil {
		t.Fatal("estimate_recommend missing from tools/list")
	}
	props := recSpec.InputSchema["properties"].(map[string]any)
	for _, key := range []string{"joint_search", "jointSearch", "validate_adaptations", "validateAdaptations"} {
		if _, ok := props[key]; !ok {
			t.Fatalf("expected %q in estimate_recommend schema", key)
		}
	}
	stratEnum := props["strategy"].(map[string]any)["enum"].([]string)
	if len(stratEnum) != 5 {
		t.Fatalf("expected 5 strategies in enum, got %+v", stratEnum)
	}

	// 2. Round-trip joint_search + validate_adaptations + throughput_per_gpu returns new metadata fields.
	res, payload := callTool(t, srv, "estimate_recommend", map[string]any{
		"model":                "Qwen/Qwen3-8B",
		"strategy":             "throughput_per_gpu",
		"joint_search":         true,
		"validate_adaptations": true,
	})
	if res.IsError {
		t.Fatalf("joint estimate_recommend failed: %+v", payload)
	}
	candidates := payload["candidates"].([]any)
	if len(candidates) == 0 {
		t.Fatalf("expected non-empty candidates, got %+v", payload)
	}
	first := candidates[0].(map[string]any)
	if first["scoreSource"] != "aisimulate" || first["score"].(float64) <= 0 {
		t.Fatalf("expected scoreSource=aisimulate and positive score, got %+v", first)
	}
	if first["selectionReason"] == "" {
		t.Fatalf("expected selectionReason on rank #1, got %+v", first)
	}
	defaults, ok := payload["defaultsApplied"].([]any)
	if !ok || len(defaults) == 0 {
		t.Fatalf("expected defaultsApplied in response, got %+v", payload)
	}

	// 3. Unknown strategy rejected with invalid_strategy; conflicting joint flags rejected.
	badStratRes, badStrat := callTool(t, srv, "estimate_recommend", map[string]any{
		"model":    "Qwen/Qwen3-8B",
		"strategy": "unknown_strat",
	})
	if !badStratRes.IsError || badStrat["code"] != "invalid_strategy" {
		t.Fatalf("expected invalid_strategy error, got %+v", badStrat)
	}
	conflictRes, conflict := callTool(t, srv, "estimate_recommend", map[string]any{
		"model":        "Qwen/Qwen3-8B",
		"joint_search": true,
		"jointSearch":  false,
	})
	if !conflictRes.IsError || conflict["code"] != "invalid_request" {
		t.Fatalf("expected invalid_request for conflicting joint_search flags, got %+v", conflict)
	}

	// 4. Unavailable provider with joint_search=true returns isError=true, code="unavailable" with zero fallback.
	unavailSrv := NewServer(Options{
		Store:    st,
		Profiles: []string{"estimate"},
		Estimate: estimate.NewService(estimate.NewUnavailableProvider("http", "", "sidecar down"), st, estimate.ServiceOptions{Mode: "http"}),
	})
	unRes, unPayload := callTool(t, unavailSrv, "estimate_recommend", map[string]any{
		"model":        "Qwen/Qwen3-8B",
		"joint_search": true,
	})
	if !unRes.IsError || unPayload["code"] != "unavailable" || unPayload["field"] != "provider" {
		t.Fatalf("expected unavailable error on joint_search, got %+v", unPayload)
	}
	if _, leaked := unPayload["candidates"]; leaked {
		t.Fatalf("unexpected fallback candidates in unavailable response: %+v", unPayload)
	}
}

func TestEstimateToolsWideEPSchemaAndRoundTrip(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()
	srv := NewServer(Options{
		Store:    st,
		Profiles: []string{"core", "storage", "estimate", "simulation"},
		Estimate: estimate.NewService(estimate.NewStubProvider(), st, estimate.ServiceOptions{Mode: "stub"}),
	})
	list := srv.HandleRequest(ctx, Request{
		JSONRPC: JSONRPCVersion,
		ID:      json.RawMessage(`99`),
		Method:  "tools/list",
	}).Result.(ListToolsResult)
	if len(list.Tools) != 30 {
		t.Fatalf("expected 30 total tools, got %d", len(list.Tools))
	}

	byName := make(map[string]ToolSpec, len(list.Tools))
	for _, spec := range list.Tools {
		byName[spec.Name] = spec
	}
	for _, toolName := range []string{"deployment_plan", "deployment_create", "estimate_support", "estimate_replay", "estimate_recommend"} {
		props := byName[toolName].InputSchema["properties"].(map[string]any)
		presetSchema := props["preset"].(map[string]any)
		enumVals := presetSchema["enum"].([]string)
		found := false
		for _, v := range enumVals {
			if v == "dynamo-wide-ep" {
				found = true
			}
		}
		if !found {
			t.Fatalf("tool %s preset enum missing dynamo-wide-ep: %v", toolName, enumVals)
		}
	}

	supRes, sup := callTool(t, srv, "estimate_support", map[string]any{
		"model":  "mistralai/Mixtral-8x7B-Instruct-v0.1",
		"preset": "dynamo-wide-ep",
		"engine": "vllm",
	})
	if supRes.IsError || sup["supported"] != true {
		t.Fatalf("estimate_support dynamo-wide-ep failed: %+v", sup)
	}

	repRes, rep := callTool(t, srv, "estimate_replay", map[string]any{
		"model":  "mistralai/Mixtral-8x7B-Instruct-v0.1",
		"preset": "dynamo-wide-ep",
		"engine": "vllm",
		"roles": map[string]any{
			"worker": map[string]any{
				"replicas":             1,
				"tensor_parallel_size": 2,
				"data_parallel_size":   2,
				"expert_parallel_size": 4,
				"dp_attention":         true,
				"wide_ep_backend":      "deepep",
				"wide_ep_num_slots":    16,
			},
		},
		"workload": map[string]any{
			"input_tokens":       512,
			"output_tokens":      128,
			"target_concurrency": 8,
		},
	})
	if repRes.IsError || rep["preset"] != "dynamo-wide-ep" {
		t.Fatalf("estimate_replay dynamo-wide-ep failed: %+v", rep)
	}
}
