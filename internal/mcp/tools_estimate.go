// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/estimate"
)

const (
	estimateDisclaimer    = "Simulated AISimulate estimate (not live cluster observation). Validate with deployment_plan and live simulations before production rollout."
	estimateUnavailableHint = "Configure AISimulate via GPUVORTEX_AISIMULATE_MODE=stub, http (GPUVORTEX_AISIMULATE_URL), or subprocess (GPUVORTEX_AISIMULATE_BIN). GPUVortex does not fall back to heuristic estimation formulas."
)

type estimateSupportMCPView struct {
	estimate.SupportResponse
	Disclaimer string `json:"disclaimer"`
}

type estimateReplayMCPView struct {
	estimate.ReplayResponse
	Disclaimer string `json:"disclaimer"`
}

type estimateRecommendMCPView struct {
	estimate.RecommendResponse
	Disclaimer string `json:"disclaimer"`
}

type workloadArg struct {
	InputTokensSnake        int      `json:"input_tokens"`
	InputTokensCamel        int      `json:"inputTokens"`
	OutputTokensSnake       int      `json:"output_tokens"`
	OutputTokensCamel       int      `json:"outputTokens"`
	TargetConcurrencySnake  *int     `json:"target_concurrency"`
	TargetConcurrencyCamel  *int     `json:"targetConcurrency"`
	TargetRequestRateSnake  *float64 `json:"target_request_rate"`
	TargetRequestRateCamel  *float64 `json:"targetRequestRate"`
	CachedPrefixTokensSnake int      `json:"cached_prefix_tokens"`
	CachedPrefixTokensCamel int      `json:"cachedPrefixTokens"`
	RandomRangeRatioSnake   float64  `json:"random_range_ratio"`
	RandomRangeRatioCamel   float64  `json:"randomRangeRatio"`
	Seed                    *int64   `json:"seed"`
}

func (w *workloadArg) toWorkloadConfig() (estimate.WorkloadConfig, *CallToolResult) {
	if w == nil {
		return estimate.WorkloadConfig{}, nil
	}
	conc := w.TargetConcurrencySnake
	if w.TargetConcurrencySnake != nil && w.TargetConcurrencyCamel != nil && *w.TargetConcurrencySnake != *w.TargetConcurrencyCamel {
		res := ToolErrorResultWithField("invalid_workload", "specify either target_concurrency or targetConcurrency, not both", "workload.target_concurrency", "Pass a single target concurrency or target request rate.")
		return estimate.WorkloadConfig{}, &res
	}
	if conc == nil {
		conc = w.TargetConcurrencyCamel
	}
	rate := w.TargetRequestRateSnake
	if w.TargetRequestRateSnake != nil && w.TargetRequestRateCamel != nil && *w.TargetRequestRateSnake != *w.TargetRequestRateCamel {
		res := ToolErrorResultWithField("invalid_workload", "specify either target_request_rate or targetRequestRate, not both", "workload.target_request_rate", "Pass a single target request rate or target concurrency.")
		return estimate.WorkloadConfig{}, &res
	}
	if rate == nil {
		rate = w.TargetRequestRateCamel
	}
	inputTok := w.InputTokensSnake
	if inputTok == 0 {
		inputTok = w.InputTokensCamel
	}
	outputTok := w.OutputTokensSnake
	if outputTok == 0 {
		outputTok = w.OutputTokensCamel
	}
	cachedPrefix := w.CachedPrefixTokensSnake
	if cachedPrefix == 0 {
		cachedPrefix = w.CachedPrefixTokensCamel
	}
	randomRatio := w.RandomRangeRatioSnake
	if randomRatio == 0 {
		randomRatio = w.RandomRangeRatioCamel
	}
	return estimate.WorkloadConfig{
		InputTokens:        inputTok,
		OutputTokens:       outputTok,
		TargetConcurrency:  conc,
		TargetRequestRate:  rate,
		CachedPrefixTokens: cachedPrefix,
		RandomRangeRatio:   randomRatio,
		Seed:               w.Seed,
	}, nil
}

type offloadArg struct {
	Enabled                 bool    `json:"enabled"`
	CPUKVCacheGiBSnake      float64 `json:"cpu_kv_cache_gib"`
	CPUKVCacheGiBCamel      float64 `json:"cpuKvCacheGiB"`
	KVCacheBytesSnake       int64   `json:"kv_cache_bytes_per_token"`
	KVCacheBytesCamel       int64   `json:"kvCacheBytesPerToken"`
	PrefixCachingSnake      *bool   `json:"prefix_caching_enabled"`
	PrefixCachingCamel      *bool   `json:"prefixCachingEnabled"`
}

func (o *offloadArg) toOffloadConfig() *estimate.OffloadConfig {
	if o == nil {
		return nil
	}
	cpuGiB := o.CPUKVCacheGiBSnake
	if cpuGiB == 0 {
		cpuGiB = o.CPUKVCacheGiBCamel
	}
	bytesPerTok := o.KVCacheBytesSnake
	if bytesPerTok == 0 {
		bytesPerTok = o.KVCacheBytesCamel
	}
	prefixCaching := false
	if o.PrefixCachingSnake != nil {
		prefixCaching = *o.PrefixCachingSnake
	} else if o.PrefixCachingCamel != nil {
		prefixCaching = *o.PrefixCachingCamel
	}
	return &estimate.OffloadConfig{
		Enabled:              o.Enabled,
		CPUKVCacheGiB:        cpuGiB,
		KVCacheBytesPerToken: bytesPerTok,
		PrefixCachingEnabled: prefixCaching,
	}
}

type slaArg struct {
	TTFTTargetMsSnake *float64 `json:"ttft_target_ms"`
	TTFTTargetMsCamel *float64 `json:"ttftTargetMs"`
	TPOTTargetMsSnake *float64 `json:"tpot_target_ms"`
	TPOTTargetMsCamel *float64 `json:"tpotTargetMs"`
	ITLTargetMsSnake  *float64 `json:"itl_target_ms"`
	ITLTargetMsCamel  *float64 `json:"itlTargetMs"`
	E2ETargetMsSnake  *float64 `json:"e2e_target_ms"`
	E2ETargetMsCamel  *float64 `json:"e2eTargetMs"`
}

func (s *slaArg) toSLAConfig() *estimate.SLAConfig {
	if s == nil {
		return nil
	}
	ttft := s.TTFTTargetMsSnake
	if ttft == nil {
		ttft = s.TTFTTargetMsCamel
	}
	tpot := s.TPOTTargetMsSnake
	if tpot == nil {
		tpot = s.TPOTTargetMsCamel
	}
	itl := s.ITLTargetMsSnake
	if itl == nil {
		itl = s.ITLTargetMsCamel
	}
	e2e := s.E2ETargetMsSnake
	if e2e == nil {
		e2e = s.E2ETargetMsCamel
	}
	return &estimate.SLAConfig{
		TTFTTargetMs: ttft,
		TPOTTargetMs: tpot,
		ITLTargetMs:  itl,
		E2ETargetMs:  e2e,
	}
}

type roleSearchBoundsArg struct {
	Replicas                 estimate.IntBounds `json:"replicas"`
	TPSnake                  estimate.IntBounds `json:"tensor_parallel_size"`
	TPCamel                  estimate.IntBounds `json:"tensorParallelSize"`
	PPSnake                  estimate.IntBounds `json:"pipeline_parallel_size"`
	PPCamel                  estimate.IntBounds `json:"pipelineParallelSize"`
	DPSnake                  estimate.IntBounds `json:"data_parallel_size"`
	DPCamel                  estimate.IntBounds `json:"dataParallelSize"`
	EPSnake                  estimate.IntBounds `json:"expert_parallel_size"`
	EPCamel                  estimate.IntBounds `json:"expertParallelSize"`
}

func (b *roleSearchBoundsArg) toRoleSearchBounds() *estimate.RoleSearchBounds {
	if b == nil {
		return nil
	}
	tp := b.TPSnake
	if tp.Min == 0 && tp.Max == 0 {
		tp = b.TPCamel
	}
	pp := b.PPSnake
	if pp.Min == 0 && pp.Max == 0 {
		pp = b.PPCamel
	}
	dp := b.DPSnake
	if dp.Min == 0 && dp.Max == 0 {
		dp = b.DPCamel
	}
	ep := b.EPSnake
	if ep.Min == 0 && ep.Max == 0 {
		ep = b.EPCamel
	}
	return &estimate.RoleSearchBounds{
		Replicas:             b.Replicas,
		TensorParallelSize:   tp,
		PipelineParallelSize: pp,
		DataParallelSize:     dp,
		ExpertParallelSize:   ep,
	}
}

type searchSpaceArg struct {
	Presets          []string             `json:"presets"`
	Engines          []string             `json:"engines"`
	Quantizations    []string             `json:"quantizations"`
	MaxTotalGPUsSnake int                 `json:"max_total_gpus"`
	MaxTotalGPUsCamel int                 `json:"maxTotalGpus"`
	GPUsPerNodeSnake int                  `json:"gpus_per_node"`
	GPUsPerNodeCamel int                  `json:"gpusPerNode"`
	Worker           *roleSearchBoundsArg `json:"worker"`
	Prefill          *roleSearchBoundsArg `json:"prefill"`
	Decode           *roleSearchBoundsArg `json:"decode"`
}

func (s *searchSpaceArg) toSearchSpaceConfig() *estimate.SearchSpaceConfig {
	if s == nil {
		return nil
	}
	maxGPUs := s.MaxTotalGPUsSnake
	if maxGPUs == 0 {
		maxGPUs = s.MaxTotalGPUsCamel
	}
	gpusPerNode := s.GPUsPerNodeSnake
	if gpusPerNode == 0 {
		gpusPerNode = s.GPUsPerNodeCamel
	}
	return &estimate.SearchSpaceConfig{
		Presets:       s.Presets,
		Engines:       s.Engines,
		Quantizations: s.Quantizations,
		MaxTotalGPUs:  maxGPUs,
		GPUsPerNode:   gpusPerNode,
		Worker:        s.Worker.toRoleSearchBounds(),
		Prefill:       s.Prefill.toRoleSearchBounds(),
		Decode:        s.Decode.toRoleSearchBounds(),
	}
}

func estimateWorkloadSchema() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"input_tokens":         map[string]any{"type": "integer", "minimum": 1, "description": "Synthetic default: 1024 when omitted."},
			"inputTokens":          map[string]any{"type": "integer", "minimum": 1, "description": "Synthetic default: 1024 when omitted."},
			"output_tokens":        map[string]any{"type": "integer", "minimum": 1, "description": "Synthetic default: 128 when omitted."},
			"outputTokens":         map[string]any{"type": "integer", "minimum": 1, "description": "Synthetic default: 128 when omitted."},
			"target_concurrency":   map[string]any{"type": "integer", "minimum": 1, "description": "Synthetic default: 10 when neither target_concurrency nor target_request_rate is set. Mutually exclusive with target_request_rate."},
			"targetConcurrency":    map[string]any{"type": "integer", "minimum": 1},
			"target_request_rate":  map[string]any{"type": "number", "description": "Requests per second; mutually exclusive with target_concurrency."},
			"targetRequestRate":    map[string]any{"type": "number"},
			"cached_prefix_tokens": map[string]any{"type": "integer", "minimum": 0, "description": "Synthetic default: 0 when omitted."},
			"cachedPrefixTokens":   map[string]any{"type": "integer", "minimum": 0, "description": "Synthetic default: 0 when omitted."},
			"random_range_ratio":   map[string]any{"type": "number", "minimum": 0, "maximum": 1},
			"randomRangeRatio":     map[string]any{"type": "number", "minimum": 0, "maximum": 1},
			"seed":                 map[string]any{"type": "integer"},
		},
		"additionalProperties": false,
	}
}

func estimateOffloadSchema() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"enabled":                  map[string]any{"type": "boolean"},
			"cpu_kv_cache_gib":         map[string]any{"type": "number", "minimum": 0},
			"cpuKvCacheGiB":            map[string]any{"type": "number", "minimum": 0},
			"kv_cache_bytes_per_token": map[string]any{"type": "integer", "minimum": 0},
			"kvCacheBytesPerToken":     map[string]any{"type": "integer", "minimum": 0},
			"prefix_caching_enabled":   map[string]any{"type": "boolean"},
			"prefixCachingEnabled":     map[string]any{"type": "boolean"},
		},
		"additionalProperties": false,
	}
}

func estimateRoleSchema() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"replicas":               map[string]any{"type": "integer", "minimum": 1},
			"tensor_parallel_size":   map[string]any{"type": "integer", "minimum": 1},
			"tensorParallelSize":     map[string]any{"type": "integer", "minimum": 1},
			"pipeline_parallel_size": map[string]any{"type": "integer", "minimum": 0},
			"pipelineParallelSize":   map[string]any{"type": "integer", "minimum": 0},
			"data_parallel_size":     map[string]any{"type": "integer", "minimum": 0},
			"dataParallelSize":       map[string]any{"type": "integer", "minimum": 0},
			"expert_parallel_size":   map[string]any{"type": "integer", "minimum": 0},
			"expertParallelSize":     map[string]any{"type": "integer", "minimum": 0},
			"dp_attention":           map[string]any{"type": "boolean"},
			"dpAttention":            map[string]any{"type": "boolean"},
			"wide_ep_backend":        map[string]any{"type": "string", "enum": []string{"", "deepep", "nccl"}},
			"wideEpBackend":          map[string]any{"type": "string", "enum": []string{"", "deepep", "nccl"}},
			"wide_ep_num_slots":      map[string]any{"type": "integer", "minimum": 0},
			"wideEpNumSlots":         map[string]any{"type": "integer", "minimum": 0},
			"max_model_len":          map[string]any{"type": "integer", "minimum": 0},
			"maxModelLen":            map[string]any{"type": "integer", "minimum": 0},
			"gpu_memory_utilization": map[string]any{"type": "number"},
			"gpuMemoryUtilization":   map[string]any{"type": "number"},
			"engine_args":            map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
			"engineArgs":             map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
		},
		"additionalProperties": false,
	}
}

func estimateRoleBoundsSchema() map[string]any {
	intBounds := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"min": map[string]any{"type": "integer", "minimum": 0},
			"max": map[string]any{"type": "integer", "minimum": 0},
		},
		"additionalProperties": false,
	}
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"replicas":               intBounds,
			"tensor_parallel_size":   intBounds,
			"tensorParallelSize":     intBounds,
			"pipeline_parallel_size": intBounds,
			"pipelineParallelSize":   intBounds,
			"data_parallel_size":     intBounds,
			"dataParallelSize":       intBounds,
			"expert_parallel_size":   intBounds,
			"expertParallelSize":     intBounds,
		},
		"additionalProperties": false,
	}
}

func (s *Server) registerEstimateTools() {
	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileEstimate,
		Spec: ToolSpec{
			Name:        "estimate_support",
			Description: "Check whether AISimulate supports a model, GPU SKU, engine, quantization, and Dynamo preset tuple (simulated capability check, no live cluster changes).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id":     map[string]any{"type": "string"},
					"clusterId":      map[string]any{"type": "string"},
					"model":          map[string]any{"type": "string"},
					"gpu_sku":        map[string]any{"type": "string"},
					"gpuSku":         map[string]any{"type": "string"},
					"engine":         map[string]any{"type": "string", "enum": []string{"vllm", "sglang", "trtllm"}},
					"engine_version": map[string]any{"type": "string"},
					"engineVersion":  map[string]any{"type": "string"},
					"quantization":   map[string]any{"type": "string"},
					"preset":         map[string]any{"type": "string", "enum": []string{"dynamo-agg", "dynamo-kv-router", "dynamo-disagg", "dynamo-wide-ep"}},
				},
				"required":             []string{"model"},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "Check AISimulate Support",
				ReadOnlyHint:    true,
				DestructiveHint: false,
				IdempotentHint:  true,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleEstimateSupport,
	})

	roleSchema := estimateRoleSchema()
	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileEstimate,
		Spec: ToolSpec{
			Name:        "estimate_replay",
			Description: "Run an AISimulate replay for a concrete Dynamo deployment topology and persist the estimate run history. Applies synthetic workload defaults (inputTokens=1024, outputTokens=128, cachedPrefixTokens=0, targetConcurrency=10 when omitted) and returns simulated metrics (not live cluster observations).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id":            map[string]any{"type": "string"},
					"clusterId":             map[string]any{"type": "string"},
					"model":                 map[string]any{"type": "string"},
					"gpu_sku":               map[string]any{"type": "string"},
					"gpuSku":                map[string]any{"type": "string"},
					"gpu_memory_gib":        map[string]any{"type": "number", "minimum": 0},
					"gpuMemoryGiB":          map[string]any{"type": "number", "minimum": 0},
					"model_params_billions": map[string]any{"type": "number", "minimum": 0},
					"modelParamsBillions":   map[string]any{"type": "number", "minimum": 0},
					"preset":                map[string]any{"type": "string", "enum": []string{"dynamo-agg", "dynamo-kv-router", "dynamo-disagg", "dynamo-wide-ep"}},
					"engine":                map[string]any{"type": "string", "enum": []string{"vllm", "sglang", "trtllm"}},
					"engine_version":        map[string]any{"type": "string"},
					"engineVersion":         map[string]any{"type": "string"},
					"quantization":          map[string]any{"type": "string"},
					"replicas":              map[string]any{"type": "integer", "minimum": 0},
					"tensor_parallel_size":  map[string]any{"type": "integer", "minimum": 0},
					"tensorParallelSize":    map[string]any{"type": "integer", "minimum": 0},
					"roles": map[string]any{
						"type":                 "object",
						"properties":           map[string]any{"worker": roleSchema, "prefill": roleSchema, "decode": roleSchema},
						"additionalProperties": false,
					},
					"workload": estimateWorkloadSchema(),
					"offload":  estimateOffloadSchema(),
				},
				"required":             []string{"model"},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "AISimulate Topology Replay",
				ReadOnlyHint:    false,
				DestructiveHint: false,
				IdempotentHint:  false,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleEstimateReplay,
	})

	boundsSchema := estimateRoleBoundsSchema()
	_ = s.registry.Register(ToolDefinition{
		Profile: ProfileEstimate,
		Spec: ToolSpec{
			Name:        "estimate_recommend",
			Description: "Search Dynamo-ready configurations via AISimulate to meet workload and SLA targets and persist the run history. Supports joint_search across dynamo-agg, dynamo-kv-router, and dynamo-disagg (plus optional vllm CPU KV offload), validate_adaptations replay re-verification, synthetic defaults (inputTokens=1024, outputTokens=128, cachedPrefixTokens=0, targetConcurrency=10, maxTotalGpus=32 capped to cluster healthy GPUs when cluster_id is set), and returns score, scoreSource, establishedOptimizations, selectionReason, alternativeReason, excludedCandidates, and defaultsApplied (simulated estimates, never heuristic fallbacks or unverified drafts).",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"cluster_id":            map[string]any{"type": "string"},
					"clusterId":             map[string]any{"type": "string"},
					"model":                 map[string]any{"type": "string"},
					"gpu_sku":               map[string]any{"type": "string"},
					"gpuSku":                map[string]any{"type": "string"},
					"gpu_memory_gib":        map[string]any{"type": "number", "minimum": 0},
					"gpuMemoryGiB":          map[string]any{"type": "number", "minimum": 0},
					"model_params_billions": map[string]any{"type": "number", "minimum": 0},
					"modelParamsBillions":   map[string]any{"type": "number", "minimum": 0},
					"objective":             map[string]any{"type": "string", "enum": []string{"find_configuration", "find_capacity"}},
					"strategy":              map[string]any{"type": "string", "enum": []string{"pareto", "min_gpus", "throughput_per_gpu", "e2e_latency", "throughput"}},
					"preset":                map[string]any{"type": "string", "enum": []string{"dynamo-agg", "dynamo-kv-router", "dynamo-disagg", "dynamo-wide-ep"}},
					"engine":                map[string]any{"type": "string", "enum": []string{"vllm", "sglang", "trtllm"}},
					"engine_version":        map[string]any{"type": "string"},
					"engineVersion":         map[string]any{"type": "string"},
					"quantization":          map[string]any{"type": "string"},
					"workload":              estimateWorkloadSchema(),
					"sla": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"ttft_target_ms": map[string]any{"type": "number"},
							"ttftTargetMs":   map[string]any{"type": "number"},
							"tpot_target_ms": map[string]any{"type": "number"},
							"tpotTargetMs":   map[string]any{"type": "number"},
							"itl_target_ms":  map[string]any{"type": "number"},
							"itlTargetMs":    map[string]any{"type": "number"},
							"e2e_target_ms":  map[string]any{"type": "number"},
							"e2eTargetMs":    map[string]any{"type": "number"},
						},
						"additionalProperties": false,
					},
					"offload": estimateOffloadSchema(),
					"search_space": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"presets":        map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
							"engines":        map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
							"quantizations":  map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
							"max_total_gpus": map[string]any{"type": "integer", "minimum": 0},
							"maxTotalGpus":   map[string]any{"type": "integer", "minimum": 0},
							"gpus_per_node":  map[string]any{"type": "integer", "minimum": 0},
							"gpusPerNode":    map[string]any{"type": "integer", "minimum": 0},
							"worker":         boundsSchema,
							"prefill":        boundsSchema,
							"decode":         boundsSchema,
						},
						"additionalProperties": false,
					},
					"searchSpace": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"presets":        map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
							"engines":        map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
							"quantizations":  map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
							"max_total_gpus": map[string]any{"type": "integer", "minimum": 0},
							"maxTotalGpus":   map[string]any{"type": "integer", "minimum": 0},
							"gpus_per_node":  map[string]any{"type": "integer", "minimum": 0},
							"gpusPerNode":    map[string]any{"type": "integer", "minimum": 0},
							"worker":         boundsSchema,
							"prefill":        boundsSchema,
							"decode":         boundsSchema,
						},
						"additionalProperties": false,
					},
					"max_candidates":       map[string]any{"type": "integer", "minimum": 0},
					"maxCandidates":        map[string]any{"type": "integer", "minimum": 0},
					"joint_search":         map[string]any{"type": "boolean", "description": "Search jointly across dynamo-agg, dynamo-kv-router, and dynamo-disagg plus optional vllm CPU KV offload when allowed."},
					"jointSearch":          map[string]any{"type": "boolean", "description": "Search jointly across dynamo-agg, dynamo-kv-router, and dynamo-disagg plus optional vllm CPU KV offload when allowed."},
					"validate_adaptations": map[string]any{"type": "boolean", "description": "Re-verify capacity-adapted candidate topologies via AISimulate replay and exclude candidates that fail validation or SLA/capacity checks."},
					"validateAdaptations":  map[string]any{"type": "boolean", "description": "Re-verify capacity-adapted candidate topologies via AISimulate replay and exclude candidates that fail validation or SLA/capacity checks."},
				},
				"required":             []string{"model"},
				"additionalProperties": false,
			},
			Annotations: &ToolAnnotations{
				Title:           "AISimulate Configuration Recommendation",
				ReadOnlyHint:    false,
				DestructiveHint: false,
				IdempotentHint:  false,
				OpenWorldHint:   false,
			},
		},
		Handler: s.handleEstimateRecommend,
	})
}

func (s *Server) handleEstimateSupport(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake     string `json:"cluster_id"`
		ClusterIDCamel     string `json:"clusterId"`
		Model              string `json:"model"`
		GPUSkuSnake        string `json:"gpu_sku"`
		GPUSkuCamel        string `json:"gpuSku"`
		Engine             string `json:"engine"`
		EngineVersionSnake string `json:"engine_version"`
		EngineVersionCamel string `json:"engineVersion"`
		Quantization       string `json:"quantization"`
		Preset             string `json:"preset"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.estimate == nil {
		return ToolErrorResultWithField("unavailable", "AISimulate estimate service is not configured", "provider", estimateUnavailableHint), nil
	}
	resp, err := s.estimate.Support(ctx, estimate.SupportRequest{
		ClusterID:     firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel),
		Model:         args.Model,
		GPUSku:        firstNonEmpty(args.GPUSkuSnake, args.GPUSkuCamel),
		Engine:        args.Engine,
		EngineVersion: firstNonEmpty(args.EngineVersionSnake, args.EngineVersionCamel),
		Quantization:  args.Quantization,
		Preset:        args.Preset,
	})
	if err != nil {
		return mapEstimateError(err), nil
	}
	return ToolResultJSON(estimateSupportMCPView{
		SupportResponse: resp,
		Disclaimer:      estimateDisclaimer,
	}), nil
}

func (s *Server) handleEstimateReplay(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake      string              `json:"cluster_id"`
		ClusterIDCamel      string              `json:"clusterId"`
		Model               string              `json:"model"`
		GPUSkuSnake         string              `json:"gpu_sku"`
		GPUSkuCamel         string              `json:"gpuSku"`
		GPUMemoryGiBSnake   float64             `json:"gpu_memory_gib"`
		GPUMemoryGiBCamel   float64             `json:"gpuMemoryGiB"`
		ModelParamsSnake    float64             `json:"model_params_billions"`
		ModelParamsCamel    float64             `json:"modelParamsBillions"`
		Preset              string              `json:"preset"`
		Engine              string              `json:"engine"`
		EngineVersionSnake  string              `json:"engine_version"`
		EngineVersionCamel  string              `json:"engineVersion"`
		Quantization        string              `json:"quantization"`
		Replicas            int                 `json:"replicas"`
		TPSnake             int                 `json:"tensor_parallel_size"`
		TPCamel             int                 `json:"tensorParallelSize"`
		Roles               *deploymentRolesArg `json:"roles"`
		Workload            *workloadArg        `json:"workload"`
		Offload             *offloadArg         `json:"offload"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.estimate == nil {
		return ToolErrorResultWithField("unavailable", "AISimulate estimate service is not configured", "provider", estimateUnavailableHint), nil
	}
	wl, errRes := args.Workload.toWorkloadConfig()
	if errRes != nil {
		return *errRes, nil
	}
	gpuMem := args.GPUMemoryGiBSnake
	if gpuMem == 0 {
		gpuMem = args.GPUMemoryGiBCamel
	}
	modelParams := args.ModelParamsSnake
	if modelParams == 0 {
		modelParams = args.ModelParamsCamel
	}
	tp := args.TPSnake
	if tp == 0 {
		tp = args.TPCamel
	}
	resp, err := s.estimate.Replay(ctx, estimate.ReplayRequest{
		ClusterID:           firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel),
		Model:               args.Model,
		GPUSku:              firstNonEmpty(args.GPUSkuSnake, args.GPUSkuCamel),
		GPUMemoryGiB:        gpuMem,
		ModelParamsBillions: modelParams,
		Preset:              args.Preset,
		Engine:              args.Engine,
		EngineVersion:       firstNonEmpty(args.EngineVersionSnake, args.EngineVersionCamel),
		Quantization:        args.Quantization,
		Replicas:            args.Replicas,
		TensorParallelSize:  tp,
		Roles:               args.Roles.toDeploymentRoles(),
		Workload:            wl,
		Offload:             args.Offload.toOffloadConfig(),
	})
	if err != nil {
		return mapEstimateError(err), nil
	}
	return ToolResultJSON(estimateReplayMCPView{
		ReplayResponse: resp,
		Disclaimer:     estimateDisclaimer,
	}), nil
}

func (s *Server) handleEstimateRecommend(ctx context.Context, raw json.RawMessage) (CallToolResult, error) {
	var args struct {
		ClusterIDSnake     string          `json:"cluster_id"`
		ClusterIDCamel     string          `json:"clusterId"`
		Model              string          `json:"model"`
		GPUSkuSnake        string          `json:"gpu_sku"`
		GPUSkuCamel        string          `json:"gpuSku"`
		GPUMemoryGiBSnake  float64         `json:"gpu_memory_gib"`
		GPUMemoryGiBCamel  float64         `json:"gpuMemoryGiB"`
		ModelParamsSnake   float64         `json:"model_params_billions"`
		ModelParamsCamel   float64         `json:"modelParamsBillions"`
		Objective          string          `json:"objective"`
		Strategy           string          `json:"strategy"`
		Preset             string          `json:"preset"`
		Engine             string          `json:"engine"`
		EngineVersionSnake string          `json:"engine_version"`
		EngineVersionCamel string          `json:"engineVersion"`
		Quantization       string          `json:"quantization"`
		Workload           *workloadArg    `json:"workload"`
		SLA                *slaArg         `json:"sla"`
		Offload            *offloadArg     `json:"offload"`
		SearchSpaceSnake   *searchSpaceArg `json:"search_space"`
		SearchSpaceCamel   *searchSpaceArg `json:"searchSpace"`
		MaxCandidatesSnake       int             `json:"max_candidates"`
		MaxCandidatesCamel       int             `json:"maxCandidates"`
		JointSearchSnake         *bool           `json:"joint_search"`
		JointSearchCamel         *bool           `json:"jointSearch"`
		ValidateAdaptationsSnake *bool           `json:"validate_adaptations"`
		ValidateAdaptationsCamel *bool           `json:"validateAdaptations"`
	}
	if errRes := decodeArgs(raw, &args); errRes != nil {
		return *errRes, nil
	}
	if s.estimate == nil {
		return ToolErrorResultWithField("unavailable", "AISimulate estimate service is not configured", "provider", estimateUnavailableHint), nil
	}
	if args.JointSearchSnake != nil && args.JointSearchCamel != nil && *args.JointSearchSnake != *args.JointSearchCamel {
		return ToolErrorResultWithField("invalid_request", "specify either joint_search or jointSearch with matching values", "joint_search", "Pass a single joint_search boolean."), nil
	}
	if args.ValidateAdaptationsSnake != nil && args.ValidateAdaptationsCamel != nil && *args.ValidateAdaptationsSnake != *args.ValidateAdaptationsCamel {
		return ToolErrorResultWithField("invalid_request", "specify either validate_adaptations or validateAdaptations with matching values", "validate_adaptations", "Pass a single validate_adaptations boolean."), nil
	}
	jointSearch := false
	if args.JointSearchSnake != nil {
		jointSearch = *args.JointSearchSnake
	} else if args.JointSearchCamel != nil {
		jointSearch = *args.JointSearchCamel
	}
	validateAdaptations := false
	if args.ValidateAdaptationsSnake != nil {
		validateAdaptations = *args.ValidateAdaptationsSnake
	} else if args.ValidateAdaptationsCamel != nil {
		validateAdaptations = *args.ValidateAdaptationsCamel
	}
	wl, errRes := args.Workload.toWorkloadConfig()
	if errRes != nil {
		return *errRes, nil
	}
	gpuMem := args.GPUMemoryGiBSnake
	if gpuMem == 0 {
		gpuMem = args.GPUMemoryGiBCamel
	}
	modelParams := args.ModelParamsSnake
	if modelParams == 0 {
		modelParams = args.ModelParamsCamel
	}
	searchSpace := args.SearchSpaceSnake
	if searchSpace == nil {
		searchSpace = args.SearchSpaceCamel
	}
	maxCandidates := args.MaxCandidatesSnake
	if maxCandidates == 0 {
		maxCandidates = args.MaxCandidatesCamel
	}
	resp, err := s.estimate.Recommend(ctx, estimate.RecommendRequest{
		ClusterID:           firstNonEmpty(args.ClusterIDSnake, args.ClusterIDCamel),
		Model:               args.Model,
		GPUSku:              firstNonEmpty(args.GPUSkuSnake, args.GPUSkuCamel),
		GPUMemoryGiB:        gpuMem,
		ModelParamsBillions: modelParams,
		Objective:           args.Objective,
		Strategy:            args.Strategy,
		Preset:              args.Preset,
		Engine:              args.Engine,
		EngineVersion:       firstNonEmpty(args.EngineVersionSnake, args.EngineVersionCamel),
		Quantization:        args.Quantization,
		Workload:            wl,
		SLA:                 args.SLA.toSLAConfig(),
		Offload:             args.Offload.toOffloadConfig(),
		SearchSpace:         searchSpace.toSearchSpaceConfig(),
		MaxCandidates:       maxCandidates,
		JointSearch:         jointSearch,
		ValidateAdaptations: validateAdaptations,
	})
	if err != nil {
		return mapEstimateError(err), nil
	}
	return ToolResultJSON(estimateRecommendMCPView{
		RecommendResponse: resp,
		Disclaimer:        estimateDisclaimer,
	}), nil
}

func mapEstimateError(err error) CallToolResult {
	if errors.Is(err, estimate.ErrProviderUnavailable) {
		return ToolErrorResultWithField("unavailable", err.Error(), "provider", estimateUnavailableHint)
	}
	var apiErr *estimate.APIError
	if !errors.As(err, &apiErr) {
		return ToolErrorResult("estimate_error", err.Error(), "Review input arguments and AISimulate provider status.")
	}
	if apiErr.Code == "estimate_provider_unavailable" || apiErr.Status == http.StatusServiceUnavailable {
		return ToolErrorResultWithField("unavailable", apiErr.Message, "provider", estimateUnavailableHint)
	}
	field, hint := estimateErrorFieldAndHint(apiErr.Code, apiErr.Message)
	return ToolErrorResultWithField(apiErr.Code, apiErr.Message, field, hint)
}

func estimateErrorFieldAndHint(code, msg string) (string, string) {
	lower := strings.ToLower(msg)
	switch code {
	case "estimate_busy":
		return "concurrency", "Wait for an in-flight estimate to finish or raise GPUVORTEX_AISIMULATE_MAX_CONCURRENCY."
	case "invalid_workload":
		if strings.Contains(lower, "targetconcurrency") || strings.Contains(lower, "targetrequestrate") {
			return "workload.target_concurrency", "Provide either target_concurrency or target_request_rate, never both."
		}
		if strings.Contains(lower, "cachedprefixtokens") {
			return "workload.cached_prefix_tokens", "Ensure cached_prefix_tokens is >= 0 and does not exceed input_tokens."
		}
		if strings.Contains(lower, "randomrangeratio") {
			return "workload.random_range_ratio", "Provide a finite number between 0 and 1."
		}
		return "workload", "Check workload token counts, target_concurrency, and target_request_rate bounds."
	case "invalid_offload_config":
		return "offload", "CPU KV-cache offload requires engine=vllm, offload.prefix_caching_enabled=true, and offload.cpu_kv_cache_gib > 0."
	case "invalid_preset":
		return "preset", "Use one of: dynamo-agg, dynamo-kv-router, dynamo-disagg, dynamo-wide-ep."
	case "invalid_engine":
		return "engine", "Use one of: vllm, sglang, trtllm."
	case "invalid_roles":
		return "roles", "Use roles.prefill and roles.decode for dynamo-disagg, or roles.worker for dynamo-agg, dynamo-kv-router, and dynamo-wide-ep."
	case "invalid_objective":
		return "objective", "Use one of: find_configuration, find_capacity."
	case "invalid_strategy":
		return "strategy", "Use one of: pareto, min_gpus, throughput_per_gpu, e2e_latency, throughput."
	case "invalid_sla":
		return "sla", "Provide positive finite millisecond thresholds for SLA targets."
	case "invalid_search_space":
		return "search_space", "Verify search_space presets, engines, quantizations, and non-negative min/max bounds."
	case "invalid_request":
		if strings.Contains(lower, "model is required") {
			return "model", "Provide a model identifier (for example Qwen/Qwen3-8B)."
		}
		if strings.Contains(lower, "gpumemorygib") {
			return "gpu_memory_gib", "Provide a finite number >= 0."
		}
		if strings.Contains(lower, "modelparamsbillions") {
			return "model_params_billions", "Provide a finite number >= 0."
		}
		if strings.Contains(lower, "maxcandidates") {
			return "max_candidates", "Provide a non-negative integer."
		}
		return "", "Review the estimate request parameters and retry."
	case "estimate_timeout":
		return "provider", "Narrow the search_space or raise GPUVORTEX_AISIMULATE_TIMEOUT_SECONDS."
	case "estimate_canceled":
		return "provider", "Retry the estimate request if a result is still needed."
	case "estimate_provider_failed":
		return "provider", "Inspect the configured AISimulate provider logs and connectivity, then retry."
	case "store_error":
		return "store", "Check control-plane SQLite store health and disk space."
	default:
		return "", "Review the estimate request parameters and retry."
	}
}
