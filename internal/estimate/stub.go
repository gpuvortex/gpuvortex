// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package estimate

import (
	"context"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	defaultGPUSku              = "H100-80GB"
	defaultStubModelParamsB    = 8.0
	defaultStubSimulatedWindow = 60.0
	defaultMaxCandidates       = 8
	maxAllowedCandidates       = 32
	gibBytes                   = 1024.0 * 1024.0 * 1024.0
)

var (
	stubMoEParamsPattern      = regexp.MustCompile(`(?i)(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b`)
	stubStandardParamsPattern = regexp.MustCompile(`(?i)(?:^|[-_/\s])(\d+(?:\.\d+)?)b(?:$|[-_/\s\.])`)
	stubSKUMemoryPattern      = regexp.MustCompile(`(?i)(\d+)\s*gb`)
)

type skuProfile struct {
	name          string
	memoryGiB     float64
	computeTFLOPS float64
	memBWGBps     float64
}

type engineProfile struct {
	defaultVersion string
	computeEff     float64
	bwEff          float64
}

type quantProfile struct {
	bytesPerParam float64
	computeMult   float64
	bwMult        float64
}

var engineProfiles = map[string]engineProfile{
	EngineVLLM:   {defaultVersion: "0.8.4", computeEff: 0.42, bwEff: 0.62},
	EngineSGLang: {defaultVersion: "0.4.4", computeEff: 0.45, bwEff: 0.64},
	EngineTRTLLM: {defaultVersion: "0.18.0", computeEff: 0.48, bwEff: 0.68},
}

var quantProfiles = map[string]quantProfile{
	"fp32": {bytesPerParam: 4.0, computeMult: 0.55, bwMult: 0.90},
	"bf16": {bytesPerParam: 2.0, computeMult: 1.00, bwMult: 1.00},
	"fp16": {bytesPerParam: 2.0, computeMult: 1.00, bwMult: 1.00},
	"fp8":  {bytesPerParam: 1.0, computeMult: 1.65, bwMult: 1.05},
	"int8": {bytesPerParam: 1.0, computeMult: 1.45, bwMult: 1.02},
	"int4": {bytesPerParam: 0.5, computeMult: 1.90, bwMult: 1.08},
}

// StubOptions configures deterministic delay, hook, candidate injection, replay override, and start notification callbacks for testing.
type StubOptions struct {
	Delay             time.Duration
	Hook              func(ctx context.Context, kind string) error
	Started           chan<- string
	InjectCandidates  func(req RecommendRequest) []RecommendationCandidate
	ReplayHook        func(ctx context.Context, req ReplayRequest) (ReplayResponse, bool, error)
	ForceTieBreakPair bool
}

// StubProvider implements a deterministic zero-GPU, zero-Python AISimulate provider.
type StubProvider struct {
	opts StubOptions
}

// NewStubProvider returns a deterministic StubProvider with no delay or hook.
func NewStubProvider() *StubProvider {
	return &StubProvider{}
}

// NewStubProviderWithOptions returns a deterministic StubProvider with custom testing hooks.
func NewStubProviderWithOptions(opts StubOptions) *StubProvider {
	return &StubProvider{opts: opts}
}

func (p *StubProvider) waitAndHook(ctx context.Context, kind string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if p.opts.Started != nil {
		select {
		case p.opts.Started <- kind:
		default:
		}
	}
	if p.opts.Delay > 0 {
		timer := time.NewTimer(p.opts.Delay)
		defer timer.Stop()
		select {
		case <-timer.C:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if p.opts.Hook != nil {
		if err := p.opts.Hook(ctx, kind); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// Health returns static readiness metadata for the deterministic stub provider.
func (p *StubProvider) Health(_ context.Context) EstimateStatusResponse {
	return EstimateStatusResponse{
		Mode:           "stub",
		Provider:       "aisimulate-stub",
		Available:      true,
		RuntimeProfile: RuntimeProfileEngineReplayV1,
		Detail:         "deterministic zero-GPU AISimulate stub provider active",
	}
}

// Support reports supported engines and topologies for the requested model/GPU tuple.
func (p *StubProvider) Support(ctx context.Context, req SupportRequest) (SupportResponse, error) {
	if err := p.waitAndHook(ctx, RunKindSupport); err != nil {
		return SupportResponse{}, err
	}

	sku := resolveSKUProfile(req.GPUSku, 0)
	engine := strings.ToLower(strings.TrimSpace(req.Engine))
	if engine == "" {
		engine = EngineVLLM
	}
	preset := strings.ToLower(strings.TrimSpace(req.Preset))
	quant := strings.ToLower(strings.TrimSpace(req.Quantization))
	if quant == "" {
		quant = "bf16"
	}

	supportedEngines := []string{EngineVLLM, EngineSGLang, EngineTRTLLM}
	supportedTopologies := []string{PresetAggregated, PresetDisaggregated, PresetKVRouter, PresetWideEP}

	ep, ok := engineProfiles[engine]
	if !ok {
		return SupportResponse{
			Supported:           false,
			Reason:              fmt.Sprintf("unsupported engine %q (supported: vllm, sglang, trtllm)", req.Engine),
			SupportedEngines:    supportedEngines,
			SupportedTopologies: supportedTopologies,
			GPUSku:              sku.name,
			RuntimeProfile:      RuntimeProfileEngineReplayV1,
		}, nil
	}
	if preset != "" && preset != PresetAggregated && preset != PresetDisaggregated && preset != PresetKVRouter && preset != PresetWideEP {
		return SupportResponse{
			Supported:           false,
			Reason:              fmt.Sprintf("unsupported topology preset %q", req.Preset),
			SupportedEngines:    supportedEngines,
			SupportedTopologies: supportedTopologies,
			GPUSku:              sku.name,
			EngineVersion:       firstNonEmpty(strings.TrimSpace(req.EngineVersion), ep.defaultVersion),
			RuntimeProfile:      RuntimeProfileEngineReplayV1,
		}, nil
	}
	if _, ok := quantProfiles[quant]; !ok {
		return SupportResponse{
			Supported:           false,
			Reason:              fmt.Sprintf("unsupported quantization %q (supported: fp32, bf16, fp16, fp8, int8, int4)", req.Quantization),
			SupportedEngines:    supportedEngines,
			SupportedTopologies: supportedTopologies,
			GPUSku:              sku.name,
			EngineVersion:       firstNonEmpty(strings.TrimSpace(req.EngineVersion), ep.defaultVersion),
			RuntimeProfile:      RuntimeProfileEngineReplayV1,
		}, nil
	}

	return SupportResponse{
		Supported:           true,
		Reason:              "supported by deterministic stub replay profile",
		SupportedEngines:    supportedEngines,
		SupportedTopologies: supportedTopologies,
		GPUSku:              sku.name,
		EngineVersion:       firstNonEmpty(strings.TrimSpace(req.EngineVersion), ep.defaultVersion),
		RuntimeProfile:      RuntimeProfileEngineReplayV1,
	}, nil
}

// Replay deterministically computes latency, throughput, cache reuse, and token accounting metrics.
func (p *StubProvider) Replay(ctx context.Context, req ReplayRequest) (ReplayResponse, error) {
	if err := p.waitAndHook(ctx, RunKindReplay); err != nil {
		return ReplayResponse{}, err
	}
	if p.opts.ReplayHook != nil {
		if resp, handled, err := p.opts.ReplayHook(ctx, req); handled {
			return resp, err
		}
	}

	normalized, err := normalizeReplayDefaults(req)
	if err != nil {
		return ReplayResponse{}, err
	}

	metrics, totalGPUs, warnings := simulateTopology(
		normalized.Model,
		normalized.ModelParamsBillions,
		normalized.GPUSku,
		normalized.GPUMemoryGiB,
		normalized.Preset,
		normalized.Engine,
		normalized.Quantization,
		*normalized.Roles,
		normalized.Workload,
		normalized.Offload,
	)

	sku := resolveSKUProfile(normalized.GPUSku, normalized.GPUMemoryGiB)
	return ReplayResponse{
		RuntimeProfile:         RuntimeProfileEngineReplayV1,
		Model:                  normalized.Model,
		GPUSku:                 sku.name,
		Preset:                 normalized.Preset,
		Roles:                  *normalized.Roles,
		TotalGPUs:              totalGPUs,
		Engine:                 normalized.Engine,
		EngineVersion:          normalized.EngineVersion,
		Quantization:           normalized.Quantization,
		Workload:               normalized.Workload,
		Offload:                cloneOffload(normalized.Offload),
		TTFTMs:                 metrics.TTFTMs,
		TPOTMs:                 metrics.TPOTMs,
		ITLMs:                  metrics.ITLMs,
		E2EMs:                  metrics.E2EMs,
		ThroughputTokensPerSec: metrics.ThroughputTokensPerSec,
		RequestRateRps:         metrics.RequestRateRps,
		PrefixCacheReusedRatio: metrics.PrefixCacheReusedRatio,
		RequestAccounting:      metrics.RequestAccounting,
		Warnings:               warnings,
	}, nil
}

// Recommend searches Dynamo-ready aggregate and disaggregated topologies using the deterministic replay model.
func (p *StubProvider) Recommend(ctx context.Context, req RecommendRequest) (RecommendResponse, error) {
	if err := p.waitAndHook(ctx, RunKindRecommend); err != nil {
		return RecommendResponse{}, err
	}

	sku := resolveSKUProfile(req.GPUSku, req.GPUMemoryGiB)
	objective := req.Objective
	if objective == "" {
		objective = ObjectiveFindConfiguration
	}
	strategy := req.Strategy
	if strategy == "" {
		strategy = StrategyPareto
	}
	maxCandidates := req.MaxCandidates
	if maxCandidates <= 0 {
		maxCandidates = defaultMaxCandidates
	}
	if maxCandidates > maxAllowedCandidates {
		maxCandidates = maxAllowedCandidates
	}

	presets := candidatePresets(req)
	engines := candidateEngines(req)
	quants := candidateQuantizations(req)
	maxTotalGPUs := DefaultMaxTotalGPUs
	gpusPerNode := 8
	if req.SearchSpace != nil {
		if req.SearchSpace.MaxTotalGPUs > 0 {
			maxTotalGPUs = req.SearchSpace.MaxTotalGPUs
		}
		if req.SearchSpace.GPUsPerNode > 0 {
			gpusPerNode = req.SearchSpace.GPUsPerNode
		}
	}

	paramsB := req.ModelParamsBillions
	if paramsB <= 0 {
		paramsB = inferModelParamsBillions(req.Model)
	}

	candidates := make([]RecommendationCandidate, 0, 24)
	warnings := make([]string, 0)
	seen := make(map[string]struct{})

	if p.opts.ForceTieBreakPair {
		aggRoles := DeploymentRoles{Worker: &RoleConfig{Replicas: 2, TensorParallelSize: 1, PipelineParallelSize: 1, DataParallelSize: 1}}
		kvRoles := DeploymentRoles{Worker: &RoleConfig{Replicas: 2, TensorParallelSize: 1, PipelineParallelSize: 1, DataParallelSize: 1}}
		offloadCfg := &OffloadConfig{Enabled: true, CPUKVCacheGiB: DefaultJointOffloadGiB, PrefixCachingEnabled: true}
		aggMetrics, aggGPUs, aggWarnings := simulateTopology(req.Model, paramsB, sku.name, sku.memoryGiB, PresetAggregated, EngineVLLM, "bf16", aggRoles, req.Workload, nil)
		kvMetrics, kvGPUs, kvWarnings := simulateTopology(req.Model, paramsB, sku.name, sku.memoryGiB, PresetKVRouter, EngineVLLM, "bf16", kvRoles, req.Workload, offloadCfg)
		ep := engineProfiles[EngineVLLM]
		engineVersion := firstNonEmpty(strings.TrimSpace(req.EngineVersion), ep.defaultVersion)
		aggCand := RecommendationCandidate{
			Preset:           PresetAggregated,
			Engine:           EngineVLLM,
			EngineVersion:    engineVersion,
			Quantization:     "bf16",
			Roles:            aggRoles,
			TotalGPUs:        aggGPUs,
			PredictedMetrics: aggMetrics,
			SLAMet:           evaluateSLA(aggMetrics, req.SLA),
			FeasibleCapacity: estimateFeasibleCapacity(req.Model, paramsB, sku.name, sku.memoryGiB, PresetAggregated, EngineVLLM, "bf16", aggRoles, req.Workload, nil, req.SLA, objective),
			Score:            99.44,
			ScoreSource:      ScoreSourceAISimulate,
			Notes:            append([]string{"synthetic tie-break baseline candidate (0 optimizations)"}, aggWarnings...),
		}
		kvCand := RecommendationCandidate{
			Preset:           PresetKVRouter,
			Engine:           EngineVLLM,
			EngineVersion:    engineVersion,
			Quantization:     "bf16",
			Roles:            kvRoles,
			TotalGPUs:        kvGPUs,
			PredictedMetrics: kvMetrics,
			SLAMet:           evaluateSLA(kvMetrics, req.SLA),
			FeasibleCapacity: estimateFeasibleCapacity(req.Model, paramsB, sku.name, sku.memoryGiB, PresetKVRouter, EngineVLLM, "bf16", kvRoles, req.Workload, offloadCfg, req.SLA, objective),
			Offload:          offloadCfg,
			Score:            99.41,
			ScoreSource:      ScoreSourceAISimulate,
			Notes:            append([]string{"synthetic tie-break candidate (KV routing + CPU KV-cache offload)"}, kvWarnings...),
		}
		kvCand.EstablishedOptimizations = deriveEstablishedOptimizations(kvCand)
		candidates = append(candidates, aggCand, kvCand)
	} else {
		for _, preset := range presets {
			for _, engine := range engines {
				ep := engineProfiles[engine]
				engineVersion := firstNonEmpty(strings.TrimSpace(req.EngineVersion), ep.defaultVersion)
				offloadVariants := buildOffloadVariants(req, engine)
				for _, quant := range quants {
					if err := ctx.Err(); err != nil {
						return RecommendResponse{}, err
					}
					qp := quantProfiles[quant]
					minTP := minimumFitTP(paramsB, qp.bytesPerParam, sku.memoryGiB)
					topologies := buildCandidateTopologies(preset, paramsB, quant, sku.memoryGiB, maxTotalGPUs, gpusPerNode, req.SearchSpace)
					for _, roles := range topologies {
						for _, offloadCfg := range offloadVariants {
							if err := ctx.Err(); err != nil {
								return RecommendResponse{}, err
							}
							key := candidateKey(preset, engine, quant, roles, offloadCfg)
							if _, exists := seen[key]; exists {
								continue
							}
							seen[key] = struct{}{}

							metrics, totalGPUs, evalWarnings := simulateTopology(
								req.Model,
								paramsB,
								sku.name,
								sku.memoryGiB,
								preset,
								engine,
								quant,
								roles,
								req.Workload,
								offloadCfg,
							)
							slaMet := evaluateSLA(metrics, req.SLA)
							capEst := estimateFeasibleCapacity(
								req.Model,
								paramsB,
								sku.name,
								sku.memoryGiB,
								preset,
								engine,
								quant,
								roles,
								req.Workload,
								offloadCfg,
								req.SLA,
								objective,
							)

							notes := make([]string, 0, len(evalWarnings)+2)
							if preset == PresetDisaggregated {
								notes = append(notes, "disaggregated prefill/decode pool isolates TTFT and decode TPOT")
							} else if preset == PresetKVRouter {
								notes = append(notes, "KV-aware routing improves shared prefix cache hit rate")
							} else if preset == PresetWideEP {
								notes = append(notes, "Wide-EP worker pool shards MoE experts across TP*DP devices")
							} else {
								notes = append(notes, "aggregated worker pool minimizes inter-role KV transfer overhead")
							}
							if offloadCfg != nil && offloadCfg.Enabled {
								notes = append(notes, fmt.Sprintf("CPU KV-cache offload enabled (%.1f GiB)", offloadCfg.CPUKVCacheGiB))
							}
							notes = append(notes, evalWarnings...)

							cand := RecommendationCandidate{
								Preset:           preset,
								Engine:           engine,
								EngineVersion:    engineVersion,
								Quantization:     quant,
								Roles:            roles,
								TotalGPUs:        totalGPUs,
								PredictedMetrics: metrics,
								SLAMet:           slaMet,
								FeasibleCapacity: capEst,
								Offload:          cloneOffload(offloadCfg),
								ScoreSource:      ScoreSourceAISimulate,
								CapacityAdapted:  minTP > 1,
								Notes:            notes,
							}
							cand.EstablishedOptimizations = deriveEstablishedOptimizations(cand)
							candidates = append(candidates, cand)
						}
					}
				}
			}
		}
	}

	if p.opts.InjectCandidates != nil {
		// Preserve injected candidates unfiltered so Service validation and adaptation replay can exercise them.
		candidates = append(candidates, p.opts.InjectCandidates(req)...)
		return RecommendResponse{
			RuntimeProfile: RuntimeProfileEngineReplayV1,
			Model:          req.Model,
			GPUSku:         sku.name,
			Objective:      objective,
			Strategy:       strategy,
			Candidates:     candidates,
			Warnings:       warnings,
		}, nil
	}

	if len(candidates) == 0 {
		warnings = append(warnings, "no candidate configurations fit within the requested search space and VRAM headroom")
	} else {
		if !p.opts.ForceTieBreakPair {
			computeCandidateScores(candidates, strategy, objective)
		}
		candidates = finalizeCandidates(candidates, strategy, objective, maxCandidates, req.JointSearch)
	}

	return RecommendResponse{
		RuntimeProfile: RuntimeProfileEngineReplayV1,
		Model:          req.Model,
		GPUSku:         sku.name,
		Objective:      objective,
		Strategy:       strategy,
		Candidates:     candidates,
		Warnings:       warnings,
	}, nil
}

func normalizeReplayDefaults(req ReplayRequest) (ReplayRequest, error) {
	if req.Preset == "" {
		req.Preset = PresetAggregated
	}
	if req.Engine == "" {
		req.Engine = EngineVLLM
	}
	ep, ok := engineProfiles[req.Engine]
	if !ok {
		return ReplayRequest{}, fmt.Errorf("unsupported engine %q", req.Engine)
	}
	if req.EngineVersion == "" {
		req.EngineVersion = ep.defaultVersion
	}
	if req.Quantization == "" {
		req.Quantization = "bf16"
	}
	if req.Workload.InputTokens == 0 {
		req.Workload.InputTokens = DefaultInputTokens
	}
	if req.Workload.OutputTokens == 0 {
		req.Workload.OutputTokens = DefaultOutputTokens
	}
	if req.Workload.TargetConcurrency == nil && req.Workload.TargetRequestRate == nil {
		c := DefaultTargetConcurrency
		req.Workload.TargetConcurrency = &c
	}
	if req.Roles == nil || (req.Roles.Worker == nil && req.Roles.Prefill == nil && req.Roles.Decode == nil) {
		replicas := req.Replicas
		if replicas < 1 {
			replicas = 1
		}
		tp := req.TensorParallelSize
		if tp < 1 {
			tp = 1
		}
		if req.Preset == PresetDisaggregated {
			req.Roles = &DeploymentRoles{
				Prefill: &RoleConfig{Replicas: 1, TensorParallelSize: tp, PipelineParallelSize: 1, DataParallelSize: 1},
				Decode:  &RoleConfig{Replicas: replicas, TensorParallelSize: tp, PipelineParallelSize: 1, DataParallelSize: 1},
			}
		} else {
			worker := &RoleConfig{Replicas: replicas, TensorParallelSize: tp, PipelineParallelSize: 1, DataParallelSize: 1}
			if req.Preset == PresetWideEP {
				worker.ExpertParallelSize = tp
			}
			req.Roles = &DeploymentRoles{Worker: worker}
		}
	}
	return req, nil
}

func simulateTopology(
	model string,
	paramsB float64,
	gpuSku string,
	gpuMemoryGiB float64,
	preset string,
	engine string,
	quant string,
	roles DeploymentRoles,
	workload WorkloadConfig,
	offload *OffloadConfig,
) (PredictedMetrics, int, []string) {
	if paramsB <= 0 {
		paramsB = inferModelParamsBillions(model)
	}
	sku := resolveSKUProfile(gpuSku, gpuMemoryGiB)
	ep := engineProfiles[engine]
	qp := quantProfiles[quant]

	inputTokens := workload.InputTokens
	if inputTokens <= 0 {
		inputTokens = DefaultInputTokens
	}
	outputTokens := workload.OutputTokens
	if outputTokens <= 0 {
		outputTokens = DefaultOutputTokens
	}

	effectiveInput := float64(inputTokens)
	if workload.RandomRangeRatio > 0 {
		effectiveInput *= (1.0 - 0.15*workload.RandomRangeRatio)
	}
	if effectiveInput < 1 {
		effectiveInput = 1
	}

	// Prefix reuse model: explicit cached tokens, router affinity, and optional CPU offload.
	cachedRatio := 0.0
	if workload.CachedPrefixTokens > 0 {
		cachedRatio = float64(workload.CachedPrefixTokens) / float64(inputTokens)
	}
	if preset == PresetKVRouter {
		cachedRatio += 0.12
	}
	offloadActive := offload != nil && offload.Enabled && offload.PrefixCachingEnabled && offload.CPUKVCacheGiB > 0
	if offloadActive {
		boost := math.Min(0.28, 0.08+0.025*math.Log2(1.0+offload.CPUKVCacheGiB))
		cachedRatio += boost
	}
	if cachedRatio > 0.90 {
		cachedRatio = 0.90
	}
	uncachedPrefillTokens := effectiveInput * (1.0 - cachedRatio)
	if uncachedPrefillTokens < 1 {
		uncachedPrefillTokens = 1
	}

	// Derive per-role effective compute and bandwidth pools.
	var prefillGPUs, decodeGPUs, totalGPUs int
	var prefillTP, decodeTP float64
	if preset == PresetDisaggregated && roles.Prefill != nil && roles.Decode != nil {
		pReplicas := maxInt(roles.Prefill.Replicas, 1)
		dReplicas := maxInt(roles.Decode.Replicas, 1)
		pPer := roleGPUs(roles.Prefill)
		dPer := roleGPUs(roles.Decode)
		prefillGPUs = pReplicas * pPer
		decodeGPUs = dReplicas * dPer
		totalGPUs = prefillGPUs + decodeGPUs
		prefillTP = float64(maxInt(roles.Prefill.TensorParallelSize*maxInt(roles.Prefill.PipelineParallelSize, 1), 1))
		decodeTP = float64(maxInt(roles.Decode.TensorParallelSize*maxInt(roles.Decode.PipelineParallelSize, 1), 1))
	} else {
		w := roles.Worker
		if w == nil {
			w = &RoleConfig{Replicas: 1, TensorParallelSize: 1, PipelineParallelSize: 1, DataParallelSize: 1}
		}
		wPer := roleGPUs(w)
		totalGPUs = maxInt(w.Replicas, 1) * wPer
		prefillGPUs = totalGPUs
		decodeGPUs = totalGPUs
		shard := float64(maxInt(w.TensorParallelSize*maxInt(w.PipelineParallelSize, 1), 1))
		prefillTP = shard
		decodeTP = shard
	}

	// Determine effective concurrency and arrival rate.
	concurrency := float64(DefaultTargetConcurrency)
	hasRate := workload.TargetRequestRate != nil && *workload.TargetRequestRate > 0
	if workload.TargetConcurrency != nil && *workload.TargetConcurrency > 0 {
		concurrency = float64(*workload.TargetConcurrency)
	} else if hasRate {
		concurrency = math.Max(1.0, *workload.TargetRequestRate*3.0)
	}

	weightBytes := paramsB * 1e9 * qp.bytesPerParam
	bytesPerGPU := weightBytes / decodeTP
	if preset == PresetWideEP && roles.Worker != nil {
		wEP := roles.Worker.ExpertParallelSize
		if wEP == 0 {
			wEP = maxInt(roles.Worker.TensorParallelSize, 1) * maxInt(roles.Worker.DataParallelSize, 1)
		}
		if wEP > 1 {
			lowerModel := strings.ToLower(strings.TrimSpace(model))
			expertFrac := 0.85
			if strings.Contains(lowerModel, "deepseek-r1") || strings.Contains(lowerModel, "deepseek-v3") {
				expertFrac = 0.92
			}
			pp := float64(maxInt(roles.Worker.PipelineParallelSize, 1))
			bytesPerGPU = (weightBytes*(1.0-expertFrac))/decodeTP + (weightBytes*expertFrac)/(float64(wEP)*pp)
		}
	}
	weightGiBPerGPU := bytesPerGPU / gibBytes
	warnings := make([]string, 0)
	if weightGiBPerGPU > sku.memoryGiB*0.85 {
		warnings = append(warnings, fmt.Sprintf("model weights (%.1f GiB/GPU) leave tight VRAM headroom on %s (%.0f GiB)", weightGiBPerGPU, sku.name, sku.memoryGiB))
	}

	// Prefill time (compute-bound): FLOPs ~ 2 * params * uncachedPrefillTokens.
	prefillFLOPs := 2.0 * paramsB * 1e9 * uncachedPrefillTokens
	effectivePrefillFLOPs := sku.computeTFLOPS * 1e12 * qp.computeMult * ep.computeEff * float64(prefillGPUs)
	// Account for mild tensor-parallel comm overhead and queue pressure.
	tpCommPenalty := 1.0 + 0.04*math.Log2(math.Max(prefillTP, 1.0))
	queueFactor := 1.0 + (concurrency/math.Max(float64(prefillGPUs)*8.0, 1.0))*0.45
	if preset == PresetDisaggregated {
		queueFactor = 1.0 + (concurrency/math.Max(float64(prefillGPUs)*12.0, 1.0))*0.30
	}
	basePrefillSec := (prefillFLOPs / math.Max(effectivePrefillFLOPs, 1.0)) * tpCommPenalty * queueFactor
	kvTransferMs := 0.0
	if preset == PresetDisaggregated {
		// Disaggregated KV-cache transfer scales mildly with prompt size and TP fanout.
		kvTransferMs = 4.5 + (effectiveInput/1024.0)*2.2
	}
	ttftMs := math.Max(6.0, basePrefillSec*1000.0+kvTransferMs)
	if offloadActive {
		// CPU->GPU prefetch overhead on cold/offloaded chunks.
		ttftMs += 2.5 + 0.002*effectiveInput*cachedRatio
	}

	// Decode TPOT (memory-bandwidth-bound): reading weights once per step across batched sequences.
	effectiveBW := sku.memBWGBps * 1e9 * qp.bwMult * ep.bwEff * float64(decodeGPUs)
	batchSize := math.Max(1.0, concurrency/math.Max(float64(decodeGPUs)/decodeTP, 1.0))
	decodeStepBytes := weightBytes * (1.0 + 0.06*math.Log2(batchSize))
	decodeInterference := 1.12
	if preset == PresetDisaggregated {
		// Disaggregated decode avoids prefill chunk stalls.
		decodeInterference = 0.96
	}
	tpotMs := math.Max(2.5, (decodeStepBytes/math.Max(effectiveBW, 1.0))*1000.0*decodeInterference*(1.0+0.03*math.Log2(math.Max(decodeTP, 1.0))))
	// Keep TPOT and ITL closely correlated with slight jitter headroom in ITL.
	itlMs := tpotMs * 1.04

	decodeSteps := math.Max(1.0, float64(outputTokens-1))
	e2eMs := ttftMs + tpotMs*decodeSteps

	// Throughput derived consistently from request service time and concurrency.
	requestRateRps := concurrency / (e2eMs / 1000.0)
	if hasRate && *workload.TargetRequestRate < requestRateRps {
		requestRateRps = *workload.TargetRequestRate
	}
	throughputTokPerSec := requestRateRps * float64(outputTokens)

	// Token accounting over deterministic 60s simulated window.
	completed := int(math.Max(1, math.Round(requestRateRps*defaultStubSimulatedWindow)))
	totalIn := int64(completed) * int64(inputTokens)
	totalOut := int64(completed) * int64(outputTokens)
	cachedTokens := int64(math.Round(float64(totalIn) * cachedRatio))
	var offloadedTokens int64
	if offloadActive {
		offloadedTokens = int64(math.Round(float64(cachedTokens) * 0.60))
	}

	metrics := PredictedMetrics{
		TTFTMs:                 round2(ttftMs),
		TPOTMs:                 round2(tpotMs),
		ITLMs:                  round2(itlMs),
		E2EMs:                  round2(e2eMs),
		ThroughputTokensPerSec: round2(throughputTokPerSec),
		RequestRateRps:         round2(requestRateRps),
		PrefixCacheReusedRatio: round4(cachedRatio),
		RequestAccounting: RequestAccounting{
			CompletedRequests: completed,
			TotalInputTokens:  totalIn,
			TotalOutputTokens: totalOut,
			CachedInputTokens: cachedTokens,
			OffloadedTokens:   offloadedTokens,
			SimulatedWindowS:  defaultStubSimulatedWindow,
		},
	}
	return metrics, totalGPUs, warnings
}

func evaluateSLA(m PredictedMetrics, sla *SLAConfig) bool {
	if sla == nil {
		return true
	}
	if sla.TTFTTargetMs != nil && m.TTFTMs > *sla.TTFTTargetMs {
		return false
	}
	if sla.TPOTTargetMs != nil && m.TPOTMs > *sla.TPOTTargetMs {
		return false
	}
	if sla.ITLTargetMs != nil && m.ITLMs > *sla.ITLTargetMs {
		return false
	}
	if sla.E2ETargetMs != nil && m.E2EMs > *sla.E2ETargetMs {
		return false
	}
	return true
}

func estimateFeasibleCapacity(
	model string,
	paramsB float64,
	gpuSku string,
	gpuMemoryGiB float64,
	preset string,
	engine string,
	quant string,
	roles DeploymentRoles,
	baseWorkload WorkloadConfig,
	offload *OffloadConfig,
	sla *SLAConfig,
	objective string,
) FeasibleCapacity {
	bestConc := 1
	var bestMetrics PredictedMetrics
	limiting := "none"

	levels := []int{1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128}
	foundPassing := false
	for _, conc := range levels {
		c := conc
		wl := baseWorkload
		wl.TargetConcurrency = &c
		wl.TargetRequestRate = nil
		m, _, _ := simulateTopology(model, paramsB, gpuSku, gpuMemoryGiB, preset, engine, quant, roles, wl, offload)
		if evaluateSLA(m, sla) {
			bestConc = conc
			bestMetrics = m
			foundPassing = true
			continue
		}
		limiting = firstViolatedSLA(m, sla)
		break
	}
	if !foundPassing {
		c := 1
		wl := baseWorkload
		wl.TargetConcurrency = &c
		wl.TargetRequestRate = nil
		bestMetrics, _, _ = simulateTopology(model, paramsB, gpuSku, gpuMemoryGiB, preset, engine, quant, roles, wl, offload)
		limiting = firstViolatedSLA(bestMetrics, sla)
	}
	if sla == nil && objective == ObjectiveFindCapacity {
		limiting = "compute_saturation"
	}
	return FeasibleCapacity{
		MaxConcurrency:            bestConc,
		MaxRequestRateRps:         bestMetrics.RequestRateRps,
		MaxThroughputTokensPerSec: bestMetrics.ThroughputTokensPerSec,
		LimitingMetric:            limiting,
	}
}

func firstViolatedSLA(m PredictedMetrics, sla *SLAConfig) string {
	if sla == nil {
		return "none"
	}
	if sla.TTFTTargetMs != nil && m.TTFTMs > *sla.TTFTTargetMs {
		return "ttftMs"
	}
	if sla.TPOTTargetMs != nil && m.TPOTMs > *sla.TPOTTargetMs {
		return "tpotMs"
	}
	if sla.ITLTargetMs != nil && m.ITLMs > *sla.ITLTargetMs {
		return "itlMs"
	}
	if sla.E2ETargetMs != nil && m.E2EMs > *sla.E2ETargetMs {
		return "e2eMs"
	}
	return "none"
}

func buildCandidateTopologies(
	preset string,
	paramsB float64,
	quant string,
	gpuMemGiB float64,
	maxTotalGPUs int,
	gpusPerNode int,
	space *SearchSpaceConfig,
) []DeploymentRoles {
	qp := quantProfiles[quant]
	minTP := minimumFitTP(paramsB, qp.bytesPerParam, gpuMemGiB)

	var workerBounds, prefillBounds, decodeBounds *RoleSearchBounds
	if space != nil {
		workerBounds = space.Worker
		prefillBounds = space.Prefill
		decodeBounds = space.Decode
	}

	tpChoices := filterBounds([]int{1, 2, 4, 8}, func(v int) bool { return v >= minTP && v <= gpusPerNode })
	replicaChoices := []int{1, 2, 4}

	out := make([]DeploymentRoles, 0, 8)
	if preset == PresetDisaggregated {
		pTPs := applyIntBounds(tpChoices, fieldBounds(prefillBounds, func(b *RoleSearchBounds) IntBounds { return b.TensorParallelSize }))
		dTPs := applyIntBounds(tpChoices, fieldBounds(decodeBounds, func(b *RoleSearchBounds) IntBounds { return b.TensorParallelSize }))
		pReps := applyIntBounds(replicaChoices, fieldBounds(prefillBounds, func(b *RoleSearchBounds) IntBounds { return b.Replicas }))
		dReps := applyIntBounds(replicaChoices, fieldBounds(decodeBounds, func(b *RoleSearchBounds) IntBounds { return b.Replicas }))
		pPP := defaultMinOne(fieldBounds(prefillBounds, func(b *RoleSearchBounds) IntBounds { return b.PipelineParallelSize }).Min)
		dPP := defaultMinOne(fieldBounds(decodeBounds, func(b *RoleSearchBounds) IntBounds { return b.PipelineParallelSize }).Min)
		pDP := defaultMinOne(fieldBounds(prefillBounds, func(b *RoleSearchBounds) IntBounds { return b.DataParallelSize }).Min)
		dDP := defaultMinOne(fieldBounds(decodeBounds, func(b *RoleSearchBounds) IntBounds { return b.DataParallelSize }).Min)
		pEP := fieldBounds(prefillBounds, func(b *RoleSearchBounds) IntBounds { return b.ExpertParallelSize }).Min
		dEP := fieldBounds(decodeBounds, func(b *RoleSearchBounds) IntBounds { return b.ExpertParallelSize }).Min

		for _, pTP := range pTPs {
			for _, dTP := range dTPs {
				for _, pR := range pReps {
					for _, dR := range dReps {
						pRole := &RoleConfig{Replicas: pR, TensorParallelSize: pTP, PipelineParallelSize: pPP, DataParallelSize: pDP, ExpertParallelSize: pEP}
						dRole := &RoleConfig{Replicas: dR, TensorParallelSize: dTP, PipelineParallelSize: dPP, DataParallelSize: dDP, ExpertParallelSize: dEP}
						total := pR*roleGPUs(pRole) + dR*roleGPUs(dRole)
						if total > maxTotalGPUs {
							continue
						}
						out = append(out, DeploymentRoles{Prefill: pRole, Decode: dRole})
					}
				}
			}
		}
		return out
	}

	wTPs := applyIntBounds(tpChoices, fieldBounds(workerBounds, func(b *RoleSearchBounds) IntBounds { return b.TensorParallelSize }))
	wReps := applyIntBounds(replicaChoices, fieldBounds(workerBounds, func(b *RoleSearchBounds) IntBounds { return b.Replicas }))
	wPP := defaultMinOne(fieldBounds(workerBounds, func(b *RoleSearchBounds) IntBounds { return b.PipelineParallelSize }).Min)
	wDP := defaultMinOne(fieldBounds(workerBounds, func(b *RoleSearchBounds) IntBounds { return b.DataParallelSize }).Min)
	wEP := fieldBounds(workerBounds, func(b *RoleSearchBounds) IntBounds { return b.ExpertParallelSize }).Min

	for _, tp := range wTPs {
		for _, rep := range wReps {
			wRole := &RoleConfig{Replicas: rep, TensorParallelSize: tp, PipelineParallelSize: wPP, DataParallelSize: wDP, ExpertParallelSize: wEP}
			total := rep * roleGPUs(wRole)
			if total > maxTotalGPUs {
				continue
			}
			out = append(out, DeploymentRoles{Worker: wRole})
		}
	}
	return out
}

func computeCandidateScores(candidates []RecommendationCandidate, strategy, objective string) {
	if len(candidates) == 0 {
		return
	}
	effectiveThroughput := func(c RecommendationCandidate) float64 {
		if objective == ObjectiveFindCapacity && c.FeasibleCapacity.MaxThroughputTokensPerSec > 0 {
			return c.FeasibleCapacity.MaxThroughputTokensPerSec
		}
		return c.PredictedMetrics.ThroughputTokensPerSec
	}

	minTPG, maxTPG := math.Inf(1), math.Inf(-1)
	minThr, maxThr := math.Inf(1), math.Inf(-1)
	minE2E, maxE2E := math.Inf(1), math.Inf(-1)
	distinctGPUs := make(map[int]struct{}, len(candidates))
	isFrontier := make([]bool, len(candidates))

	for _, c := range candidates {
		thr := effectiveThroughput(c)
		tpg := thr / math.Max(float64(c.TotalGPUs), 1.0)
		if tpg < minTPG {
			minTPG = tpg
		}
		if tpg > maxTPG {
			maxTPG = tpg
		}
		if thr < minThr {
			minThr = thr
		}
		if thr > maxThr {
			maxThr = thr
		}
		e2e := math.Max(c.PredictedMetrics.E2EMs, 0.001)
		if e2e < minE2E {
			minE2E = e2e
		}
		if e2e > maxE2E {
			maxE2E = e2e
		}
		distinctGPUs[c.TotalGPUs] = struct{}{}
	}

	gpuLevels := make([]int, 0, len(distinctGPUs))
	for g := range distinctGPUs {
		gpuLevels = append(gpuLevels, g)
	}
	sort.Ints(gpuLevels)
	gpuNorm := make(map[int]float64, len(gpuLevels))
	if len(gpuLevels) == 1 {
		gpuNorm[gpuLevels[0]] = 1.0
	} else {
		denom := float64(len(gpuLevels) - 1)
		for idx, g := range gpuLevels {
			gpuNorm[g] = 1.0 - float64(idx)/denom
		}
	}

	for i := range candidates {
		dominated := false
		for j := range candidates {
			if i != j && dominates(candidates[j], candidates[i]) {
				dominated = true
				break
			}
		}
		isFrontier[i] = !dominated
	}

	for i := range candidates {
		c := candidates[i]
		thr := effectiveThroughput(c)
		tpg := thr / math.Max(float64(c.TotalGPUs), 1.0)
		e2e := math.Max(c.PredictedMetrics.E2EMs, 0.001)

		tpgNorm := 1.0
		if maxTPG > minTPG {
			tpgNorm = (tpg - minTPG) / (maxTPG - minTPG)
		}
		thrNorm := 1.0
		if maxThr > minThr {
			thrNorm = (thr - minThr) / (maxThr - minThr)
		}
		latNorm := 1.0
		if maxE2E > minE2E {
			latNorm = minE2E / e2e
		}
		gNorm := gpuNorm[c.TotalGPUs]

		var raw float64
		switch strategy {
		case StrategyMinGPUs:
			raw = gNorm
		case StrategyThroughputPerGPU:
			raw = tpgNorm
		case StrategyThroughput:
			raw = thrNorm
		case StrategyE2ELatency:
			raw = latNorm
		default: // StrategyPareto
			frontierBonus := 0.0
			if isFrontier[i] {
				frontierBonus = 0.25
			}
			raw = frontierBonus + 0.40*tpgNorm + 0.20*latNorm + 0.15*gNorm
		}
		if raw < 0 {
			raw = 0
		}
		if raw > 1 {
			raw = 1
		}
		if c.SLAMet {
			candidates[i].Score = round2(50.0 + 50.0*raw)
		} else {
			candidates[i].Score = round2(45.0 * raw)
		}
		candidates[i].ScoreSource = ScoreSourceAISimulate
	}
}

func round1Tenths(v float64) int64 {
	return int64(math.Round(v * 10.0))
}

func candidateLess(a, b RecommendationCandidate) bool {
	if a.SLAMet != b.SLAMet {
		return a.SLAMet
	}
	aScore1, bScore1 := round1Tenths(a.Score), round1Tenths(b.Score)
	if aScore1 != bScore1 {
		return aScore1 > bScore1
	}
	if len(a.EstablishedOptimizations) != len(b.EstablishedOptimizations) {
		return len(a.EstablishedOptimizations) > len(b.EstablishedOptimizations)
	}
	if a.TotalGPUs != b.TotalGPUs {
		return a.TotalGPUs < b.TotalGPUs
	}
	if a.PredictedMetrics.ThroughputTokensPerSec != b.PredictedMetrics.ThroughputTokensPerSec {
		return a.PredictedMetrics.ThroughputTokensPerSec > b.PredictedMetrics.ThroughputTokensPerSec
	}
	if a.PredictedMetrics.E2EMs != b.PredictedMetrics.E2EMs {
		return a.PredictedMetrics.E2EMs < b.PredictedMetrics.E2EMs
	}
	return candidateSortTie(a, b)
}

func offloadEnabled(c RecommendationCandidate) bool {
	return c.Offload != nil && c.Offload.Enabled
}

func finalizeCandidates(candidates []RecommendationCandidate, strategy, _ string, maxCandidates int, jointSearch bool) []RecommendationCandidate {
	if len(candidates) == 0 {
		return []RecommendationCandidate{}
	}
	sorted := make([]RecommendationCandidate, len(candidates))
	copy(sorted, candidates)
	sort.Slice(sorted, func(i, j int) bool {
		return candidateLess(sorted[i], sorted[j])
	})

	if maxCandidates > 0 && len(sorted) > maxCandidates {
		if strategy == StrategyPareto && maxCandidates >= 2 {
			selected := make([]RecommendationCandidate, maxCandidates)
			copy(selected, sorted[:maxCandidates])

			desiredPresets := make([]string, 0, 3)
			presetSeen := make(map[string]struct{}, 3)
			hasAnyOffload := false
			for _, c := range sorted {
				if _, ok := presetSeen[c.Preset]; !ok {
					presetSeen[c.Preset] = struct{}{}
					desiredPresets = append(desiredPresets, c.Preset)
				}
				if jointSearch && offloadEnabled(c) {
					hasAnyOffload = true
				}
			}
			sort.Strings(desiredPresets)

			countPreset := func(p string) int {
				n := 0
				for _, c := range selected {
					if c.Preset == p {
						n++
					}
				}
				return n
			}
			countOffload := func() int {
				n := 0
				for _, c := range selected {
					if offloadEnabled(c) {
						n++
					}
				}
				return n
			}

			canReplace := func(idx int, keepOffload bool) bool {
				victim := selected[idx]
				if countPreset(victim.Preset) <= 1 {
					return false
				}
				if keepOffload && offloadEnabled(victim) && countOffload() <= 1 {
					return false
				}
				return true
			}

			for _, preset := range desiredPresets {
				if countPreset(preset) > 0 {
					continue
				}
				replIdx := -1
				for i := maxCandidates; i < len(sorted); i++ {
					if sorted[i].Preset == preset {
						replIdx = i
						break
					}
				}
				if replIdx < 0 {
					continue
				}
				for slot := maxCandidates - 1; slot >= 1; slot-- {
					if canReplace(slot, hasAnyOffload) {
						selected[slot] = sorted[replIdx]
						break
					}
				}
			}
			if hasAnyOffload && countOffload() == 0 {
				replIdx := -1
				for i := maxCandidates; i < len(sorted); i++ {
					if offloadEnabled(sorted[i]) {
						replIdx = i
						break
					}
				}
				if replIdx >= 0 {
					for slot := maxCandidates - 1; slot >= 1; slot-- {
						if canReplace(slot, false) {
							selected[slot] = sorted[replIdx]
							break
						}
					}
				}
			}

			sort.Slice(selected, func(i, j int) bool {
				return candidateLess(selected[i], selected[j])
			})
			sorted = selected
		} else {
			sorted = sorted[:maxCandidates]
		}
	}

	best := sorted[0]
	for i := range sorted {
		sorted[i].Rank = i + 1
		sorted[i].ScoreSource = ScoreSourceAISimulate
		if i == 0 {
			sorted[i].SelectionReason = buildSelectionReason(sorted, strategy)
			sorted[i].AlternativeReason = ""
		} else {
			sorted[i].SelectionReason = ""
			sorted[i].AlternativeReason = buildAlternativeReason(sorted[i], best, strategy)
		}
	}
	return sorted
}

func buildSelectionReason(ranked []RecommendationCandidate, strategy string) string {
	best := ranked[0]
	base := fmt.Sprintf("top %s candidate (score %.1f, %d GPU(s), %s/%s, %.1f tok/s, %.1f ms E2E)",
		strategy, best.Score, best.TotalGPUs, best.Preset, best.Engine,
		best.PredictedMetrics.ThroughputTokensPerSec, best.PredictedMetrics.E2EMs)
	if len(ranked) > 1 && best.SLAMet == ranked[1].SLAMet && round1Tenths(best.Score) == round1Tenths(ranked[1].Score) {
		second := ranked[1]
		switch {
		case len(best.EstablishedOptimizations) != len(second.EstablishedOptimizations):
			return fmt.Sprintf("%s; 1-decimal tie-break at %.1f favored %d vs %d established optimization(s)",
				base, best.Score, len(best.EstablishedOptimizations), len(second.EstablishedOptimizations))
		case best.TotalGPUs != second.TotalGPUs:
			return fmt.Sprintf("%s; 1-decimal tie-break at %.1f favored fewer GPUs (%d vs %d)",
				base, best.Score, best.TotalGPUs, second.TotalGPUs)
		case best.PredictedMetrics.ThroughputTokensPerSec != second.PredictedMetrics.ThroughputTokensPerSec:
			return fmt.Sprintf("%s; 1-decimal tie-break at %.1f favored higher throughput (%.1f vs %.1f tok/s)",
				base, best.Score, best.PredictedMetrics.ThroughputTokensPerSec, second.PredictedMetrics.ThroughputTokensPerSec)
		case best.PredictedMetrics.E2EMs != second.PredictedMetrics.E2EMs:
			return fmt.Sprintf("%s; 1-decimal tie-break at %.1f favored lower E2E latency (%.1f vs %.1f ms)",
				base, best.Score, best.PredictedMetrics.E2EMs, second.PredictedMetrics.E2EMs)
		default:
			return fmt.Sprintf("%s; 1-decimal tie-break at %.1f resolved by deterministic preset/engine ordering",
				base, best.Score)
		}
	}
	return base
}

func buildAlternativeReason(cand, best RecommendationCandidate, strategy string) string {
	if best.SLAMet && !cand.SLAMet {
		return fmt.Sprintf("does not meet SLA targets satisfied by rank #1 (%s/%s)", best.Preset, best.Engine)
	}
	if round1Tenths(cand.Score) == round1Tenths(best.Score) {
		switch {
		case len(cand.EstablishedOptimizations) < len(best.EstablishedOptimizations):
			return fmt.Sprintf("tied at 1-decimal score %.1f with rank #1 but has fewer established optimizations (%d vs %d)",
				cand.Score, len(cand.EstablishedOptimizations), len(best.EstablishedOptimizations))
		case cand.TotalGPUs > best.TotalGPUs:
			return fmt.Sprintf("tied at 1-decimal score %.1f with rank #1 but requires more GPUs (%d vs %d)",
				cand.Score, cand.TotalGPUs, best.TotalGPUs)
		case cand.PredictedMetrics.ThroughputTokensPerSec < best.PredictedMetrics.ThroughputTokensPerSec:
			return fmt.Sprintf("tied at 1-decimal score %.1f with rank #1 but lower throughput (%.1f vs %.1f tok/s)",
				cand.Score, cand.PredictedMetrics.ThroughputTokensPerSec, best.PredictedMetrics.ThroughputTokensPerSec)
		case cand.PredictedMetrics.E2EMs > best.PredictedMetrics.E2EMs:
			return fmt.Sprintf("tied at 1-decimal score %.1f with rank #1 but higher E2E latency (%.1f vs %.1f ms)",
				cand.Score, cand.PredictedMetrics.E2EMs, best.PredictedMetrics.E2EMs)
		default:
			return fmt.Sprintf("tied at 1-decimal score %.1f with rank #1; ordered after %s/%s by deterministic tie-breaker",
				cand.Score, best.Preset, best.Engine)
		}
	}
	return fmt.Sprintf("lower %s score (%.1f vs %.1f); %d GPU(s), %.1f tok/s, %.1f ms E2E",
		strategy, cand.Score, best.Score, cand.TotalGPUs, cand.PredictedMetrics.ThroughputTokensPerSec, cand.PredictedMetrics.E2EMs)
}

func dominates(a, b RecommendationCandidate) bool {
	if a.SLAMet != b.SLAMet {
		return a.SLAMet && !b.SLAMet
	}
	noWorse := a.TotalGPUs <= b.TotalGPUs &&
		a.PredictedMetrics.ThroughputTokensPerSec >= b.PredictedMetrics.ThroughputTokensPerSec &&
		a.PredictedMetrics.E2EMs <= b.PredictedMetrics.E2EMs
	strictlyBetter := a.TotalGPUs < b.TotalGPUs ||
		a.PredictedMetrics.ThroughputTokensPerSec > b.PredictedMetrics.ThroughputTokensPerSec ||
		a.PredictedMetrics.E2EMs < b.PredictedMetrics.E2EMs
	return noWorse && strictlyBetter
}

func candidateSortTie(a, b RecommendationCandidate) bool {
	if a.Preset != b.Preset {
		return a.Preset < b.Preset
	}
	if a.Engine != b.Engine {
		return a.Engine < b.Engine
	}
	if a.Quantization != b.Quantization {
		return a.Quantization < b.Quantization
	}
	aOff := offloadEnabled(a)
	bOff := offloadEnabled(b)
	if aOff != bOff {
		return aOff
	}
	return candidateKey(a.Preset, a.Engine, a.Quantization, a.Roles, a.Offload) <
		candidateKey(b.Preset, b.Engine, b.Quantization, b.Roles, b.Offload)
}

func buildOffloadVariants(req RecommendRequest, engine string) []*OffloadConfig {
	if req.Offload != nil && req.Offload.Enabled {
		if req.JointSearch && engine == EngineVLLM {
			return []*OffloadConfig{nil, cloneOffload(req.Offload)}
		}
		return []*OffloadConfig{cloneOffload(req.Offload)}
	}
	if req.Offload != nil && !req.Offload.Enabled {
		return []*OffloadConfig{cloneOffload(req.Offload)}
	}
	if req.JointSearch && engine == EngineVLLM {
		return []*OffloadConfig{
			nil,
			{Enabled: true, CPUKVCacheGiB: DefaultJointOffloadGiB, PrefixCachingEnabled: true},
		}
	}
	return []*OffloadConfig{nil}
}

func candidatePresets(req RecommendRequest) []string {
	if req.SearchSpace != nil && len(req.SearchSpace.Presets) > 0 {
		return req.SearchSpace.Presets
	}
	if req.JointSearch {
		return []string{PresetAggregated, PresetKVRouter, PresetDisaggregated}
	}
	if req.Preset != "" {
		return []string{req.Preset}
	}
	return []string{PresetAggregated, PresetDisaggregated}
}

func candidateEngines(req RecommendRequest) []string {
	if req.SearchSpace != nil && len(req.SearchSpace.Engines) > 0 {
		return req.SearchSpace.Engines
	}
	if req.Engine != "" {
		return []string{req.Engine}
	}
	return []string{EngineVLLM}
}

func candidateQuantizations(req RecommendRequest) []string {
	if req.SearchSpace != nil && len(req.SearchSpace.Quantizations) > 0 {
		return req.SearchSpace.Quantizations
	}
	if req.Quantization != "" {
		return []string{req.Quantization}
	}
	return []string{"bf16"}
}

func candidateKey(preset, engine, quant string, roles DeploymentRoles, offload *OffloadConfig) string {
	var b strings.Builder
	b.WriteString(preset)
	b.WriteByte('|')
	b.WriteString(engine)
	b.WriteByte('|')
	b.WriteString(quant)
	if offload != nil && offload.Enabled {
		fmt.Fprintf(&b, "|offload:on:%.1f", offload.CPUKVCacheGiB)
	} else {
		b.WriteString("|offload:off")
	}
	if roles.Worker != nil {
		fmt.Fprintf(&b, "|w:%d:%d:%d:%d:%d", roles.Worker.Replicas, roles.Worker.TensorParallelSize, roles.Worker.PipelineParallelSize, roles.Worker.DataParallelSize, roles.Worker.ExpertParallelSize)
	}
	if roles.Prefill != nil {
		fmt.Fprintf(&b, "|p:%d:%d:%d:%d:%d", roles.Prefill.Replicas, roles.Prefill.TensorParallelSize, roles.Prefill.PipelineParallelSize, roles.Prefill.DataParallelSize, roles.Prefill.ExpertParallelSize)
	}
	if roles.Decode != nil {
		fmt.Fprintf(&b, "|d:%d:%d:%d:%d:%d", roles.Decode.Replicas, roles.Decode.TensorParallelSize, roles.Decode.PipelineParallelSize, roles.Decode.DataParallelSize, roles.Decode.ExpertParallelSize)
	}
	return b.String()
}

func minimumFitTP(paramsB, bytesPerParam, gpuMemGiB float64) int {
	weightGiB := (paramsB * 1e9 * bytesPerParam) / gibBytes
	usable := gpuMemGiB * 0.85
	for _, tp := range []int{1, 2, 4, 8} {
		if weightGiB/float64(tp) <= usable {
			return tp
		}
	}
	return 8
}

func resolveSKUProfile(raw string, explicitMemGiB float64) skuProfile {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		trimmed = defaultGPUSku
	}
	lower := strings.ToLower(trimmed)
	prof := skuProfile{name: trimmed, memoryGiB: 80.0, computeTFLOPS: 989.0, memBWGBps: 3350.0}
	switch {
	case strings.Contains(lower, "b200"):
		prof = skuProfile{name: trimmed, memoryGiB: 192.0, computeTFLOPS: 2250.0, memBWGBps: 8000.0}
	case strings.Contains(lower, "h200"):
		prof = skuProfile{name: trimmed, memoryGiB: 141.0, computeTFLOPS: 989.0, memBWGBps: 4800.0}
	case strings.Contains(lower, "h100"):
		prof = skuProfile{name: trimmed, memoryGiB: 80.0, computeTFLOPS: 989.0, memBWGBps: 3350.0}
	case strings.Contains(lower, "a100"):
		prof = skuProfile{name: trimmed, memoryGiB: 80.0, computeTFLOPS: 312.0, memBWGBps: 2039.0}
	case strings.Contains(lower, "l40"):
		prof = skuProfile{name: trimmed, memoryGiB: 48.0, computeTFLOPS: 362.0, memBWGBps: 864.0}
	case strings.Contains(lower, "l4"):
		prof = skuProfile{name: trimmed, memoryGiB: 24.0, computeTFLOPS: 121.0, memBWGBps: 300.0}
	default:
		if matches := stubSKUMemoryPattern.FindStringSubmatch(trimmed); len(matches) == 2 {
			if val, err := strconv.ParseFloat(matches[1], 64); err == nil && val > 0 {
				prof.memoryGiB = val
			}
		}
	}
	if explicitMemGiB > 0 {
		prof.memoryGiB = explicitMemGiB
	}
	return prof
}

func inferModelParamsBillions(model string) float64 {
	m := strings.TrimSpace(model)
	if m == "" {
		return defaultStubModelParamsB
	}
	lower := strings.ToLower(m)
	if matches := stubMoEParamsPattern.FindStringSubmatch(lower); len(matches) == 3 {
		experts, err1 := strconv.ParseFloat(matches[1], 64)
		perExpert, err2 := strconv.ParseFloat(matches[2], 64)
		if err1 == nil && err2 == nil && experts > 0 && perExpert > 0 {
			if experts == 8 && perExpert == 7 {
				return 47.0
			}
			if experts == 8 && perExpert == 22 {
				return 141.0
			}
			return round2(experts * perExpert * 0.84)
		}
	}
	if matches := stubStandardParamsPattern.FindStringSubmatch(m); len(matches) == 2 {
		if val, err := strconv.ParseFloat(matches[1], 64); err == nil && val > 0 {
			return val
		}
	}
	if strings.Contains(lower, "deepseek-r1") || strings.Contains(lower, "deepseek-v3") {
		return 671.0
	}
	return defaultStubModelParamsB
}

func fieldBounds(b *RoleSearchBounds, pick func(*RoleSearchBounds) IntBounds) IntBounds {
	if b == nil {
		return IntBounds{}
	}
	return pick(b)
}

func applyIntBounds(defaults []int, bounds IntBounds) []int {
	if bounds.Min == 0 && bounds.Max == 0 {
		return defaults
	}
	out := make([]int, 0, len(defaults)+2)
	for _, v := range defaults {
		if bounds.Min > 0 && v < bounds.Min {
			continue
		}
		if bounds.Max > 0 && v > bounds.Max {
			continue
		}
		out = append(out, v)
	}
	if len(out) == 0 {
		v := bounds.Min
		if v <= 0 {
			v = bounds.Max
		}
		if v > 0 {
			out = append(out, v)
		}
	}
	return out
}

func filterBounds(values []int, keep func(int) bool) []int {
	out := make([]int, 0, len(values))
	for _, v := range values {
		if keep(v) {
			out = append(out, v)
		}
	}
	if len(out) == 0 {
		out = append(out, values[len(values)-1])
	}
	return out
}

func roleGPUs(r *RoleConfig) int {
	if r == nil {
		return 1
	}
	return maxInt(r.TensorParallelSize, 1) * maxInt(r.PipelineParallelSize, 1) * maxInt(r.DataParallelSize, 1)
}

func defaultMinOne(v int) int {
	if v < 1 {
		return 1
	}
	return v
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}
