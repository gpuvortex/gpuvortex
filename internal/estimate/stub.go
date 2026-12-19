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

// StubOptions configures deterministic delay, hook, and start notification callbacks for testing.
type StubOptions struct {
	Delay   time.Duration
	Hook    func(ctx context.Context, kind string) error
	Started chan<- string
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
	if err := ctx.Err(); err != nil {
		return err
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
	supportedTopologies := []string{PresetAggregated, PresetDisaggregated, PresetKVRouter}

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
	if preset != "" && preset != PresetAggregated && preset != PresetDisaggregated && preset != PresetKVRouter {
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
	maxTotalGPUs := 16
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

	candidates := make([]RecommendationCandidate, 0, 16)
	warnings := make([]string, 0)
	seen := make(map[string]struct{})

	for _, preset := range presets {
		for _, engine := range engines {
			ep := engineProfiles[engine]
			engineVersion := firstNonEmpty(strings.TrimSpace(req.EngineVersion), ep.defaultVersion)
			for _, quant := range quants {
				if err := ctx.Err(); err != nil {
					return RecommendResponse{}, err
				}
				topologies := buildCandidateTopologies(preset, paramsB, quant, sku.memoryGiB, maxTotalGPUs, gpusPerNode, req.SearchSpace)
				for _, roles := range topologies {
					if err := ctx.Err(); err != nil {
						return RecommendResponse{}, err
					}
					key := candidateKey(preset, engine, quant, roles)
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
						req.Offload,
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
						req.Offload,
						req.SLA,
						objective,
					)

					notes := make([]string, 0, len(evalWarnings)+2)
					if preset == PresetDisaggregated {
						notes = append(notes, "disaggregated prefill/decode pool isolates TTFT and decode TPOT")
					} else if preset == PresetKVRouter {
						notes = append(notes, "KV-aware routing improves shared prefix cache hit rate")
					} else {
						notes = append(notes, "aggregated worker pool minimizes inter-role KV transfer overhead")
					}
					if req.Offload != nil && req.Offload.Enabled {
						notes = append(notes, fmt.Sprintf("CPU KV-cache offload enabled (%.1f GiB)", req.Offload.CPUKVCacheGiB))
					}
					notes = append(notes, evalWarnings...)

					candidates = append(candidates, RecommendationCandidate{
						Preset:           preset,
						Engine:           engine,
						EngineVersion:    engineVersion,
						Quantization:     quant,
						Roles:            roles,
						TotalGPUs:        totalGPUs,
						PredictedMetrics: metrics,
						SLAMet:           slaMet,
						FeasibleCapacity: capEst,
						Notes:            notes,
					})
				}
			}
		}
	}

	if len(candidates) == 0 {
		warnings = append(warnings, "no candidate configurations fit within the requested search space and VRAM headroom")
	} else {
		candidates = rankCandidates(candidates, strategy, objective, maxCandidates)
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
		req.Workload.InputTokens = 512
	}
	if req.Workload.OutputTokens == 0 {
		req.Workload.OutputTokens = 128
	}
	if req.Workload.TargetConcurrency == nil && req.Workload.TargetRequestRate == nil {
		c := 16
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
			req.Roles = &DeploymentRoles{
				Worker: &RoleConfig{Replicas: replicas, TensorParallelSize: tp, PipelineParallelSize: 1, DataParallelSize: 1},
			}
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
		inputTokens = 512
	}
	outputTokens := workload.OutputTokens
	if outputTokens <= 0 {
		outputTokens = 128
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
	concurrency := 16.0
	hasRate := workload.TargetRequestRate != nil && *workload.TargetRequestRate > 0
	if workload.TargetConcurrency != nil && *workload.TargetConcurrency > 0 {
		concurrency = float64(*workload.TargetConcurrency)
	} else if hasRate {
		concurrency = math.Max(1.0, *workload.TargetRequestRate*3.0)
	}

	weightBytes := paramsB * 1e9 * qp.bytesPerParam
	bytesPerGPU := weightBytes / decodeTP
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

func rankCandidates(candidates []RecommendationCandidate, strategy, objective string, maxCandidates int) []RecommendationCandidate {
	if strategy == StrategyMinGPUs {
		sort.Slice(candidates, func(i, j int) bool {
			a, b := candidates[i], candidates[j]
			if a.SLAMet != b.SLAMet {
				return a.SLAMet
			}
			if a.TotalGPUs != b.TotalGPUs {
				return a.TotalGPUs < b.TotalGPUs
			}
			if objective == ObjectiveFindCapacity && a.FeasibleCapacity.MaxThroughputTokensPerSec != b.FeasibleCapacity.MaxThroughputTokensPerSec {
				return a.FeasibleCapacity.MaxThroughputTokensPerSec > b.FeasibleCapacity.MaxThroughputTokensPerSec
			}
			if a.PredictedMetrics.ThroughputTokensPerSec != b.PredictedMetrics.ThroughputTokensPerSec {
				return a.PredictedMetrics.ThroughputTokensPerSec > b.PredictedMetrics.ThroughputTokensPerSec
			}
			if a.PredictedMetrics.E2EMs != b.PredictedMetrics.E2EMs {
				return a.PredictedMetrics.E2EMs < b.PredictedMetrics.E2EMs
			}
			return candidateSortTie(a, b)
		})
	} else {
		// Pareto strategy: mark non-dominated candidates on (TotalGPUs asc, Throughput desc, E2E asc).
		isFrontier := make([]bool, len(candidates))
		for i := range candidates {
			dominated := false
			for j := range candidates {
				if i == j {
					continue
				}
				if dominates(candidates[j], candidates[i]) {
					dominated = true
					break
				}
			}
			isFrontier[i] = !dominated
		}
		type scored struct {
			cand     RecommendationCandidate
			frontier bool
		}
		wrapped := make([]scored, len(candidates))
		for i, c := range candidates {
			wrapped[i] = scored{cand: c, frontier: isFrontier[i]}
		}
		sort.Slice(wrapped, func(i, j int) bool {
			a, b := wrapped[i], wrapped[j]
			if a.cand.SLAMet != b.cand.SLAMet {
				return a.cand.SLAMet
			}
			if a.frontier != b.frontier {
				return a.frontier
			}
			if objective == ObjectiveFindCapacity && a.cand.FeasibleCapacity.MaxThroughputTokensPerSec != b.cand.FeasibleCapacity.MaxThroughputTokensPerSec {
				return a.cand.FeasibleCapacity.MaxThroughputTokensPerSec > b.cand.FeasibleCapacity.MaxThroughputTokensPerSec
			}
			aEff := a.cand.PredictedMetrics.ThroughputTokensPerSec / math.Max(float64(a.cand.TotalGPUs), 1.0)
			bEff := b.cand.PredictedMetrics.ThroughputTokensPerSec / math.Max(float64(b.cand.TotalGPUs), 1.0)
			if math.Abs(aEff-bEff) > 0.01 {
				return aEff > bEff
			}
			if a.cand.TotalGPUs != b.cand.TotalGPUs {
				return a.cand.TotalGPUs < b.cand.TotalGPUs
			}
			return candidateSortTie(a.cand, b.cand)
		})
		for i := range wrapped {
			candidates[i] = wrapped[i].cand
		}

		// Ensure both aggregate and disaggregated presets appear when available in top-k.
		if maxCandidates >= 2 && len(candidates) > maxCandidates {
			hasAgg, hasDisagg := false, false
			for i := 0; i < maxCandidates; i++ {
				if candidates[i].Preset == PresetDisaggregated {
					hasDisagg = true
				} else {
					hasAgg = true
				}
			}
			if !hasDisagg {
				for i := maxCandidates; i < len(candidates); i++ {
					if candidates[i].Preset == PresetDisaggregated {
						candidates[maxCandidates-1], candidates[i] = candidates[i], candidates[maxCandidates-1]
						break
					}
				}
			} else if !hasAgg {
				for i := maxCandidates; i < len(candidates); i++ {
					if candidates[i].Preset != PresetDisaggregated {
						candidates[maxCandidates-1], candidates[i] = candidates[i], candidates[maxCandidates-1]
						break
					}
				}
			}
		}
	}

	if len(candidates) > maxCandidates {
		candidates = candidates[:maxCandidates]
	}
	for i := range candidates {
		candidates[i].Rank = i + 1
	}
	return candidates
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
	return a.Quantization < b.Quantization
}

func candidatePresets(req RecommendRequest) []string {
	if req.SearchSpace != nil && len(req.SearchSpace.Presets) > 0 {
		return req.SearchSpace.Presets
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

func candidateKey(preset, engine, quant string, roles DeploymentRoles) string {
	var b strings.Builder
	b.WriteString(preset)
	b.WriteByte('|')
	b.WriteString(engine)
	b.WriteByte('|')
	b.WriteString(quant)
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
