// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package estimate

import "github.com/gpuvortex/gpuvortex/internal/store"

const (
	// RuntimeProfileEngineReplayV1 identifies the AISimulate engine-replay runtime profile contract.
	RuntimeProfileEngineReplayV1 = "aisimulate-engine-replay-v1"

	PresetAggregated    = "dynamo-agg"
	PresetKVRouter      = "dynamo-kv-router"
	PresetDisaggregated = "dynamo-disagg"
	PresetWideEP        = "dynamo-wide-ep"

	EngineVLLM   = "vllm"
	EngineSGLang = "sglang"
	EngineTRTLLM = "trtllm"

	ObjectiveFindConfiguration = "find_configuration"
	ObjectiveFindCapacity      = "find_capacity"

	StrategyPareto           = "pareto"
	StrategyMinGPUs          = "min_gpus"
	StrategyThroughputPerGPU = "throughput_per_gpu"
	StrategyE2ELatency       = "e2e_latency"
	StrategyThroughput       = "throughput"

	ScoreSourceAISimulate = "aisimulate"

	DefaultInputTokens        = 1024
	DefaultOutputTokens       = 128
	DefaultCachedPrefixTokens = 0
	DefaultTargetConcurrency  = 10
	DefaultMaxTotalGPUs       = 32
	DefaultJointOffloadGiB    = 64.0

	RunKindSupport   = "support"
	RunKindReplay    = "replay"
	RunKindRecommend = "recommend"

	RunStatusSucceeded = "succeeded"
	RunStatusFailed    = "failed"
	RunStatusCanceled  = "canceled"
)

// Type aliases reuse persistence types so recommendations map directly onto Dynamo deployment requests.
type RoleConfig = store.RoleConfig
type DeploymentRoles = store.DeploymentRoles
type EstimateRunRecord = store.EstimateRun

// APIError carries an explicit HTTP status code and machine-readable error code.
type APIError struct {
	Status  int
	Code    string
	Message string
}

func (e *APIError) Error() string {
	return e.Message
}

// OffloadConfig specifies optional CPU KV-cache offloading parameters for replay and recommendation.
type OffloadConfig struct {
	Enabled              bool    `json:"enabled"`
	CPUKVCacheGiB        float64 `json:"cpuKvCacheGiB,omitempty"`
	KVCacheBytesPerToken int64   `json:"kvCacheBytesPerToken,omitempty"`
	PrefixCachingEnabled bool    `json:"prefixCachingEnabled"`
}

// WorkloadConfig defines synthetic traffic shape for AISimulate evaluation.
// TargetConcurrency and TargetRequestRate are mutually exclusive.
type WorkloadConfig struct {
	InputTokens        int      `json:"inputTokens"`
	OutputTokens       int      `json:"outputTokens"`
	TargetConcurrency  *int     `json:"targetConcurrency,omitempty"`
	TargetRequestRate  *float64 `json:"targetRequestRate,omitempty"`
	CachedPrefixTokens int      `json:"cachedPrefixTokens,omitempty"`
	RandomRangeRatio   float64  `json:"randomRangeRatio,omitempty"`
	Seed               *int64   `json:"seed,omitempty"`
}

// SLAConfig defines optional latency targets used to classify recommendation feasibility.
type SLAConfig struct {
	TTFTTargetMs *float64 `json:"ttftTargetMs,omitempty"`
	TPOTTargetMs *float64 `json:"tpotTargetMs,omitempty"`
	ITLTargetMs  *float64 `json:"itlTargetMs,omitempty"`
	E2ETargetMs  *float64 `json:"e2eTargetMs,omitempty"`
}

// SupportRequest asks the AISimulate provider whether a model/engine/topology tuple is supported.
type SupportRequest struct {
	ClusterID     string `json:"clusterId,omitempty"`
	Model         string `json:"model"`
	GPUSku        string `json:"gpuSku,omitempty"`
	Engine        string `json:"engine,omitempty"`
	EngineVersion string `json:"engineVersion,omitempty"`
	Quantization  string `json:"quantization,omitempty"`
	Preset        string `json:"preset,omitempty"`
}

// SupportResponse reports provider capability coverage for the requested tuple.
type SupportResponse struct {
	RunID               string   `json:"runId,omitempty"`
	Supported           bool     `json:"supported"`
	Reason              string   `json:"reason,omitempty"`
	SupportedEngines    []string `json:"supportedEngines"`
	SupportedTopologies []string `json:"supportedTopologies"`
	GPUSku              string   `json:"gpuSku"`
	EngineVersion       string   `json:"engineVersion,omitempty"`
	RuntimeProfile      string   `json:"runtimeProfile"`
}

// RequestAccounting summarizes simulated request and token totals for a replay window.
type RequestAccounting struct {
	CompletedRequests int     `json:"completedRequests"`
	TotalInputTokens  int64   `json:"totalInputTokens"`
	TotalOutputTokens int64   `json:"totalOutputTokens"`
	CachedInputTokens int64   `json:"cachedInputTokens"`
	OffloadedTokens   int64   `json:"offloadedTokens"`
	SimulatedWindowS  float64 `json:"simulatedWindowSec"`
}

// PredictedMetrics holds simulated latency, throughput, cache reuse, and token accounting metrics.
type PredictedMetrics struct {
	TTFTMs                 float64           `json:"ttftMs"`
	TPOTMs                 float64           `json:"tpotMs"`
	ITLMs                  float64           `json:"itlMs"`
	E2EMs                  float64           `json:"e2eMs"`
	ThroughputTokensPerSec float64           `json:"throughputTokensPerSec"`
	RequestRateRps         float64           `json:"requestRateRps"`
	PrefixCacheReusedRatio float64           `json:"prefixCacheReusedRatio"`
	RequestAccounting      RequestAccounting `json:"requestAccounting"`
}

// ReplayRequest evaluates a single concrete Dynamo deployment topology with AISimulate.
type ReplayRequest struct {
	ClusterID           string           `json:"clusterId,omitempty"`
	Model               string           `json:"model"`
	GPUSku              string           `json:"gpuSku,omitempty"`
	GPUMemoryGiB        float64          `json:"gpuMemoryGiB,omitempty"`
	ModelParamsBillions float64          `json:"modelParamsBillions,omitempty"`
	Preset              string           `json:"preset,omitempty"`
	Engine              string           `json:"engine,omitempty"`
	EngineVersion       string           `json:"engineVersion,omitempty"`
	Quantization        string           `json:"quantization,omitempty"`
	Replicas            int              `json:"replicas,omitempty"`
	TensorParallelSize  int              `json:"tensorParallelSize,omitempty"`
	Roles               *DeploymentRoles `json:"roles,omitempty"`
	Workload            WorkloadConfig   `json:"workload"`
	Offload             *OffloadConfig   `json:"offload,omitempty"`
}

// ReplayResponse returns simulated performance metrics for a concrete Dynamo topology.
type ReplayResponse struct {
	RunID                  string            `json:"runId,omitempty"`
	RuntimeProfile         string            `json:"runtimeProfile"`
	Model                  string            `json:"model"`
	GPUSku                 string            `json:"gpuSku"`
	Preset                 string            `json:"preset"`
	Roles                  DeploymentRoles   `json:"roles"`
	TotalGPUs              int               `json:"totalGpus"`
	Engine                 string            `json:"engine"`
	EngineVersion          string            `json:"engineVersion"`
	Quantization           string            `json:"quantization"`
	Workload               WorkloadConfig    `json:"workload"`
	Offload                *OffloadConfig    `json:"offload,omitempty"`
	TTFTMs                 float64           `json:"ttftMs"`
	TPOTMs                 float64           `json:"tpotMs"`
	ITLMs                  float64           `json:"itlMs"`
	E2EMs                  float64           `json:"e2eMs"`
	ThroughputTokensPerSec float64           `json:"throughputTokensPerSec"`
	RequestRateRps         float64           `json:"requestRateRps"`
	PrefixCacheReusedRatio float64           `json:"prefixCacheReusedRatio"`
	RequestAccounting      RequestAccounting `json:"requestAccounting"`
	Warnings               []string          `json:"warnings"`
}

// IntBounds specifies an inclusive integer range. A zero value leaves that bound unconstrained.
type IntBounds struct {
	Min int `json:"min,omitempty"`
	Max int `json:"max,omitempty"`
}

// RoleSearchBounds constrains candidate search for a single Dynamo role.
type RoleSearchBounds struct {
	Replicas             IntBounds `json:"replicas,omitempty"`
	TensorParallelSize   IntBounds `json:"tensorParallelSize,omitempty"`
	PipelineParallelSize IntBounds `json:"pipelineParallelSize,omitempty"`
	DataParallelSize     IntBounds `json:"dataParallelSize,omitempty"`
	ExpertParallelSize   IntBounds `json:"expertParallelSize,omitempty"`
}

// SearchSpaceConfig constrains recommendation search across topologies, engines, and parallelism bounds.
type SearchSpaceConfig struct {
	Presets       []string          `json:"presets,omitempty"`
	Engines       []string          `json:"engines,omitempty"`
	Quantizations []string          `json:"quantizations,omitempty"`
	MaxTotalGPUs  int               `json:"maxTotalGpus,omitempty"`
	GPUsPerNode   int               `json:"gpusPerNode,omitempty"`
	Worker        *RoleSearchBounds `json:"worker,omitempty"`
	Prefill       *RoleSearchBounds `json:"prefill,omitempty"`
	Decode        *RoleSearchBounds `json:"decode,omitempty"`
}

// RecommendRequest asks AISimulate to search Dynamo-ready configurations meeting workload and SLA goals.
type RecommendRequest struct {
	ClusterID           string             `json:"clusterId,omitempty"`
	Model               string             `json:"model"`
	GPUSku              string             `json:"gpuSku,omitempty"`
	GPUMemoryGiB        float64            `json:"gpuMemoryGiB,omitempty"`
	ModelParamsBillions float64            `json:"modelParamsBillions,omitempty"`
	Objective           string             `json:"objective,omitempty"`
	Strategy            string             `json:"strategy,omitempty"`
	Preset              string             `json:"preset,omitempty"`
	Engine              string             `json:"engine,omitempty"`
	EngineVersion       string             `json:"engineVersion,omitempty"`
	Quantization        string             `json:"quantization,omitempty"`
	Workload            WorkloadConfig     `json:"workload"`
	SLA                 *SLAConfig         `json:"sla,omitempty"`
	Offload             *OffloadConfig     `json:"offload,omitempty"`
	SearchSpace         *SearchSpaceConfig `json:"searchSpace,omitempty"`
	MaxCandidates       int                `json:"maxCandidates,omitempty"`
	JointSearch         bool               `json:"jointSearch,omitempty"`
	ValidateAdaptations bool               `json:"validateAdaptations,omitempty"`
}

// FeasibleCapacity estimates maximum sustainable load before violating SLA or device headroom.
type FeasibleCapacity struct {
	MaxConcurrency            int     `json:"maxConcurrency"`
	MaxRequestRateRps         float64 `json:"maxRequestRateRps"`
	MaxThroughputTokensPerSec float64 `json:"maxThroughputTokensPerSec"`
	LimitingMetric            string  `json:"limitingMetric"`
}

// RecommendationCandidate carries a Dynamo-ready topology configuration and its simulated metrics.
type RecommendationCandidate struct {
	Rank             int              `json:"rank"`
	Preset           string           `json:"preset"`
	Engine           string           `json:"engine"`
	EngineVersion    string           `json:"engineVersion"`
	Quantization     string           `json:"quantization"`
	Roles            DeploymentRoles  `json:"roles"`
	TotalGPUs        int              `json:"totalGpus"`
	PredictedMetrics         PredictedMetrics `json:"predictedMetrics"`
	SLAMet                   bool             `json:"slaMet"`
	FeasibleCapacity         FeasibleCapacity `json:"feasibleCapacity"`
	Offload                  *OffloadConfig   `json:"offload,omitempty"`
	Score                    float64          `json:"score"`
	ScoreSource              string           `json:"scoreSource"`
	EstablishedOptimizations []string         `json:"establishedOptimizations,omitempty"`
	SelectionReason          string           `json:"selectionReason,omitempty"`
	AlternativeReason        string           `json:"alternativeReason,omitempty"`
	CapacityAdapted          bool             `json:"capacityAdapted,omitempty"`
	Notes                    []string         `json:"notes,omitempty"`
}

// ExcludedCandidateSummary explains why a candidate topology was excluded during validation or adaptation replay.
type ExcludedCandidateSummary struct {
	Preset    string `json:"preset"`
	Engine    string `json:"engine"`
	TotalGPUs int    `json:"totalGpus"`
	Reason    string `json:"reason"`
}

// RecommendResponse returns ranked Dynamo-ready candidate configurations.
type RecommendResponse struct {
	RunID              string                     `json:"runId,omitempty"`
	RuntimeProfile     string                     `json:"runtimeProfile"`
	Model              string                     `json:"model"`
	GPUSku             string                     `json:"gpuSku"`
	Objective          string                     `json:"objective"`
	Strategy           string                     `json:"strategy"`
	Candidates         []RecommendationCandidate  `json:"candidates"`
	ExcludedCandidates []ExcludedCandidateSummary `json:"excludedCandidates,omitempty"`
	DefaultsApplied    []string                   `json:"defaultsApplied,omitempty"`
	Warnings           []string                   `json:"warnings"`
}

// EstimateStatusResponse describes provider mode, availability, and admission limits.
type EstimateStatusResponse struct {
	Mode           string `json:"mode"`
	Provider       string `json:"provider"`
	Available      bool   `json:"available"`
	RuntimeProfile string `json:"runtimeProfile"`
	MaxConcurrency int    `json:"maxConcurrency"`
	TimeoutSeconds int    `json:"timeoutSeconds"`
	Detail         string `json:"detail"`
}
