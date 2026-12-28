// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"context"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"

	"github.com/gpuvortex/gpuvortex/internal/store"
)

// ModelCatalogLookup resolves optional custom model catalog metadata by repository ID.
type ModelCatalogLookup interface {
	GetModelCatalogEntryByRepoID(ctx context.Context, repoID string) (store.ModelCatalogEntry, bool, error)
}

const (
	defaultGPUMemoryGiB         = 80.0
	defaultGPUMemoryUtilization = 0.90
	defaultMaxModelLen          = 8192
	defaultModelParamsBillions  = 8.0
	gibBytes                    = 1024.0 * 1024.0 * 1024.0
)

var (
	moeParamsPattern          = regexp.MustCompile(`(?i)(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b`)
	standardParamsPattern     = regexp.MustCompile(`(?i)(?:^|[-_/\s])(\d+(?:\.\d+)?)b(?:$|[-_/\s\.])`)
	skuMemoryPattern          = regexp.MustCompile(`(?i)(\d+)\s*gb`)
	hopperBlackwellSKUPattern = regexp.MustCompile(`(?i)(?:^|[^a-z0-9])(gb300|gb200|gh200|b300|b200|h800|h200|h100|h20)(?:$|[^0-9])`)
)

// IsHopperOrBlackwellSKU reports whether sku matches a target NVIDIA Hopper or Blackwell GPU architecture.
func IsHopperOrBlackwellSKU(sku string) bool {
	return hopperBlackwellSKUPattern.MatchString(strings.TrimSpace(sku))
}

func inferMoEExpertFraction(model string) float64 {
	lower := strings.ToLower(strings.TrimSpace(model))
	if strings.Contains(lower, "deepseek-r1") || strings.Contains(lower, "deepseek-v3") {
		return 0.92
	}
	return 0.85
}

// CapacityEstimateRequest describes a workload for pure-Go VRAM and KV-cache estimation.
type CapacityEstimateRequest struct {
	ClusterID            string           `json:"clusterId,omitempty"`
	Model                string           `json:"model"`
	Preset               string           `json:"preset,omitempty"`
	Engine               string           `json:"engine,omitempty"`
	Quantization         string           `json:"quantization,omitempty"`
	ModelParamsBillions  float64          `json:"modelParamsBillions,omitempty"`
	GPUMemoryGiB         float64          `json:"gpuMemoryGiB,omitempty"`
	GPUSku               string           `json:"gpuSku,omitempty"`
	GPUMemoryUtilization float64          `json:"gpuMemoryUtilization,omitempty"`
	MaxModelLen          int              `json:"maxModelLen,omitempty"`
	Replicas             int              `json:"replicas,omitempty"`
	TensorParallelSize   int              `json:"tensorParallelSize,omitempty"`
	Roles                *DeploymentRoles `json:"roles,omitempty"`
}

// RoleCapacityEstimate reports VRAM and KV-cache headroom for a single Dynamo role.
type RoleCapacityEstimate struct {
	Role               string   `json:"role"`
	GPUsPerReplica     int      `json:"gpusPerReplica"`
	TotalGPUs          int      `json:"totalGpus"`
	ModelWeightGiB     float64  `json:"modelWeightGiB"`
	VRAMPerGPUGiB      float64  `json:"vramPerGpuGiB"`
	UsableGPUMemoryGiB float64  `json:"usableGpuMemoryGiB"`
	KVCacheGiB         float64  `json:"kvCacheGiB"`
	Valid              bool     `json:"valid"`
	Issues             []string `json:"issues"`
	Recommendations    []string `json:"recommendations"`
}

// CapacityEstimateResponse aggregates per-role VRAM and KV-cache feasibility checks.
type CapacityEstimateResponse struct {
	Model                  string                 `json:"model"`
	Quantization           string                 `json:"quantization"`
	InferredParamsBillions float64                `json:"inferredParamsBillions"`
	GPUMemoryGiB           float64                `json:"gpuMemoryGiB"`
	GPUSku                 string                 `json:"gpuSku,omitempty"`
	TotalGPUsRequired      int                    `json:"totalGpusRequired"`
	Valid                  bool                   `json:"valid"`
	Roles                  []RoleCapacityEstimate `json:"roles"`
	Recommendations        []string               `json:"recommendations"`
	Warnings               []string               `json:"warnings,omitempty"`
}

// InferModelParamsBillions estimates parameter count in billions from a model identifier.
func InferModelParamsBillions(model string) float64 {
	m := strings.TrimSpace(model)
	if m == "" {
		return defaultModelParamsBillions
	}
	lower := strings.ToLower(m)
	if matches := moeParamsPattern.FindStringSubmatch(lower); len(matches) == 3 {
		experts, err1 := strconv.ParseFloat(matches[1], 64)
		perExpert, err2 := strconv.ParseFloat(matches[2], 64)
		if err1 == nil && err2 == nil && experts > 0 && perExpert > 0 {
			// Approximate shared dense/attention layers (~0.84x raw product for 8x7B->47B, 8x22B->141B).
			approx := experts * perExpert * 0.84
			if experts == 8 && perExpert == 7 {
				return 47.0
			}
			if experts == 8 && perExpert == 22 {
				return 141.0
			}
			return round2(approx)
		}
	}
	if matches := standardParamsPattern.FindStringSubmatch(m); len(matches) == 2 {
		val, err := strconv.ParseFloat(matches[1], 64)
		if err == nil && val > 0 {
			return val
		}
	}
	if strings.Contains(lower, "deepseek-r1") || strings.Contains(lower, "deepseek-v3") {
		return 671.0
	}
	return defaultModelParamsBillions
}

// InferGPUMemoryGiBFromSKU parses device VRAM GiB from a Kubernetes GPU SKU label.
// It returns 0 when the SKU is unrecognized.
func InferGPUMemoryGiBFromSKU(sku string) float64 {
	s := strings.TrimSpace(sku)
	if s == "" {
		return 0
	}
	if matches := skuMemoryPattern.FindStringSubmatch(s); len(matches) == 2 {
		if val, err := strconv.ParseFloat(matches[1], 64); err == nil && val > 0 {
			return val
		}
	}
	lower := strings.ToLower(s)
	switch {
	case strings.Contains(lower, "gb300"), strings.Contains(lower, "b300"):
		return 288.0
	case strings.Contains(lower, "gb200"), strings.Contains(lower, "b200"):
		return 192.0
	case strings.Contains(lower, "h200"):
		return 141.0
	case strings.Contains(lower, "gh200"), strings.Contains(lower, "h20"):
		return 96.0
	case strings.Contains(lower, "h100"), strings.Contains(lower, "h800"), strings.Contains(lower, "a100"):
		return 80.0
	case strings.Contains(lower, "l40"), strings.Contains(lower, "a6000"), strings.Contains(lower, "a40"):
		return 48.0
	case strings.Contains(lower, "a10g"), strings.Contains(lower, "l4"), strings.Contains(lower, "4090"), strings.Contains(lower, "3090"):
		return 24.0
	case strings.Contains(lower, "t4"), strings.Contains(lower, "v100"):
		return 16.0
	default:
		return 0
	}
}

// EstimateCapacity computes per-role VRAM requirements, KV-cache headroom, and recommendations.
func EstimateCapacity(req CapacityEstimateRequest) (CapacityEstimateResponse, error) {
	return EstimateCapacityWithCatalog(context.Background(), req, nil)
}

// EstimateCapacityWithCatalog computes per-role VRAM requirements, preferring custom catalog parameter counts when unmatched by explicit input.
func EstimateCapacityWithCatalog(ctx context.Context, req CapacityEstimateRequest, catalogLookup ModelCatalogLookup) (CapacityEstimateResponse, error) {
	model := strings.TrimSpace(req.Model)
	if model == "" {
		return CapacityEstimateResponse{}, fmt.Errorf("model is required")
	}

	preset := req.Preset
	if preset == "" {
		preset = PresetAggregated
	}
	if !isValidPreset(preset) {
		return CapacityEstimateResponse{}, fmt.Errorf("unsupported preset %q", preset)
	}

	if req.Engine != "" {
		if _, ok := runtimeImages[req.Engine]; !ok {
			return CapacityEstimateResponse{}, fmt.Errorf("unsupported engine %q", req.Engine)
		}
	}

	quant, bytesPerParam, err := normalizeQuantization(req.Quantization)
	if err != nil {
		return CapacityEstimateResponse{}, err
	}
	if req.ModelParamsBillions < 0 {
		return CapacityEstimateResponse{}, fmt.Errorf("modelParamsBillions must be >= 0")
	}
	if req.GPUMemoryGiB < 0 {
		return CapacityEstimateResponse{}, fmt.Errorf("gpuMemoryGiB must be >= 0")
	}
	if req.GPUMemoryUtilization != 0 && (req.GPUMemoryUtilization <= 0 || req.GPUMemoryUtilization > 1) {
		return CapacityEstimateResponse{}, fmt.Errorf("gpuMemoryUtilization must be in (0, 1]")
	}
	if req.MaxModelLen < 0 {
		return CapacityEstimateResponse{}, fmt.Errorf("maxModelLen must be >= 0")
	}
	if req.Replicas < 0 {
		return CapacityEstimateResponse{}, fmt.Errorf("replicas must be >= 0")
	}
	if req.TensorParallelSize < 0 {
		return CapacityEstimateResponse{}, fmt.Errorf("tensorParallelSize must be >= 0")
	}

	paramsB := req.ModelParamsBillions
	if paramsB == 0 && catalogLookup != nil {
		if entry, found, lookupErr := catalogLookup.GetModelCatalogEntryByRepoID(ctx, model); lookupErr == nil && found && entry.ParametersB > 0 {
			paramsB = entry.ParametersB
		}
	}
	if paramsB == 0 {
		paramsB = InferModelParamsBillions(model)
	}
	gpuSKU := strings.TrimSpace(req.GPUSku)
	gpuMem := req.GPUMemoryGiB
	if gpuMem == 0 && gpuSKU != "" {
		gpuMem = InferGPUMemoryGiBFromSKU(gpuSKU)
	}
	if gpuMem == 0 {
		gpuMem = defaultGPUMemoryGiB
	}
	baseUtil := req.GPUMemoryUtilization
	if baseUtil == 0 {
		baseUtil = defaultGPUMemoryUtilization
	}
	baseMaxLen := req.MaxModelLen
	if baseMaxLen == 0 {
		baseMaxLen = defaultMaxModelLen
	}

	flatReplicas := req.Replicas
	if flatReplicas == 0 {
		flatReplicas = 1
	}
	flatTP := req.TensorParallelSize
	if flatTP == 0 {
		flatTP = 1
	}
	roles, err := resolveRoles(preset, flatReplicas, flatTP, req.Roles)
	if err != nil {
		return CapacityEstimateResponse{}, err
	}

	roleEntries := make([]struct {
		name string
		cfg  RoleConfig
	}, 0, 2)
	if preset == PresetDisaggregated {
		if roles.Prefill != nil {
			roleEntries = append(roleEntries, struct {
				name string
				cfg  RoleConfig
			}{"prefill", *roles.Prefill})
		}
		if roles.Decode != nil {
			roleEntries = append(roleEntries, struct {
				name string
				cfg  RoleConfig
			}{"decode", *roles.Decode})
		}
	} else if roles.Worker != nil {
		roleEntries = append(roleEntries, struct {
			name string
			cfg  RoleConfig
		}{"worker", *roles.Worker})
	}

	modelWeightGiB := (paramsB * 1e9 * bytesPerParam) / gibBytes
	kvBytesPerToken := 131072.0 * math.Sqrt(paramsB/8.0)
	if kvBytesPerToken < 32768.0 {
		kvBytesPerToken = 32768.0
	}
	if kvBytesPerToken > 2097152.0 {
		kvBytesPerToken = 2097152.0
	}

	roleEstimates := make([]RoleCapacityEstimate, 0, len(roleEntries))
	topRecs := make([]string, 0)
	seenRecs := make(map[string]struct{})
	addTopRec := func(rec string) {
		if _, exists := seenRecs[rec]; exists {
			return
		}
		seenRecs[rec] = struct{}{}
		topRecs = append(topRecs, rec)
	}

	expertFrac := inferMoEExpertFraction(model)
	warnings := make([]string, 0)
	if preset == PresetWideEP && gpuSKU != "" && !IsHopperOrBlackwellSKU(gpuSKU) {
		warnings = append(warnings, fmt.Sprintf("dynamo-wide-ep is optimized for NVIDIA Hopper/Blackwell GPUs (H100, H200, H800, H20, GH200, B200, B300, GB200, GB300); detected GPU SKU %q may see degraded all-to-all performance (warning only)", gpuSKU))
	}

	allValid := true
	totalGPUsRequired := 0

	for _, entry := range roleEntries {
		cfg := entry.cfg
		gpusPerReplica := roleGPUsPerReplica(cfg)
		roleTotalGPUs := cfg.Replicas * gpusPerReplica
		totalGPUsRequired += roleTotalGPUs

		tp := cfg.TensorParallelSize
		if tp < 1 {
			tp = 1
		}
		pp := cfg.PipelineParallelSize
		if pp < 1 {
			pp = 1
		}
		dp := cfg.DataParallelSize
		if dp < 1 {
			dp = 1
		}
		ep := cfg.ExpertParallelSize
		epDomain := tp * dp
		epDivisible := true

		issues := make([]string, 0)
		recs := make([]string, 0)
		if ep > 0 && (ep > epDomain || epDomain%ep != 0) {
			epDivisible = false
			issues = append(issues, fmt.Sprintf("%s expertParallelSize (%d) must divide tensorParallelSize * dataParallelSize (%d * %d = %d)", entry.name, ep, tp, dp, epDomain))
			rec := fmt.Sprintf("set %s expertParallelSize to a divisor of %d (tp=%d * dp=%d)", entry.name, epDomain, tp, dp)
			recs = append(recs, rec)
			addTopRec(rec)
		}

		shardFactor := float64(tp * pp)
		weightPerGPU := modelWeightGiB / shardFactor
		if ep > 1 {
			nonExpertGiB := modelWeightGiB * (1.0 - expertFrac)
			expertGiB := modelWeightGiB * expertFrac
			weightPerGPU = nonExpertGiB/shardFactor + expertGiB/float64(ep*pp)
		}
		runtimeOverheadGiB := 1.5 + 0.08*weightPerGPU
		vramPerGPU := weightPerGPU + runtimeOverheadGiB

		util := cfg.GPUMemoryUtilization
		if util == 0 {
			util = baseUtil
		}
		usable := gpuMem * util

		maxLen := cfg.MaxModelLen
		if maxLen == 0 {
			maxLen = baseMaxLen
		}
		minKVPerGPU := (kvBytesPerToken * float64(maxLen)) / (gibBytes * shardFactor)
		kvCacheGiB := usable - vramPerGPU
		if kvCacheGiB < 0 {
			kvCacheGiB = 0
		}

		vramOK := vramPerGPU <= usable && kvCacheGiB >= minKVPerGPU
		valid := epDivisible && vramOK

		if vramPerGPU > usable {
			issues = append(issues, fmt.Sprintf("%s requires %.2f GiB/GPU (weights + runtime overhead), exceeding %.2f GiB usable VRAM per GPU (%.0f%% of %.0f GiB)", entry.name, vramPerGPU, usable, util*100, gpuMem))
		} else if kvCacheGiB < minKVPerGPU {
			issues = append(issues, fmt.Sprintf("%s leaves %.2f GiB KV-cache headroom per GPU, below %.2f GiB required for maxModelLen=%d", entry.name, kvCacheGiB, minKVPerGPU, maxLen))
		}

		if !valid {
			allValid = false
			if !vramOK {
				minTP := recommendedMinTP(modelWeightGiB, kvBytesPerToken, maxLen, usable, pp)
				if minTP > tp {
					rec := fmt.Sprintf("increase %s tensorParallelSize to at least %d", entry.name, minTP)
					recs = append(recs, rec)
					addTopRec(rec)
				}
				if quant == "fp16" || quant == "bf16" || quant == "fp32" {
					rec := "use fp8 or int4 quantization to reduce model weight VRAM"
					recs = append(recs, rec)
					addTopRec(rec)
				} else if quant == "fp8" || quant == "int8" {
					rec := "consider int4 quantization to fit weights with larger KV-cache headroom"
					recs = append(recs, rec)
					addTopRec(rec)
				}
				if maxLen > 4096 {
					rec := fmt.Sprintf("reduce %s maxModelLen below %d to lower KV-cache footprint", entry.name, maxLen)
					recs = append(recs, rec)
					addTopRec(rec)
				}
			}
		} else if usable > 0 && kvCacheGiB/usable < 0.15 {
			rec := fmt.Sprintf("%s has tight KV-cache headroom (%.2f GiB/GPU); consider higher TP or fp8 quantization for long contexts", entry.name, kvCacheGiB)
			recs = append(recs, rec)
			addTopRec(rec)
		}

		roleEstimates = append(roleEstimates, RoleCapacityEstimate{
			Role:               entry.name,
			GPUsPerReplica:     gpusPerReplica,
			TotalGPUs:          roleTotalGPUs,
			ModelWeightGiB:     round2(modelWeightGiB),
			VRAMPerGPUGiB:      round2(vramPerGPU),
			UsableGPUMemoryGiB: round2(usable),
			KVCacheGiB:         round2(kvCacheGiB),
			Valid:              valid,
			Issues:             issues,
			Recommendations:    recs,
		})
	}

	resp := CapacityEstimateResponse{
		Model:                  model,
		Quantization:           quant,
		InferredParamsBillions: round2(paramsB),
		GPUMemoryGiB:           round2(gpuMem),
		GPUSku:                 gpuSKU,
		TotalGPUsRequired:      totalGPUsRequired,
		Valid:                  allValid,
		Roles:                  roleEstimates,
		Recommendations:        topRecs,
	}
	if len(warnings) > 0 {
		resp.Warnings = warnings
	}
	return resp, nil
}

func recommendedMinTP(modelWeightGiB, kvBytesPerToken float64, maxLen int, usablePerGPU float64, pp int) int {
	if pp < 1 {
		pp = 1
	}
	for _, tp := range []int{1, 2, 4, 8, 16, 32, 64} {
		shard := float64(tp * pp)
		weightPerGPU := modelWeightGiB / shard
		vram := weightPerGPU + 1.5 + 0.08*weightPerGPU
		minKV := (kvBytesPerToken * float64(maxLen)) / (gibBytes * shard)
		if vram <= usablePerGPU && usablePerGPU-vram >= minKV {
			return tp
		}
	}
	return 64
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
