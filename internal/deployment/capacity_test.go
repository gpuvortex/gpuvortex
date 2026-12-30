// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"context"
	"strings"
	"testing"

	"github.com/gpuvortex/gpuvortex/internal/store"
)

func TestInferModelParamsBillions(t *testing.T) {
	tests := []struct {
		model string
		want  float64
	}{
		{"mistralai/Mistral-7B-Instruct-v0.3", 7},
		{"Qwen/Qwen3-8B", 8},
		{"Qwen/Qwen2.5-14B-Instruct", 14},
		{"Qwen/Qwen3-32B", 32},
		{"meta-llama/Llama-3.1-70B-Instruct", 70},
		{"Qwen/Qwen2.5-72B", 72},
		{"meta-llama/Llama-3.1-405B", 405},
		{"deepseek-ai/DeepSeek-V3-671B", 671},
		{"deepseek-ai/DeepSeek-R1", 671},
		{"mistralai/Mixtral-8x7B-Instruct-v0.1", 47},
		{"mistralai/Mixtral-8x22B-v0.1", 141},
		{"custom-org/mystery-model", 8},
	}
	for _, tc := range tests {
		if got := InferModelParamsBillions(tc.model); got != tc.want {
			t.Errorf("InferModelParamsBillions(%q) = %v, want %v", tc.model, got, tc.want)
		}
	}
}

func TestInferGPUMemoryGiBFromSKU(t *testing.T) {
	tests := []struct {
		sku  string
		want float64
	}{
		{"NVIDIA-H100-80GB-HBM3", 80},
		{"NVIDIA-A100-SXM4-40GB", 40},
		{"NVIDIA-H200-141GB", 141},
		{"NVIDIA-B200-192GB", 192},
		{"NVIDIA-L40S-48GB", 48},
		{"NVIDIA-L4", 24},
		{"Tesla-T4", 16},
		{"unknown-accel", 0},
	}
	for _, tc := range tests {
		if got := InferGPUMemoryGiBFromSKU(tc.sku); got != tc.want {
			t.Errorf("InferGPUMemoryGiBFromSKU(%q) = %v, want %v", tc.sku, got, tc.want)
		}
	}
}

func TestEstimateCapacityScenarios(t *testing.T) {
	// 1. 8B bf16 TP=1 fits easily on 80 GiB GPU.
	ok8b, err := EstimateCapacity(CapacityEstimateRequest{
		Model:              "Qwen/Qwen3-8B",
		Preset:             PresetAggregated,
		Engine:             EngineVLLM,
		Replicas:           2,
		TensorParallelSize: 1,
	})
	if err != nil {
		t.Fatalf("8B estimate error: %v", err)
	}
	if !ok8b.Valid || ok8b.Quantization != "bf16" || ok8b.GPUMemoryGiB != 80 || ok8b.TotalGPUsRequired != 2 || len(ok8b.Roles) != 1 || ok8b.Roles[0].KVCacheGiB <= 0 {
		t.Fatalf("unexpected 8B estimate: %+v", ok8b)
	}

	// 2. 70B bf16 TP=1 exceeds single 80 GiB GPU and returns actionable recommendations.
	bad70b, err := EstimateCapacity(CapacityEstimateRequest{
		Model:              "meta-llama/Llama-3.1-70B",
		Quantization:       "bf16",
		Replicas:           1,
		TensorParallelSize: 1,
		GPUMemoryGiB:       80,
	})
	if err != nil {
		t.Fatalf("70B TP=1 error: %v", err)
	}
	if bad70b.Valid || len(bad70b.Roles[0].Issues) == 0 || len(bad70b.Recommendations) == 0 {
		t.Fatalf("expected invalid 70B TP=1 with issues & recs: %+v", bad70b)
	}
	joinedRecs := strings.Join(bad70b.Recommendations, "; ")
	if !strings.Contains(joinedRecs, "tensorParallelSize") || !strings.Contains(joinedRecs, "fp8") {
		t.Fatalf("expected TP and fp8 recommendations, got %q", joinedRecs)
	}

	// 3. 70B bf16 TP=4 fits on 4x 80 GiB GPUs.
	ok70bTP4, err := EstimateCapacity(CapacityEstimateRequest{
		Model:              "meta-llama/Llama-3.1-70B",
		Quantization:       "bf16",
		TensorParallelSize: 4,
		GPUMemoryGiB:       80,
	})
	if err != nil || !ok70bTP4.Valid || ok70bTP4.TotalGPUsRequired != 4 {
		t.Fatalf("expected 70B bf16 TP=4 valid, got %+v err=%v", ok70bTP4, err)
	}

	// 4. 70B fp8 TP=2 fits on 2x 80 GiB GPUs.
	ok70bFP8, err := EstimateCapacity(CapacityEstimateRequest{
		Model:              "meta-llama/Llama-3.1-70B",
		Quantization:       "fp8",
		TensorParallelSize: 2,
		GPUMemoryGiB:       80,
	})
	if err != nil || !ok70bFP8.Valid || ok70bFP8.TotalGPUsRequired != 2 {
		t.Fatalf("expected 70B fp8 TP=2 valid, got %+v err=%v", ok70bFP8, err)
	}

	// 5. Independent disaggregated P/D totals (prefill 2xTP2 + decode 1xTP4 = 8 GPUs).
	disagg, err := EstimateCapacity(CapacityEstimateRequest{
		Model:        "Qwen/Qwen3-8B",
		Preset:       PresetDisaggregated,
		GPUMemoryGiB: 80,
		Roles: &DeploymentRoles{
			Prefill: &RoleConfig{Replicas: 2, TensorParallelSize: 2},
			Decode:  &RoleConfig{Replicas: 1, TensorParallelSize: 4},
		},
	})
	if err != nil {
		t.Fatalf("disagg estimate error: %v", err)
	}
	if !disagg.Valid || disagg.TotalGPUsRequired != 8 || len(disagg.Roles) != 2 {
		t.Fatalf("unexpected disagg estimate: %+v", disagg)
	}
	if disagg.Roles[0].Role != "prefill" || disagg.Roles[0].TotalGPUs != 4 || disagg.Roles[1].Role != "decode" || disagg.Roles[1].TotalGPUs != 4 {
		t.Fatalf("unexpected disagg role breakdown: %+v", disagg.Roles)
	}

	// 6. Invalid inputs return errors.
	badInputs := []CapacityEstimateRequest{
		{},
		{Model: "Qwen/Qwen3-8B", Quantization: "bogus"},
		{Model: "Qwen/Qwen3-8B", GPUMemoryUtilization: 1.5},
		{Model: "Qwen/Qwen3-8B", MaxModelLen: -1},
		{Model: "Qwen/Qwen3-8B", GPUMemoryGiB: -10},
	}
	for _, in := range badInputs {
		if _, err := EstimateCapacity(in); err == nil {
			t.Errorf("expected error for invalid capacity input %+v", in)
		}
	}
}

func TestEstimateCapacityMoEAndWideEP(t *testing.T) {
	// 1. Mixtral-8x7B bf16 TP=1, DP=4, EP=4 shards experts across EP=4 and fits on 80 GiB H100.
	mixtralOK, err := EstimateCapacity(CapacityEstimateRequest{
		Model:        "mistralai/Mixtral-8x7B-Instruct-v0.1",
		Preset:       PresetWideEP,
		Engine:       EngineVLLM,
		Quantization: "bf16",
		GPUSku:       "NVIDIA-H100-80GB-HBM3",
		Roles: &DeploymentRoles{
			Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 1, DataParallelSize: 4, ExpertParallelSize: 4},
		},
	})
	if err != nil {
		t.Fatalf("mixtral wide-ep error: %v", err)
	}
	if !mixtralOK.Valid || len(mixtralOK.Warnings) != 0 {
		t.Fatalf("expected valid Mixtral Wide-EP on H100 with no warnings, got %+v", mixtralOK)
	}

	// 2. DeepSeek-R1 fp8 TP=1, DP=4, EP=4 exceeds 80 GiB VRAM.
	dsFail, err := EstimateCapacity(CapacityEstimateRequest{
		Model:        "deepseek-ai/DeepSeek-R1",
		Preset:       PresetWideEP,
		Engine:       EngineVLLM,
		Quantization: "fp8",
		GPUMemoryGiB: 80,
		GPUSku:       "NVIDIA-H100-80GB-HBM3",
		Roles: &DeploymentRoles{
			Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 1, DataParallelSize: 4, ExpertParallelSize: 4},
		},
	})
	if err != nil {
		t.Fatalf("deepseek wide-ep error: %v", err)
	}
	if dsFail.Valid || len(dsFail.Roles[0].Issues) == 0 {
		t.Fatalf("expected insufficient VRAM failure for DeepSeek-R1 EP=4 on 80 GiB, got %+v", dsFail)
	}

	// 3. Invalid EP divisibility sets Valid=false with clear issue and recommendation.
	for _, ep := range []int{3, 8} {
		divFail, err := EstimateCapacity(CapacityEstimateRequest{
			Model:        "mistralai/Mixtral-8x7B-Instruct-v0.1",
			Preset:       PresetWideEP,
			Quantization: "bf16",
			GPUMemoryGiB: 80,
			Roles: &DeploymentRoles{
				Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 2, DataParallelSize: 2, ExpertParallelSize: ep},
			},
		})
		if err != nil {
			t.Fatalf("ep=%d estimate error: %v", ep, err)
		}
		if divFail.Valid || !strings.Contains(strings.Join(divFail.Roles[0].Issues, " "), "expertParallelSize") || len(divFail.Recommendations) == 0 {
			t.Fatalf("expected EP divisibility failure for ep=%d, got %+v", ep, divFail)
		}
	}

	// 4. All 9 NVIDIA Hopper/Blackwell target SKUs emit zero architecture warnings (case-insensitive).
	targetSKUs := []string{
		"NVIDIA-H100-80GB-HBM3",
		"h200-sxm-141gb",
		"NVIDIA-H800-80GB",
		"NVIDIA-H20-96GB",
		"gh200",
		"NVIDIA-B200-192GB",
		"b300",
		"GB200",
		"gb300-nvl72",
	}
	for _, sku := range targetSKUs {
		res, err := EstimateCapacity(CapacityEstimateRequest{
			Model:        "mistralai/Mixtral-8x7B-Instruct-v0.1",
			Preset:       PresetWideEP,
			Quantization: "fp8",
			GPUSku:       sku,
			Roles: &DeploymentRoles{
				Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 2, DataParallelSize: 2, ExpertParallelSize: 4},
			},
		})
		if err != nil {
			t.Fatalf("sku=%s error: %v", sku, err)
		}
		if !res.Valid || len(res.Warnings) != 0 {
			t.Fatalf("expected valid without warning for Hopper/Blackwell SKU %q, got %+v", sku, res)
		}
	}

	// 5. Non-Hopper/Blackwell GPUs emit warning ONLY (Valid stays true when VRAM fits).
	nonTargetSKUs := []string{"NVIDIA-A100-SXM4-80GB", "NVIDIA-L40S-48GB", "NVIDIA-L4"}
	for _, sku := range nonTargetSKUs {
		res, err := EstimateCapacity(CapacityEstimateRequest{
			Model:        "Qwen/Qwen3-8B",
			Preset:       PresetWideEP,
			Quantization: "fp8",
			GPUSku:       sku,
			Roles: &DeploymentRoles{
				Worker: &RoleConfig{Replicas: 1, TensorParallelSize: 2, DataParallelSize: 2, ExpertParallelSize: 4},
			},
		})
		if err != nil {
			t.Fatalf("non-target sku=%s error: %v", sku, err)
		}
		if !res.Valid || len(res.Warnings) == 0 {
			t.Fatalf("expected warning-only non-blocking result for %q, got %+v", sku, res)
		}
	}
}

func TestEstimateCapacityCustomCatalogLookup(t *testing.T) {
	ctx := context.Background()
	st := store.NewMemoryStore()

	if _, err := st.CreateModelCatalogEntry(ctx, store.ModelCatalogEntry{
		ID:              "cat-titan",
		Name:            "Internal Titan",
		RepoID:          "acme/internal-titan",
		ContextLength:   32768,
		MaxOutputTokens: 4096,
		ParametersB:     120,
		InputTypes:      []string{"text"},
		OutputTypes:     []string{"text"},
	}); err != nil {
		t.Fatalf("seed titan: %v", err)
	}
	if _, err := st.CreateModelCatalogEntry(ctx, store.ModelCatalogEntry{
		ID:              "cat-misleading",
		Name:            "Misleading Name",
		RepoID:          "acme/mini-7b-actually-70b",
		ContextLength:   16384,
		MaxOutputTokens: 4096,
		ParametersB:     70,
		InputTypes:      []string{"text"},
		OutputTypes:     []string{"text"},
	}); err != nil {
		t.Fatalf("seed misleading: %v", err)
	}

	// 1. Custom catalog overrides default 8B fallback.
	res, err := EstimateCapacityWithCatalog(ctx, CapacityEstimateRequest{
		Model:              "acme/internal-titan",
		Quantization:       "bf16",
		GPUMemoryGiB:       80,
		TensorParallelSize: 1,
	}, st)
	if err != nil {
		t.Fatalf("titan estimate error: %v", err)
	}
	if res.InferredParamsBillions != 120 || res.Valid {
		t.Fatalf("expected 120B catalog params causing TP=1 OOM, got %+v", res)
	}

	// 2. Custom catalog overrides regex token inside repoId.
	resRegex, err := EstimateCapacityWithCatalog(ctx, CapacityEstimateRequest{
		Model:        "acme/mini-7b-actually-70b",
		Quantization: "fp8",
		GPUMemoryGiB: 80,
	}, st)
	if err != nil || resRegex.InferredParamsBillions != 70 {
		t.Fatalf("expected catalog 70B over regex 7B, got %+v err=%v", resRegex, err)
	}

	// 3. Explicit ModelParamsBillions takes precedence over catalog entry.
	explicit, err := EstimateCapacityWithCatalog(ctx, CapacityEstimateRequest{
		Model:               "acme/internal-titan",
		ModelParamsBillions: 16,
		Quantization:        "bf16",
		GPUMemoryGiB:        80,
	}, st)
	if err != nil || explicit.InferredParamsBillions != 16 {
		t.Fatalf("expected explicit 16B to win, got %+v err=%v", explicit, err)
	}

	// 4. Nil lookup or unmatched model falls back to regex cleanly.
	fallbackNil, err := EstimateCapacityWithCatalog(ctx, CapacityEstimateRequest{Model: "acme/internal-titan"}, nil)
	if err != nil || fallbackNil.InferredParamsBillions != 8 {
		t.Fatalf("expected nil-store fallback to 8B, got %+v err=%v", fallbackNil, err)
	}
	fallbackMiss, err := EstimateCapacityWithCatalog(ctx, CapacityEstimateRequest{Model: "Qwen/Qwen3-32B"}, st)
	if err != nil || fallbackMiss.InferredParamsBillions != 32 {
		t.Fatalf("expected miss fallback to 32B, got %+v err=%v", fallbackMiss, err)
	}
}
