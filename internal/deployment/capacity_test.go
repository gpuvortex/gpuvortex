// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"strings"
	"testing"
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
