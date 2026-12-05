// Copyright 2026 GPUVortex Authors
// SPDX-License-Identifier: Apache-2.0

package deployment

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestRenderDynamoGraphPresets(t *testing.T) {
	tests := []struct {
		name           string
		req            CreateDeploymentRequest
		wantCompTypes  []string
		wantRouterMode bool
	}{
		{
			name: "aggregated vllm",
			req: CreateDeploymentRequest{
				Name:               "qwen-agg",
				Model:              "Qwen/Qwen3-8B",
				Preset:             PresetAggregated,
				Engine:             EngineVLLM,
				Replicas:           2,
				TensorParallelSize: 2,
			},
			wantCompTypes: []string{"frontend", "worker"},
		},
		{
			name: "kv router sglang",
			req: CreateDeploymentRequest{
				Name:   "qwen-kv",
				Model:  "Qwen/Qwen3-8B",
				Preset: PresetKVRouter,
				Engine: EngineSGLang,
			},
			wantCompTypes:  []string{"frontend", "worker"},
			wantRouterMode: true,
		},
		{
			name: "disaggregated trtllm",
			req: CreateDeploymentRequest{
				Name:     "llama-pd",
				Model:    "meta-llama/Llama-3.1-8B",
				Preset:   PresetDisaggregated,
				Engine:   EngineTRTLLM,
				Replicas: 2,
			},
			wantCompTypes: []string{"frontend", "prefill", "decode"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res, err := RenderDynamoGraph(tc.req, "gpuvortex-run-")
			if err != nil {
				t.Fatalf("unexpected render error: %v", err)
			}
			if !strings.HasPrefix(res.Namespace, "gpuvortex-run-") {
				t.Fatalf("expected gpuvortex-run- prefix, got %q", res.Namespace)
			}
			if !strings.Contains(res.Manifest, `"gpuvortex-hf-token"`) {
				t.Fatalf("expected gpuvortex-hf-token reference in manifest")
			}

			var doc struct {
				APIVersion string `json:"apiVersion"`
				Kind       string `json:"kind"`
				Spec       struct {
					Components []struct {
						Type        string `json:"type"`
						PodTemplate struct {
							Spec struct {
								Containers []struct {
									Env []struct {
										Name  string `json:"name"`
										Value string `json:"value"`
									} `json:"env"`
								} `json:"containers"`
							} `json:"spec"`
						} `json:"podTemplate"`
					} `json:"components"`
				} `json:"spec"`
			}
			if err := json.Unmarshal([]byte(res.Manifest), &doc); err != nil {
				t.Fatalf("manifest is not valid JSON: %v", err)
			}
			if doc.APIVersion != "nvidia.com/v1beta1" || doc.Kind != "DynamoGraphDeployment" {
				t.Fatalf("unexpected header: %s %s", doc.APIVersion, doc.Kind)
			}
			if len(doc.Spec.Components) != len(tc.wantCompTypes) {
				t.Fatalf("got %d components, want %d", len(doc.Spec.Components), len(tc.wantCompTypes))
			}
			for i, wantType := range tc.wantCompTypes {
				if doc.Spec.Components[i].Type != wantType {
					t.Fatalf("component[%d].type = %q, want %q", i, doc.Spec.Components[i].Type, wantType)
				}
			}

			hasKV := false
			for _, env := range doc.Spec.Components[0].PodTemplate.Spec.Containers[0].Env {
				if env.Name == "DYN_ROUTER_MODE" && env.Value == "kv" {
					hasKV = true
				}
			}
			if hasKV != tc.wantRouterMode {
				t.Fatalf("DYN_ROUTER_MODE=kv presence = %v, want %v", hasKV, tc.wantRouterMode)
			}
		})
	}
}

func TestRenderDynamoGraphValidation(t *testing.T) {
	if _, err := RenderDynamoGraph(CreateDeploymentRequest{}, "gpuvortex-run-"); err == nil {
		t.Fatal("expected error when model is missing")
	}
	if _, err := RenderDynamoGraph(CreateDeploymentRequest{Model: "org/m", Preset: "bad"}, "gpuvortex-run-"); err == nil {
		t.Fatal("expected error for invalid preset")
	}
	if _, err := RenderDynamoGraph(CreateDeploymentRequest{Model: "org/m", Engine: "bad"}, "gpuvortex-run-"); err == nil {
		t.Fatal("expected error for invalid engine")
	}
}
